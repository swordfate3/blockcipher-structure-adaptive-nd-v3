from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast

from cipher_agent.schemas.cipher_spec import CipherSpecIR, SandboxVerificationReport

KatStatus = Literal["PASS", "FAIL", "UNVERIFIED_NO_KAT"]

ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "__future__",
        "typing",
        "dataclasses",
        "math",
        "numpy",
        "functools",
        "itertools",
    }
)

_ALLOWED_NUMPY_MODULES: frozenset[str] = frozenset({"numpy", "numpy.typing"})

FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "open",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "input",
        "breakpoint",
        "exit",
        "quit",
    }
)

_FORBIDDEN_DUNDER_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__package__",
        "__file__",
        "__cached__",
        "__path__",
        "__dict__",
        "__class__",
        "__globals__",
    }
)
_ALLOWED_DUNDER_NAMES: frozenset[str] = frozenset(
    {"__name__", "__all__", "__doc__", "__annotations__"}
)

_FORBIDDEN_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "system",
        "popen",
        "spawn",
        "fork",
        "execv",
        "execve",
        "kill",
        "connect",
        "socket",
    }
)

_NUMPY_FORBIDDEN_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "load",
        "save",
        "savez",
        "savez_compressed",
        "loadtxt",
        "savetxt",
        "fromfile",
        "tofile",
        "memmap",
        "genfromtxt",
        "fromregex",
        "DataSource",
        "lib",
        "core",
        "ctypeslib",
        "testing",
        "f2py",
        "distutils",
    }
)


def _root_module(name: str | None) -> str:
    if not name:
        return ""
    return name.split(".", 1)[0]


def check_ast_safety(source_code: str) -> list[str]:
    """Return a list of AST sandbox violations (empty means safe).

    The generated cipher module may only import from the numeric allowlist and
    must not call/alias dangerous builtins, access dunder attributes, or touch
    file/network I/O helpers.
    """

    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return [f"syntax error at line {exc.lineno}: {exc.msg}"]

    violations: list[str] = []
    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = _root_module(alias.name)
                if root not in ALLOWED_IMPORTS:
                    violations.append(
                        f"disallowed import '{alias.name}' at line {lineno}"
                    )
                elif root == "numpy" and alias.name not in _ALLOWED_NUMPY_MODULES:
                    violations.append(
                        f"disallowed numpy submodule import '{alias.name}' at line {lineno}"
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0:
                violations.append(f"relative import is not allowed at line {lineno}")
                continue
            root = _root_module(node.module)
            if root not in ALLOWED_IMPORTS:
                violations.append(
                    f"disallowed import from '{node.module}' at line {lineno}"
                )
                continue
            if root == "numpy" and node.module not in _ALLOWED_NUMPY_MODULES:
                violations.append(
                    f"disallowed numpy submodule import from '{node.module}' at line {lineno}"
                )
                continue
            for alias in node.names:
                name = alias.name
                if name == "*":
                    violations.append(f"wildcard import is not allowed at line {lineno}")
                elif (
                    name in _NUMPY_FORBIDDEN_ATTRIBUTES
                    or name in FORBIDDEN_CALLS
                    or name in _FORBIDDEN_DUNDER_NAMES
                ):
                    violations.append(
                        f"disallowed imported name '{name}' at line {lineno}"
                    )
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") and attr.endswith("__"):
                violations.append(
                    f"forbidden dunder attribute access '.{attr}' at line {lineno}"
                )
            elif attr in _FORBIDDEN_ATTRIBUTES:
                violations.append(
                    f"forbidden attribute access '.{attr}' at line {lineno}"
                )
            elif attr in FORBIDDEN_CALLS:
                violations.append(
                    f"forbidden method access '.{attr}' at line {lineno}"
                )
            elif attr in _NUMPY_FORBIDDEN_ATTRIBUTES:
                violations.append(
                    f"forbidden numpy attribute access '.{attr}' at line {lineno}"
                )
        elif isinstance(node, ast.Name):
            name = node.id
            if name in FORBIDDEN_CALLS:
                violations.append(
                    f"forbidden name or call '{name}' at line {lineno}"
                )
            elif name in _FORBIDDEN_DUNDER_NAMES:
                violations.append(
                    f"forbidden dunder name '{name}' at line {lineno}"
                )
            elif (
                name.startswith("__")
                and name.endswith("__")
                and name not in _ALLOWED_DUNDER_NAMES
            ):
                violations.append(
                    f"forbidden dunder name '{name}' at line {lineno}"
                )
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in FORBIDDEN_CALLS:
                violations.append(
                    f"forbidden call to '{func.id}' at line {lineno}"
                )
    return violations


_RUNNER_SCRIPT = r'''
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

try:
    import resource as _resource
except ImportError:
    _resource = None

_numpy_site = sys.argv[6] if len(sys.argv) > 6 else ""
if _numpy_site and _numpy_site not in sys.path:
    sys.path.append(_numpy_site)

import numpy as np


def _apply_limits(cpu_sec: float, mem_mb: int, memory: bool) -> None:
    if _resource is None:
        return
    try:
        cpu = max(1, int(math.ceil(cpu_sec)))
        _resource.setrlimit(_resource.RLIMIT_CPU, (cpu, cpu + 1))
    except (AttributeError, ValueError, OSError):
        pass
    if memory:
        limit = mem_mb * 1024 * 1024
        for attr in ("RLIMIT_AS", "RLIMIT_DATA"):
            res = getattr(_resource, attr, None)
            if res is None:
                continue
            try:
                _resource.setrlimit(res, (limit, limit))
            except (ValueError, OSError):
                pass


def _hex_to_bytes(value: str, expected_len: int, label: str) -> bytes:
    text = value[2:] if value.startswith(("0x", "0X")) else value
    if len(text) % 2 != 0:
        text = "0" + text
    try:
        raw = bytes.fromhex(text)
    except ValueError as exc:
        raise ValueError(f"{label} is not valid hex: {exc}") from exc
    if len(raw) != expected_len:
        raise ValueError(f"{label} must be {expected_len} bytes, got {len(raw)}")
    return raw


def _hex_to_bits(value: str, block_bits: int, label: str) -> np.ndarray:
    raw = _hex_to_bytes(value, block_bits // 8, label)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return np.unpackbits(arr, bitorder="big").astype(np.uint8).reshape(1, block_bits)


def _bits_to_hex(bits: np.ndarray) -> str:
    arr = np.asarray(bits, dtype=np.uint8).reshape(-1)
    packed = np.packbits(arr, bitorder="big")
    return packed.tobytes().hex()


def _coerce_bits(output: object, expected_shape: tuple[int, int], label: str) -> np.ndarray:
    arr = np.asarray(output)
    if arr.shape != expected_shape:
        raise ValueError(f"{label} returned shape {arr.shape}, expected {expected_shape}")
    if arr.dtype.kind not in ("b", "i", "u"):
        raise ValueError(f"{label} returned dtype {arr.dtype}, expected integer/bool")
    if not bool(np.all((arr == 0) | (arr == 1))):
        raise ValueError(f"{label} returned values outside {{0, 1}}")
    return arr.astype(np.uint8)


def _random_key(rng: np.random.Generator, key_bytes: int) -> bytes:
    return bytes(int(b) for b in rng.integers(0, 256, size=key_bytes, dtype=np.uint8))


def main() -> None:
    module_path = Path(sys.argv[1])
    spec_path = Path(sys.argv[2])
    result_path = Path(sys.argv[3])
    timeout_sec = float(sys.argv[4])
    memory_limit_mb = int(sys.argv[5])

    _apply_limits(timeout_sec, memory_limit_mb, memory=False)

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    block_bits = int(spec["block_bits"])
    key_bits = int(spec["key_bits"])
    key_bytes = key_bits // 8
    total_rounds = int(spec["total_rounds"])
    kat_vectors = list(spec.get("kat_vectors", []))

    errors: list[str] = []
    result: dict[str, object] = {
        "protocol_ok": False,
        "roundtrip_ok": False,
        "kat_status": "UNVERIFIED_NO_KAT",
        "avalanche_ok": False,
        "errors": errors,
    }

    try:
        module_spec = importlib.util.spec_from_file_location(
            "generated_cipher_module", module_path
        )
        if module_spec is None or module_spec.loader is None:
            errors.append("failed to build module spec for generated cipher")
            return
        module = importlib.util.module_from_spec(module_spec)
        sys.modules["generated_cipher_module"] = module
        module_spec.loader.exec_module(module)

        required = ("expand_key", "encrypt_round", "encrypt_blocks", "decrypt_blocks")
        missing = [name for name in required if not callable(getattr(module, name, None))]
        if missing:
            errors.append("missing required protocol functions: " + ", ".join(missing))
            return

        _apply_limits(timeout_sec, memory_limit_mb, memory=True)

        protocol_ok = True
        round_keys: list[object] = []
        try:
            raw_keys = module.expand_key(b"\x00" * key_bytes, total_rounds)
            round_keys = list(raw_keys)
            if len(round_keys) < total_rounds:
                errors.append(
                    f"expand_key returned {len(round_keys)} round keys, "
                    f"expected at least {total_rounds}"
                )
                protocol_ok = False
        except BaseException as exc:
            errors.append(f"expand_key raised {type(exc).__name__}: {exc}")
            protocol_ok = False

        rng = np.random.default_rng(0x5A17D0)
        if protocol_ok:
            try:
                state = rng.integers(0, 2, size=(4, block_bits), dtype=np.uint8)
                round_out = module.encrypt_round(state, round_keys[0], 0)
                _coerce_bits(round_out, (4, block_bits), "encrypt_round")
            except BaseException as exc:
                errors.append(f"encrypt_round failed: {type(exc).__name__}: {exc}")
                protocol_ok = False
        result["protocol_ok"] = protocol_ok

        if protocol_ok:
            roundtrip_ok = True
            for rounds in sorted({1, min(total_rounds, 4)}):
                try:
                    rt_rng = np.random.default_rng(0xC0FFEE + rounds)
                    keys = [_random_key(rt_rng, key_bytes) for _ in range(8)]
                    plaintexts = rt_rng.integers(0, 2, size=(8, block_bits), dtype=np.uint8)
                    for key in keys:
                        cipher_bits = _coerce_bits(
                            module.encrypt_blocks(plaintexts, key, rounds),
                            (8, block_bits),
                            f"encrypt_blocks(rounds={rounds})",
                        )
                        recovered = _coerce_bits(
                            module.decrypt_blocks(cipher_bits, key, rounds),
                            (8, block_bits),
                            f"decrypt_blocks(rounds={rounds})",
                        )
                        if not np.array_equal(recovered, plaintexts):
                            diffs = int(np.count_nonzero(recovered != plaintexts))
                            errors.append(
                                f"roundtrip mismatch at rounds={rounds}: {diffs} bit(s) "
                                "differ across 8 plaintexts"
                            )
                            roundtrip_ok = False
                            break
                except BaseException as exc:
                    errors.append(
                        f"roundtrip failed at rounds={rounds}: {type(exc).__name__}: {exc}"
                    )
                    roundtrip_ok = False
            result["roundtrip_ok"] = roundtrip_ok

        if kat_vectors:
            kat_status = "PASS"
            for idx, kat in enumerate(kat_vectors):
                try:
                    kat_rounds = int(kat["rounds"])
                    pt = _hex_to_bits(
                        str(kat["plaintext_hex"]), block_bits, f"KAT[{idx}].plaintext_hex"
                    )
                    key = _hex_to_bytes(
                        str(kat["key_hex"]), key_bytes, f"KAT[{idx}].key_hex"
                    )
                    expected = _hex_to_bits(
                        str(kat["ciphertext_hex"]), block_bits, f"KAT[{idx}].ciphertext_hex"
                    )
                    actual = _coerce_bits(
                        module.encrypt_blocks(pt, key, kat_rounds),
                        (1, block_bits),
                        f"KAT[{idx}] encrypt_blocks",
                    )
                    if not np.array_equal(actual, expected):
                        diff = np.flatnonzero(actual[0] != expected[0])
                        positions = [int(p) for p in diff[:16]]
                        errors.append(
                            f"KAT[{idx}] mismatch at rounds={kat_rounds}: "
                            f"{int(diff.size)} bit(s) differ at positions {positions}; "
                            f"expected_hex={_bits_to_hex(expected)} "
                            f"actual_hex={_bits_to_hex(actual)}"
                        )
                        kat_status = "FAIL"
                except BaseException as exc:
                    errors.append(f"KAT[{idx}] check failed: {type(exc).__name__}: {exc}")
                    kat_status = "FAIL"
            result["kat_status"] = kat_status

        avalanche_ok = True
        av_rounds = min(total_rounds, 4)
        try:
            av_rng = np.random.default_rng(0x0A11A)
            key = _random_key(av_rng, key_bytes)
            plaintexts = av_rng.integers(0, 2, size=(8, block_bits), dtype=np.uint8)
            outputs = _coerce_bits(
                module.encrypt_blocks(plaintexts, key, av_rounds),
                (8, block_bits),
                f"avalanche encrypt_blocks(rounds={av_rounds})",
            )
            distinct = {tuple(int(v) for v in row) for row in outputs}
            if len(distinct) < 2:
                errors.append(
                    "avalanche check failed: ciphertext output is constant "
                    "across distinct plaintexts"
                )
                avalanche_ok = False
            else:
                base = plaintexts[0:1].copy()
                base_out = _coerce_bits(
                    module.encrypt_blocks(base, key, av_rounds),
                    (1, block_bits),
                    "avalanche encrypt_blocks(base)",
                )
                step = max(1, block_bits // 8)
                for bit_pos in range(0, block_bits, step):
                    flipped = base.copy()
                    flipped[0, bit_pos] ^= np.uint8(1)
                    flipped_out = _coerce_bits(
                        module.encrypt_blocks(flipped, key, av_rounds),
                        (1, block_bits),
                        "avalanche encrypt_blocks(flipped)",
                    )
                    if np.array_equal(flipped_out, base_out):
                        errors.append(
                            "avalanche check failed: flipping plaintext bit "
                            f"{bit_pos} did not change ciphertext"
                        )
                        avalanche_ok = False
        except BaseException as exc:
            errors.append(f"avalanche check failed: {type(exc).__name__}: {exc}")
            avalanche_ok = False
        result["avalanche_ok"] = avalanche_ok
    except BaseException as exc:
        errors.append(f"sandbox execution error: {type(exc).__name__}: {exc}")
    finally:
        try:
            result_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        except BaseException:
            pass


if __name__ == "__main__":
    main()
'''


def _resolve_numpy_site_dir() -> str:
    """Return the site-packages directory containing numpy for -I subprocesses."""
    spec = importlib.util.find_spec("numpy")
    if spec is None:
        return ""
    locations = spec.submodule_search_locations
    if locations:
        first = next(iter(locations), "")
        if first:
            return str(Path(first).resolve().parent)
    if spec.origin:
        return str(Path(spec.origin).resolve().parent.parent)
    return ""


def _build_sandbox_env(
    tmp_dir: Path,
    *,
    is_windows: bool | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a minimal isolated environment compatible with Linux and Windows."""
    source = os.environ if base_env is None else base_env
    windows = (os.name == "nt") if is_windows is None else is_windows
    default_path = "" if windows else "/usr/bin:/bin"
    env: dict[str, str] = {
        "PATH": source.get("PATH", default_path),
        "HOME": str(tmp_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    if windows:
        for key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT"):
            val = source.get(key)
            if val:
                env[key] = val
        env["TEMP"] = str(tmp_dir)
        env["TMP"] = str(tmp_dir)
        env["USERPROFILE"] = str(tmp_dir)
    return env


def _failed_report(
    *,
    code_sha256: str,
    ast_safe: bool,
    has_kats: bool,
    errors: list[str],
) -> SandboxVerificationReport:
    return SandboxVerificationReport(
        passed=False,
        ast_safe=ast_safe,
        roundtrip_ok=False,
        kat_status="FAIL" if has_kats else "UNVERIFIED_NO_KAT",
        avalanche_ok=False,
        code_sha256=code_sha256,
        errors=errors,
    )


def verify_cipher_code(
    source_code: str,
    spec: CipherSpecIR,
    *,
    timeout_sec: float = 15.0,
    memory_limit_mb: int = 512,
) -> SandboxVerificationReport:
    """Verify generated cipher code in an isolated subprocess.

    The verification gate runs: (1) AST import/call/dunder safety allowlist,
    (2) protocol function presence and basic callability, (3) 64 random
    plaintext/key encryption-decryption round trips for ``rounds=1`` and
    ``rounds=min(total_rounds, 4)``, (4) bit-exact Public KAT matching when KAT
    vectors are present, and (5) single-bit diffusion / non-constancy sanity.
    """

    if timeout_sec <= 0:
        raise ValueError("timeout_sec must be positive")
    if memory_limit_mb <= 0:
        raise ValueError("memory_limit_mb must be positive")

    code_sha256 = hashlib.sha256(source_code.encode("utf-8")).hexdigest()
    has_kats = bool(spec.kat_vectors)

    violations = check_ast_safety(source_code)
    if violations:
        return _failed_report(
            code_sha256=code_sha256,
            ast_safe=False,
            has_kats=has_kats,
            errors=violations,
        )

    with tempfile.TemporaryDirectory(prefix="cipher-sandbox-") as tmp:
        tmp_dir = Path(tmp)
        module_path = tmp_dir / "candidate.py"
        module_path.write_text(source_code, encoding="utf-8")
        spec_path = tmp_dir / "spec.json"
        spec_payload = {
            "block_bits": spec.block_bits,
            "key_bits": spec.key_bits,
            "total_rounds": spec.total_rounds,
            "kat_vectors": [kat.model_dump() for kat in spec.kat_vectors],
        }
        spec_path.write_text(json.dumps(spec_payload, ensure_ascii=False), encoding="utf-8")
        runner_path = tmp_dir / "sandbox_runner.py"
        runner_path.write_text(_RUNNER_SCRIPT, encoding="utf-8")
        result_path = tmp_dir / "result.json"

        env = _build_sandbox_env(tmp_dir)

        numpy_site_dir = _resolve_numpy_site_dir()
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(runner_path),
                    str(module_path),
                    str(spec_path),
                    str(result_path),
                    str(timeout_sec),
                    str(memory_limit_mb),
                    numpy_site_dir,
                ],
                cwd=str(tmp_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return _failed_report(
                code_sha256=code_sha256,
                ast_safe=True,
                has_kats=has_kats,
                errors=[f"sandbox timeout after {timeout_sec}s"],
            )
        except OSError as exc:
            return _failed_report(
                code_sha256=code_sha256,
                ast_safe=True,
                has_kats=has_kats,
                errors=[f"sandbox subprocess launch failed: {exc}"],
            )

        if not result_path.is_file():
            detail = (proc.stderr or proc.stdout or "").strip()[-400:]
            if proc.returncode < 0:
                message = (
                    f"sandbox subprocess terminated by signal {-proc.returncode} "
                    "(cpu or memory limit)"
                )
            else:
                message = f"sandbox subprocess failed with returncode {proc.returncode}"
            if detail:
                message = f"{message}: {detail}"
            return _failed_report(
                code_sha256=code_sha256,
                ast_safe=True,
                has_kats=has_kats,
                errors=[message],
            )

        try:
            parsed: object = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return _failed_report(
                code_sha256=code_sha256,
                ast_safe=True,
                has_kats=has_kats,
                errors=[f"sandbox result unreadable: {exc}"],
            )
        if not isinstance(parsed, dict):
            return _failed_report(
                code_sha256=code_sha256,
                ast_safe=True,
                has_kats=has_kats,
                errors=["sandbox result payload is not a JSON object"],
            )
        payload = cast(dict[str, Any], parsed)

    protocol_ok = bool(payload.get("protocol_ok", False))
    roundtrip_ok = bool(payload.get("roundtrip_ok", False))
    avalanche_ok = bool(payload.get("avalanche_ok", False))

    raw_kat = payload.get("kat_status")
    if raw_kat == "PASS":
        kat_status: KatStatus = "PASS"
    elif raw_kat == "UNVERIFIED_NO_KAT":
        kat_status = "UNVERIFIED_NO_KAT"
    else:
        kat_status = "FAIL"

    if has_kats:
        if kat_status != "PASS":
            kat_status = "FAIL"
    else:
        kat_status = "UNVERIFIED_NO_KAT"

    raw_errors = payload.get("errors", [])
    errors: list[str] = []
    if isinstance(raw_errors, list):
        errors.extend(str(item) for item in raw_errors)
    elif raw_errors:
        errors.append(str(raw_errors))
    if proc.returncode != 0 and not errors:
        errors.append(f"sandbox subprocess exited with returncode {proc.returncode}")

    passed = protocol_ok and roundtrip_ok and avalanche_ok and kat_status != "FAIL"
    return SandboxVerificationReport(
        passed=passed,
        ast_safe=True,
        roundtrip_ok=roundtrip_ok,
        kat_status=kat_status,
        avalanche_ok=avalanche_ok,
        code_sha256=code_sha256,
        errors=errors,
    )


_PROBE_RUNNER_SCRIPT = r"""
from __future__ import annotations

import math
import sys
from pathlib import Path

_site_dir = sys.argv[4] if len(sys.argv) > 4 else ""
if _site_dir and _site_dir not in sys.path:
    sys.path.insert(0, _site_dir)

try:
    import resource as _resource
except ImportError:  # pragma: no cover - Windows
    _resource = None  # type: ignore[assignment]


def _apply_limits(timeout_sec: float, memory_limit_mb: int) -> None:
    if _resource is None:
        return
    cpu_limit = max(1, int(math.ceil(timeout_sec)))
    try:
        _resource.setrlimit(_resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
    except (ValueError, OSError):
        pass
    mem_bytes = max(128, int(memory_limit_mb)) * 1024 * 1024
    for attr in ("RLIMIT_AS", "RLIMIT_DATA"):
        res = getattr(_resource, attr, None)
        if res is not None:
            try:
                _resource.setrlimit(res, (mem_bytes, mem_bytes))
            except (ValueError, OSError):
                pass


def main() -> None:
    probe_path = Path(sys.argv[1])
    timeout_sec = float(sys.argv[2])
    memory_limit_mb = int(sys.argv[3])
    _apply_limits(timeout_sec, memory_limit_mb)
    code = probe_path.read_text(encoding="utf-8")
    ns: dict[str, object] = {"__name__": "__main__"}
    exec(compile(code, str(probe_path), "exec"), ns, ns)


if __name__ == "__main__":
    main()
"""


def run_sandbox_probe(
    source_code: str,
    *,
    timeout_sec: float = 8.0,
    memory_limit_mb: int = 512,
    max_output_chars: int = 8000,
) -> tuple[bool, str]:
    """Execute a short diagnostic Python snippet in the AST-checked sandbox.

    Applies the same AST allowlist and isolated ``-I -B`` subprocess boundary
    as :func:`verify_cipher_code`, returning ``(ok, output_or_error)``.
    """

    violations = check_ast_safety(source_code)
    if violations:
        return False, "AST sandbox violations:\n" + "\n".join(
            f"- {item}" for item in violations[:16]
        )

    with tempfile.TemporaryDirectory(prefix="cipher-probe-") as tmp:
        tmp_dir = Path(tmp)
        probe_path = tmp_dir / "probe.py"
        probe_path.write_text(source_code, encoding="utf-8")
        runner_path = tmp_dir / "probe_runner.py"
        runner_path.write_text(_PROBE_RUNNER_SCRIPT, encoding="utf-8")
        env = _build_sandbox_env(tmp_dir)
        numpy_site_dir = _resolve_numpy_site_dir()

        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(runner_path),
                    str(probe_path),
                    str(timeout_sec),
                    str(memory_limit_mb),
                    numpy_site_dir,
                ],
                cwd=str(tmp_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"probe timeout after {timeout_sec}s"
        except OSError as exc:
            return False, f"probe subprocess launch failed: {exc}"

        combined = ""
        if proc.stdout:
            combined += proc.stdout
        if proc.stderr:
            if combined and not combined.endswith("\n"):
                combined += "\n"
            combined += f"[stderr]\n{proc.stderr}"
        combined = combined.strip()
        if len(combined) > max_output_chars:
            combined = (
                combined[:max_output_chars]
                + f"\n...[truncated {len(combined) - max_output_chars} chars]"
            )
        if proc.returncode != 0:
            header = (
                f"probe terminated by signal {-proc.returncode}"
                if proc.returncode < 0
                else f"probe exited with code {proc.returncode}"
            )
            return False, f"{header}\n{combined}".strip()
        return True, combined or "(no output)"
