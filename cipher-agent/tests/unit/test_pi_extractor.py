"""Unit and real Node/Pi-SDK integration tests for the Pi Agent SDK extractor."""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from cipher_agent.extraction.pdf_reader import IngestedDocument, read_source_document
from cipher_agent.extraction.pi_extractor import (
    extract_and_verify_cipher_via_pi,
    probe_pi_extractor_runtime,
)
from cipher_agent.extraction.sandbox import run_sandbox_probe
from cipher_agent.extraction.tools import DocumentToolbox
from cipher_agent.llm.client import GuardedLLMClient, LLMConfig
from cipher_agent.schemas.cipher_spec import KatVector
from cipher_agent.schemas.experiment import BudgetPolicy
from cipher_agent.storage.run_store import RunStore

_GOOD_TOY_ARX_CODE = '''\
from __future__ import annotations
from typing import Any
import numpy as np

MASK16 = 0xFFFF

def _rol16(x: np.ndarray, r: int) -> np.ndarray:
    return (((x << r) | (x >> (16 - r))) & MASK16).astype(np.uint32)

def _ror16(x: np.ndarray, r: int) -> np.ndarray:
    return (((x >> r) | (x << (16 - r))) & MASK16).astype(np.uint32)

def _bits_to_words(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = np.asarray(bits, dtype=np.uint32)
    weights = (1 << np.arange(15, -1, -1, dtype=np.uint32))
    left = (b[:, :16] * weights).sum(axis=1)
    right = (b[:, 16:32] * weights).sum(axis=1)
    return left, right

def _words_to_bits(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    shifts = np.arange(15, -1, -1, dtype=np.uint32)
    l_bits = ((left[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
    r_bits = ((right[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
    return np.concatenate([l_bits, r_bits], axis=1)

def expand_key(master_key: bytes, total_rounds: int) -> list[int]:
    if len(master_key) != 8:
        raise ValueError("expected 8-byte key")
    words = [int.from_bytes(master_key[i:i+2], "big") for i in range(0, 8, 2)]
    out: list[int] = []
    for r in range(total_rounds):
        k = (words[r % 4] ^ ((r * 0x9E37) & MASK16)) & MASK16
        out.append(int(k))
    return out

def encrypt_round(state: np.ndarray, round_key: Any, round_idx: int) -> np.ndarray:
    left, right = _bits_to_words(state)
    rk = np.uint32(int(round_key) & MASK16)
    x = (_ror16(left, 7) + right) & MASK16
    x = (x ^ rk) & MASK16
    y = (_rol16(right, 2) ^ x) & MASK16
    return _words_to_bits(x, y)

def _decrypt_round(state: np.ndarray, round_key: Any) -> np.ndarray:
    x, y = _bits_to_words(state)
    rk = np.uint32(int(round_key) & MASK16)
    right = _ror16((y ^ x) & MASK16, 2)
    left = _rol16(((x ^ rk) - right) & MASK16, 7)
    return _words_to_bits(left, right)

def encrypt_blocks(plaintexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
    state = np.asarray(plaintexts, dtype=np.uint8).copy()
    rks = expand_key(key, rounds)
    for r in range(rounds):
        state = encrypt_round(state, rks[r], r)
    return state

def decrypt_blocks(ciphertexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
    state = np.asarray(ciphertexts, dtype=np.uint8).copy()
    rks = expand_key(key, rounds)
    for r in range(rounds - 1, -1, -1):
        state = _decrypt_round(state, rks[r])
    return state
'''

_BAD_TOY_ARX_CODE = _GOOD_TOY_ARX_CODE.replace(
    "x = (x ^ rk) & MASK16",
    "x = (x ^ rk ^ 0x0001) & MASK16",
)


def _compute_reference_kat() -> KatVector:
    import numpy as np

    ns: dict[str, Any] = {}
    exec(_GOOD_TOY_ARX_CODE, ns, ns)
    pt_bytes = bytes.fromhex("01234567")
    key_bytes = bytes.fromhex("0011223344556677")
    pt_bits = np.unpackbits(np.frombuffer(pt_bytes, dtype=np.uint8), bitorder="big").reshape(1, 32)
    ct_bits = ns["encrypt_blocks"](pt_bits, key_bytes, 4)
    ct_hex = np.packbits(ct_bits.reshape(-1), bitorder="big").tobytes().hex()
    return KatVector(
        plaintext_hex="01234567",
        key_hex="0011223344556677",
        ciphertext_hex=ct_hex,
        rounds=4,
    )


def _good_spec_dict(kat: KatVector) -> dict[str, Any]:
    return {
        "name": "ToyARX32",
        "family": "ARX",
        "block_bits": 32,
        "key_bits": 64,
        "total_rounds": 4,
        "bit_order": "MSB0",
        "word_layout": {"num_words": 2, "word_bits": 16},
        "final_round": {
            "operations": ["ror7", "add_mod", "xor_key", "rol2", "xor"],
            "has_bit_permutation": False,
            "has_word_rotations": True,
            "word_rotations": [7, 2],
            "has_modular_addition": True,
            "has_linear_mix": False,
            "feistel_like": True,
            "notes": "2-word 16-bit ARX toy cipher",
        },
        "recommended_input_diff_hex": "00400000",
        "kat_vectors": [kat.model_dump(mode="json")],
        "source_path": "",
        "source_sha256": "",
    }


def test_budget_policy_defaults_to_pi_sdk() -> None:
    policy = BudgetPolicy()
    assert policy.extractor_backend == "pi_sdk"
    assert policy.max_extractor_tool_calls == 16


def test_run_sandbox_probe_enforces_ast_and_runs_numpy() -> None:
    ok, out = run_sandbox_probe("import numpy as np\nprint(int(np.sum(np.arange(5))))")
    assert ok is True
    assert "10" in out

    bad_ok, bad_out = run_sandbox_probe("import os\nprint(os.getcwd())")
    assert bad_ok is False
    assert "AST sandbox violations" in bad_out
    assert "disallowed import" in bad_out


def test_document_toolbox_search_read_render_and_verify(tmp_path: Path) -> None:
    # Create a real single-page PDF using matplotlib so pypdf + pypdfium2 both work.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pdf_path = tmp_path / "toy_arx_paper.pdf"
    fig = plt.figure(figsize=(5, 4))
    fig.text(0.1, 0.7, "ToyARX32 Block Cipher Specification")
    fig.text(0.1, 0.5, "Test Vector: PT=01234567 KEY=0011223344556677")
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)

    doc = read_source_document(pdf_path)
    store = RunStore.claim(tmp_path / "runs", "toolbox-test-01")
    store.start_attempt()
    kat = _compute_reference_kat()
    toolbox = DocumentToolbox(doc=doc, store=store, external_kats=[kat])

    meta = toolbox.build_document_meta()
    assert meta["source_kind"] == "pdf"
    assert meta["page_count"] == 1
    assert meta["can_render_images"] is True

    search_res = toolbox.search_document(query="Test Vector")
    assert search_res["ok"] is True
    assert search_res["details"]["hit_count"] >= 1

    read_res = toolbox.read_document_pages(start_page=1, end_page=1)
    assert read_res["ok"] is True
    assert "ToyARX32" in read_res["content"][0]["text"]

    img_res = toolbox.render_pdf_page_image(page=1, dpi=120)
    assert img_res["ok"] is True
    assert img_res["content"][1]["type"] == "image"
    assert img_res["content"][1]["mimeType"] == "image/png"
    raw_png = base64.b64decode(img_res["content"][1]["data"])
    assert raw_png.startswith(b"\x89PNG\r\n\x1a\n")

    # Bad submission fails verification
    bad_sub = toolbox.submit_and_verify_cipher(
        spec=_good_spec_dict(kat),
        python_source=_BAD_TOY_ARX_CODE,
        extraction_notes="broken xor",
    )
    assert bad_sub["ok"] is True
    assert bad_sub["details"]["passed"] is False
    assert "VERIFIED=false" in bad_sub["content"][0]["text"]

    # Good submission passes verification
    good_sub = toolbox.submit_and_verify_cipher(
        spec=_good_spec_dict(kat),
        python_source=_GOOD_TOY_ARX_CODE,
        extraction_notes="verified",
    )
    assert good_sub["ok"] is True
    assert good_sub["details"]["passed"] is True
    assert "VERIFIED=true" in good_sub["content"][0]["text"]
    assert toolbox.verified is not None


def test_probe_pi_extractor_runtime_reports_ready_and_missing(tmp_path: Path) -> None:
    status = probe_pi_extractor_runtime()
    assert status.ready is True
    assert status.node_version is not None
    assert status.sdk_installed is True
    assert status.pdf_image_render_available is True

    missing = probe_pi_extractor_runtime(package_root=tmp_path)
    assert missing.ready is False
    assert missing.reason is not None


def _start_mock_openai_server(
    kat: KatVector,
    *,
    scenario: str = "default",
) -> tuple[ThreadingHTTPServer, str, dict[str, Any]]:
    spec_dict = _good_spec_dict(kat)
    state: dict[str, Any] = {"step": 0, "requests": [], "payloads": []}

    def _sse_tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> bytes:
        args_str = json.dumps(arguments, ensure_ascii=False)
        chunks = [
            {
                "id": f"chatcmpl-{call_id}",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "mock-pi-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": args_str},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": f"chatcmpl-{call_id}",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "mock-pi-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
            },
        ]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return body.encode("utf-8")

    def _sse_text(text: str) -> bytes:
        chunks = [
            {
                "id": "chatcmpl-final",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "mock-pi-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": text},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-final",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "mock-pi-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            },
        ]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return body.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            state["requests"].append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "tool_names": [
                        t["function"]["name"]
                        for t in payload.get("tools", [])
                        if isinstance(t, dict) and "function" in t
                    ],
                }
            )
            state["payloads"].append(payload)
            step = state["step"]
            state["step"] = step + 1

            if scenario == "probe_cap":
                if step in (0, 1, 2):
                    body = _sse_tool_call(
                        f"call_probe_{step + 1}",
                        "probe_cipher_python",
                        {"code": f"print('probe-check-{step + 1}')"},
                    )
                elif step == 3:
                    body = _sse_tool_call(
                        "call_submit_after_probe_cap",
                        "submit_and_verify_cipher",
                        {
                            "spec": spec_dict,
                            "python_source": _GOOD_TOY_ARX_CODE,
                            "extraction_notes": "submit after probe guard",
                        },
                    )
                else:
                    body = _sse_text("ToyARX32 extracted and verified.")
            elif scenario == "quick_submit":
                if step == 0:
                    body = _sse_tool_call(
                        "call_submit_quick",
                        "submit_and_verify_cipher",
                        {
                            "spec": spec_dict,
                            "python_source": _GOOD_TOY_ARX_CODE,
                            "extraction_notes": "immediate submit",
                        },
                    )
                else:
                    body = _sse_text("ToyARX32 extracted and verified.")
            elif scenario == "post_submit_probe":
                if step in (0, 1):
                    body = _sse_tool_call(
                        f"call_pre_probe_{step + 1}",
                        "probe_cipher_python",
                        {"code": f"print('pre-probe-{step + 1}')"},
                    )
                elif step == 2:
                    body = _sse_tool_call(
                        "call_submit_bad_post_probe",
                        "submit_and_verify_cipher",
                        {
                            "spec": spec_dict,
                            "python_source": _BAD_TOY_ARX_CODE,
                            "extraction_notes": "first draft with xor bug",
                        },
                    )
                elif step == 3:
                    body = _sse_tool_call(
                        "call_post_probe_3",
                        "probe_cipher_python",
                        {"code": "print('post-submit-probe')"},
                    )
                elif step == 4:
                    body = _sse_tool_call(
                        "call_submit_good_post_probe",
                        "submit_and_verify_cipher",
                        {
                            "spec": spec_dict,
                            "python_source": _GOOD_TOY_ARX_CODE,
                            "extraction_notes": "fixed after failed submission",
                        },
                    )
                else:
                    body = _sse_text("ToyARX32 extracted and verified.")
            elif step == 0:
                body = _sse_tool_call(
                    "call_search_1",
                    "search_document",
                    {"query": "ToyARX32"},
                )
            elif step == 1:
                body = _sse_tool_call(
                    "call_probe_2",
                    "probe_cipher_python",
                    {"code": "print('probe-check', hex(0x1234 ^ 0x00FF))"},
                )
            elif step == 2:
                body = _sse_tool_call(
                    "call_submit_bad_3",
                    "submit_and_verify_cipher",
                    {
                        "spec": spec_dict,
                        "python_source": _BAD_TOY_ARX_CODE,
                        "extraction_notes": "first draft with xor bug",
                    },
                )
            elif step == 3:
                body = _sse_tool_call(
                    "call_submit_good_4",
                    "submit_and_verify_cipher",
                    {
                        "spec": spec_dict,
                        "python_source": _GOOD_TOY_ARX_CODE,
                        "extraction_notes": "fixed xor bug after KAT mismatch",
                    },
                )
            else:
                body = _sse_text("ToyARX32 extracted and verified.")

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1", state


def test_extract_and_verify_cipher_via_real_pi_sdk_e2e(tmp_path: Path) -> None:
    status = probe_pi_extractor_runtime()
    if not status.ready:
        pytest.skip(f"Pi SDK worker not built: {status.reason}")

    kat = _compute_reference_kat()
    server, base_url, mock_state = _start_mock_openai_server(kat)
    canary_secret = "sk-pi-canary-secret-do-not-leak-998877"

    try:
        src_path = tmp_path / "toy_arx_spec.txt"
        src_path.write_text(
            "ToyARX32 32-bit block, 64-bit key, 4 rounds.\n"
            f"Test Vector: PT={kat.plaintext_hex} KEY={kat.key_hex} CT={kat.ciphertext_hex}\n",
            encoding="utf-8",
        )
        doc = IngestedDocument(
            source_path=str(src_path),
            source_kind="text",
            source_sha256="a" * 64,
            text=src_path.read_text(encoding="utf-8"),
            page_count=1,
            ocr_used=False,
        )
        store = RunStore.claim(tmp_path / "runs", "pi-e2e-01")
        store.start_attempt()

        llm = GuardedLLMClient(
            max_calls=20,
            config=LLMConfig(
                api_key=canary_secret,
                base_url=base_url,
                api_type="openai-completions",
                model="mock-pi-model",
                temperature=0.0,
                timeout_sec=30.0,
            ),
        )

        artifact = extract_and_verify_cipher_via_pi(
            doc,
            llm,
            store,
            max_repairs=3,
            max_tool_calls=12,
            external_kats=[kat],
        )

        assert artifact.spec.name == "ToyARX32"
        assert artifact.verification.passed is True
        assert artifact.verification.kat_status == "PASS"
        assert Path(artifact.module_path).is_file()
        assert llm.call_count >= 1

        # Verify Pi SDK received our exact toolset (no builtin bash/read/write)
        assert len(mock_state["requests"]) >= 4
        first_req = mock_state["requests"][0]
        assert first_req["auth"] == f"Bearer {canary_secret}"
        assert set(first_req["tool_names"]) == {
            "search_document",
            "read_document_pages",
            "probe_cipher_python",
            "submit_and_verify_cipher",
        }

        # Verify trace log contains multi-step events and ZERO secret leakage
        trace_text = store.events_path.read_text(encoding="utf-8")
        assert "pi_extraction_event" in trace_text
        assert "agent_end_diagnostics" in trace_text
        assert '"extractor": "pi_sdk"' in trace_text
        assert canary_secret not in trace_text
        assert canary_secret not in Path(artifact.module_path).read_text(encoding="utf-8")
        assert canary_secret not in store.manifest_path.read_text(encoding="utf-8")
        assert store.verify_manifest() is True
    finally:
        server.shutdown()
        server.server_close()


def test_small_model_coercion_fences_hints_and_vision_gating(tmp_path: Path) -> None:
    from cipher_agent.extraction.pi_extractor import _model_likely_supports_vision
    from cipher_agent.extraction.tools import (
        build_repair_hints,
        coerce_spec_for_validation,
        strip_markdown_code_fences,
    )
    from cipher_agent.schemas.cipher_spec import SandboxVerificationReport

    # 1. Markdown fence stripping
    fenced = "```python\nx = 1\n```\n"
    assert strip_markdown_code_fences(fenced) == "x = 1\n"

    # 2. Messy small-model JSON string spec coercion
    messy_json = json.dumps(
        {
            "name": "ToyARX32",
            "family": "arx",
            "block_bits": "32",
            "key_bits": "64",
            "total_rounds": "4",
            "extra_unused_field": "ignored",
            "recommended_input_diff_hex": "0x0000 0001",
            "final_round": {"operations": "mod_add", "unknown_flag": True},
            "kat_vectors": [
                {
                    "plaintext": "0x0102 0304",
                    "key": "0x0001_0203-04050607",
                    "ciphertext": "deadbeef",
                }
            ],
        }
    )
    coerced = coerce_spec_for_validation(messy_json)
    assert coerced["family"] == "ARX"
    assert coerced["block_bits"] == 32
    assert coerced["bit_order"] == "MSB0"
    assert coerced["word_layout"] == {"num_words": 2, "word_bits": 16}
    assert coerced["recommended_input_diff_hex"] == "00000001"
    assert coerced["kat_vectors"][0]["plaintext_hex"] == "01020304"
    assert coerced["kat_vectors"][0]["key_hex"] == "0001020304050607"
    assert coerced["kat_vectors"][0]["rounds"] == 4
    assert "extra_unused_field" not in coerced

    # 3. End-to-end submit_and_verify_cipher accepts JSON-string spec + fenced code
    doc = IngestedDocument(
        source_path=str(tmp_path / "toy.txt"),
        source_kind="text",
        source_sha256="b" * 64,
        text="--- PAGE 1 ---\nSpecification of ToyARX32\n--- PAGE 2 ---\nTest vector\n",
        page_count=2,
        ocr_used=False,
    )
    store = RunStore.claim(tmp_path / "runs", "small-model-coerce")
    store.start_attempt()
    kat = _compute_reference_kat()
    toolbox = DocumentToolbox(
        doc=doc,
        store=store,
        external_kats=[kat],
        context_window=16384,
    )
    assert toolbox._max_read_chars == 6000
    assert toolbox._max_pages_per_read == 3
    meta = toolbox.build_document_meta()
    assert meta["has_test_vectors_hint"] is True
    pipe_resp = toolbox.search_document(query="nonexistent|ToyARX32|also_missing", regex=False)
    assert pipe_resp["ok"] is True
    assert pipe_resp["details"]["hit_count"] >= 1

    resp = toolbox.dispatch(
        "submit_and_verify_cipher",
        {
            "spec": json.dumps(
                {
                    "name": "ToyARX32",
                    "family": "arx",
                    "block_bits": "32",
                    "key_bits": "64",
                    "total_rounds": "4",
                    "final_round": {"operations": ["modular_add"]},
                    "extra_note": "drop-me",
                }
            ),
            "python_source": f"```python\n{_GOOD_TOY_ARX_CODE}\n```",
        },
    )
    assert resp["ok"] is True
    assert resp["details"]["passed"] is True

    # 4. Actionable repair hints for AST struct & KAT mismatch
    ast_rep = SandboxVerificationReport(
        passed=False,
        ast_safe=False,
        roundtrip_ok=False,
        kat_status="FAIL",
        avalanche_ok=False,
        code_sha256="",
        errors=["AST violation: disallowed import 'struct'"],
    )
    hints_ast = build_repair_hints(ast_rep)
    assert any("int.from_bytes" in h for h in hints_ast)

    kat_rep = SandboxVerificationReport(
        passed=False,
        ast_safe=True,
        roundtrip_ok=True,
        kat_status="FAIL",
        avalanche_ok=True,
        code_sha256="c" * 64,
        errors=["KAT[0] mismatch at rounds=4"],
    )
    hints_kat = build_repair_hints(kat_rep)
    assert any("endianness" in h.lower() for h in hints_kat)

    # 5. Vision gating disables image tool for text-only / small-context models
    assert _model_likely_supports_vision("qwen2.5-coder:14b", 32768) is False
    assert _model_likely_supports_vision("llama3.1:8b", 128000) is False
    assert _model_likely_supports_vision("deepseek-chat", 65536) is False
    assert _model_likely_supports_vision("custom-small-model", 16384) is False
    assert _model_likely_supports_vision("gpt-4o-mini", 128000) is True
    assert _model_likely_supports_vision("qwen2.5-vl-7b", 32768) is True
    assert _model_likely_supports_vision("deepseek-flash", 131072) is True


def test_local_endpoint_helpers_default_low_thinking_and_disable_images() -> None:
    from cipher_agent.extraction.pi_extractor import (
        _is_local_or_private_llm_endpoint,
        _resolve_effective_supports_vision,
        _resolve_effective_thinking_level,
    )

    local_urls = (
        "http://127.0.0.1:8080/v1",
        "http://localhost:8080/v1",
        "http://localhost.:8080/v1",
        "localhost:8080/v1",
        "http://[::1]:8080/v1",
        "http://[::ffff:127.0.0.1]:8080/v1",
        "http://[fe80::1]:8080/v1",
        "http://[fc00::1]:8080/v1",
        "http://[::]:8080/v1",
        "http://foo.local/v1",
        "http://172.20.16.1:8080/v1",
        "http://10.1.2.3:8000/v1",
        "http://192.168.1.50:8080/v1",
    )
    for url in local_urls:
        assert _is_local_or_private_llm_endpoint(url, "custom-model") is True

    remote_urls = (
        "https://10.evil.com/v1",
        "https://172.example.net/v1",
        "https://192.168.foo.example/v1",
        "https://api.openai.com/v1",
        "http://example.test/v1",
    )
    for url in remote_urls:
        assert _is_local_or_private_llm_endpoint(url, "custom-model") is False
    assert (
        _is_local_or_private_llm_endpoint(
            "https://10.evil.com/v1",
            "qwen4-35b-a3b-custom-qwen4-abliterated-ultra",
        )
        is False
    )

    assert _resolve_effective_thinking_level(
        None,
        base_url="http://172.20.16.1:8080/v1",
        model_name="qwen4-35b-a3b-custom-qwen4-abliterated-ultra",
    ) == ("low", True)
    assert _resolve_effective_thinking_level(
        "high",
        base_url="http://127.0.0.1:8080/v1",
        model_name="qwen4-35b-a3b-custom-qwen4-abliterated-ultra",
    ) == ("high", False)
    assert _resolve_effective_thinking_level(
        None,
        base_url="https://10.evil.com/v1",
        model_name="qwen4-35b-a3b-custom-qwen4-abliterated-ultra",
    ) == (None, False)
    assert _resolve_effective_thinking_level(
        None,
        base_url="https://api.openai.com/v1",
        model_name="gpt-4o-mini",
    ) == (None, False)

    assert (
        _resolve_effective_supports_vision(
            model_name="qwen4-35b-a3b-custom-qwen4-abliterated-ultra",
            context_window=None,
            base_url="http://172.20.16.1:8080/v1",
        )
        is False
    )
    assert (
        _resolve_effective_supports_vision(
            model_name="gpt-4o-mini",
            context_window=128000,
            base_url="https://api.openai.com/v1",
        )
        is True
    )


def test_redaction_helpers_cover_nested_depth_case_and_boundaries() -> None:
    from cipher_agent.extraction.pi_extractor import (
        _redact_text,
        _sanitize_diag_value,
        _sanitize_event_payload,
    )

    secret = "CANARY-SECRET-BOUNDARY-0123456789"
    boundary = "a" * 990 + secret + " tail"
    redacted_boundary = _redact_text(boundary, secret, max_len=1000)
    assert secret not in redacted_boundary
    assert secret[:12] not in redacted_boundary
    assert len(redacted_boundary) <= 1000

    padded = "b" * 490 + secret + " trailing"
    sanitized_boundary = _sanitize_diag_value(padded, secret=secret)
    assert secret[:12] not in sanitized_boundary
    assert len(sanitized_boundary) <= 500

    generic = (
        "Authorization: Bearer super-secret-token-123456 "
        "key=sk-abcdefgh12345678 "
        "url=https://alice:supersecretpass@example.com/path"
    )
    redacted_generic = _redact_text(generic, None)
    assert "super-secret-token-123456" not in redacted_generic
    assert "sk-abcdefgh12345678" not in redacted_generic
    assert "supersecretpass" not in redacted_generic
    assert "https://[REDACTED]@example.com/path" in redacted_generic

    clean = _sanitize_event_payload(
        {
            "kind": "agent_end_diagnostics",
            "Authorization": f"Bearer {secret}",
            "API_KEY": "sk-topkey-1234567890",
            "X-API-Key": "x-api-key-top-secret",
            "Password": "password-case-secret",
            "Secret": "secret-case-secret",
            "token": "token-case-secret",
            "roles": {"assistant": 2, "toolResult": 1},
            f"name-{secret}": "safe value",
            "nested_key": {
                f"inner-name-{secret}": {"note": "ok", "leak": secret},
            },
            "depth_list": [[[secret, f"Bearer {secret}"]]],
            "depth_dict": {
                "a": {
                    "b": {
                        secret: f"url https://u:{secret}@host.example/x",
                        "normal": "ok",
                    }
                }
            },
            "tool_names": ["probe_cipher_python", "submit_and_verify_cipher"],
        },
        secret=secret,
    )
    dumped = json.dumps(clean)
    assert secret not in dumped
    assert "sk-topkey-1234567890" not in dumped
    assert "x-api-key-top-secret" not in dumped
    assert "password-case-secret" not in dumped
    assert "secret-case-secret" not in dumped
    assert "token-case-secret" not in dumped
    assert clean["roles"] == {"assistant": 2, "toolResult": 1}
    assert clean["tool_names"] == [
        "probe_cipher_python",
        "submit_and_verify_cipher",
    ]
    for sensitive in (
        "Authorization",
        "API_KEY",
        "X-API-Key",
        "Password",
        "Secret",
        "token",
    ):
        assert sensitive not in clean


def test_coerce_spec_preserves_kat_vector_aliases() -> None:
    from cipher_agent.extraction.tools import coerce_spec_for_validation

    base_spec: dict[str, Any] = {
        "name": "ToyARX32",
        "family": "ARX",
        "block_bits": 32,
        "key_bits": 64,
        "total_rounds": 4,
        "final_round": {"operations": ["xor"]},
    }
    kat_item = {
        "plaintext": "01234567",
        "key": "0011223344556677",
        "ciphertext": "deadbeef",
        "rounds": 4,
    }
    for alias in ("kat_vector", "kats", "test_vectors", "KAT_VECTOR"):
        coerced = coerce_spec_for_validation({**base_spec, alias: [kat_item]})
        assert len(coerced["kat_vectors"]) == 1
        assert coerced["kat_vectors"][0]["plaintext_hex"] == "01234567"
        assert coerced["kat_vectors"][0]["key_hex"] == "0011223344556677"
        assert coerced["kat_vectors"][0]["ciphertext_hex"] == "deadbeef"


def test_real_pi_sdk_probe_cap_blocks_third_pre_submit_probe(tmp_path: Path) -> None:
    status = probe_pi_extractor_runtime()
    if not status.ready:
        pytest.skip(f"Pi SDK worker not built: {status.reason}")

    kat = _compute_reference_kat()
    server, base_url, mock_state = _start_mock_openai_server(
        kat, scenario="probe_cap"
    )
    canary_secret = "sk-probe-cap-canary-secret-998877"
    try:
        src_path = tmp_path / "toy_arx_probe_cap.txt"
        src_path.write_text(
            "ToyARX32 32-bit block, 64-bit key, 4 rounds.\n"
            f"Test Vector: PT={kat.plaintext_hex} KEY={kat.key_hex} CT={kat.ciphertext_hex}\n",
            encoding="utf-8",
        )
        doc = IngestedDocument(
            source_path=str(src_path),
            source_kind="text",
            source_sha256="c" * 64,
            text=src_path.read_text(encoding="utf-8"),
            page_count=1,
            ocr_used=False,
        )
        store = RunStore.claim(tmp_path / "runs", "pi-probe-cap")
        store.start_attempt()
        llm = GuardedLLMClient(
            max_calls=20,
            config=LLMConfig(
                api_key=canary_secret,
                base_url=base_url,
                api_type="openai-completions",
                model="mock-pi-model",
                temperature=0.0,
                timeout_sec=30.0,
            ),
        )
        artifact = extract_and_verify_cipher_via_pi(
            doc,
            llm,
            store,
            max_repairs=3,
            max_tool_calls=12,
            external_kats=[kat],
        )
        assert artifact.verification.passed is True

        events = [
            json.loads(line)
            for line in store.events_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        probe_calls = [
            ev
            for ev in events
            if ev.get("kind") == "tool_call"
            and ev.get("tool") == "probe_cipher_python"
        ]
        assert len(probe_calls) == 2
        guard_events = [
            ev for ev in events if ev.get("kind") == "tool_guard"
        ]
        assert guard_events
        assert guard_events[0]["reason"] == "probe_limit_before_submit"
        assert any(
            "PROBE_LIMIT_REACHED" in json.dumps(payload)
            for payload in mock_state["payloads"][3:]
        )
        assert any(ev.get("kind") == "agent_end_diagnostics" for ev in events)
        assert canary_secret not in store.events_path.read_text(encoding="utf-8")
    finally:
        server.shutdown()
        server.server_close()


def test_real_pi_sdk_local_endpoint_defaults_low_thinking_and_no_images(
    tmp_path: Path,
) -> None:
    status = probe_pi_extractor_runtime()
    if not status.ready:
        pytest.skip(f"Pi SDK worker not built: {status.reason}")

    kat = _compute_reference_kat()
    server, base_url, mock_state = _start_mock_openai_server(
        kat, scenario="quick_submit"
    )
    canary_secret = "sk-local-endpoint-canary-secret-998877"
    try:
        doc = IngestedDocument(
            source_path=str(tmp_path / "toy_arx_paper.pdf"),
            source_kind="pdf",
            source_sha256="d" * 64,
            text=(
                "--- PAGE 1 ---\nToyARX32 32-bit block, 64-bit key, 4 rounds.\n"
                f"Test Vector: PT={kat.plaintext_hex} KEY={kat.key_hex} "
                f"CT={kat.ciphertext_hex}\n"
            ),
            page_count=1,
            ocr_used=False,
        )
        store = RunStore.claim(tmp_path / "runs", "pi-local-defaults")
        store.start_attempt()
        llm = GuardedLLMClient(
            max_calls=20,
            config=LLMConfig(
                api_key=canary_secret,
                base_url=base_url,
                api_type="openai-completions",
                model="qwen4-35b-a3b-custom-qwen4-abliterated-ultra",
                temperature=0.0,
                timeout_sec=30.0,
                thinking_level=None,
            ),
        )
        artifact = extract_and_verify_cipher_via_pi(
            doc,
            llm,
            store,
            max_repairs=1,
            max_tool_calls=8,
            external_kats=[kat],
        )
        assert artifact.verification.passed is True

        first_req = mock_state["requests"][0]
        assert "render_pdf_page_image" not in first_req["tool_names"]
        assert set(first_req["tool_names"]) == {
            "search_document",
            "read_document_pages",
            "probe_cipher_python",
            "submit_and_verify_cipher",
        }
        first_payload = mock_state["payloads"][0]
        assert first_payload.get("reasoning_effort") == "low"

        events = [
            json.loads(line)
            for line in store.events_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        started = next(
            ev for ev in events if ev.get("event") == "cipher_extraction_started"
        )
        assert started["local_endpoint"] is True
        assert started["supports_vision"] is False
        assert started["llm_thinking_level"] is None
        assert started["llm_thinking_level_effective"] == "low"
        assert started["llm_thinking_level_default_applied"] is True
        session_started = next(
            ev for ev in events if ev.get("kind") == "session_started"
        )
        assert session_started["thinking_level"] == "low"
        assert session_started["can_render_images"] is False
        assert canary_secret not in store.events_path.read_text(encoding="utf-8")
    finally:
        server.shutdown()
        server.server_close()

def test_real_pi_sdk_allows_probe_after_first_failed_submission(
    tmp_path: Path,
) -> None:
    status = probe_pi_extractor_runtime()
    if not status.ready:
        pytest.skip(f"Pi SDK worker not built: {status.reason}")

    kat = _compute_reference_kat()
    server, base_url, mock_state = _start_mock_openai_server(
        kat, scenario="post_submit_probe"
    )
    canary_secret = "sk-post-submit-probe-canary-998877"
    try:
        src_path = tmp_path / "toy_arx_post_probe.txt"
        src_path.write_text(
            "ToyARX32 32-bit block, 64-bit key, 4 rounds.\n"
            f"Test Vector: PT={kat.plaintext_hex} KEY={kat.key_hex} CT={kat.ciphertext_hex}\n",
            encoding="utf-8",
        )
        doc = IngestedDocument(
            source_path=str(src_path),
            source_kind="text",
            source_sha256="e" * 64,
            text=src_path.read_text(encoding="utf-8"),
            page_count=1,
            ocr_used=False,
        )
        store = RunStore.claim(tmp_path / "runs", "pi-post-probe")
        store.start_attempt()
        llm = GuardedLLMClient(
            max_calls=20,
            config=LLMConfig(
                api_key=canary_secret,
                base_url=base_url,
                api_type="openai-completions",
                model="mock-pi-model",
                temperature=0.0,
                timeout_sec=30.0,
            ),
        )
        artifact = extract_and_verify_cipher_via_pi(
            doc,
            llm,
            store,
            max_repairs=3,
            max_tool_calls=12,
            external_kats=[kat],
        )
        assert artifact.verification.passed is True

        events = [
            json.loads(line)
            for line in store.events_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        probe_calls = [
            ev
            for ev in events
            if ev.get("kind") == "tool_call"
            and ev.get("tool") == "probe_cipher_python"
        ]
        assert len(probe_calls) == 3
        assert not any(ev.get("kind") == "tool_guard" for ev in events)
        assert canary_secret not in store.events_path.read_text(encoding="utf-8")
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("level", ["xhigh", "max"])
def test_real_pi_sdk_preserves_explicit_high_thinking_levels(
    tmp_path: Path,
    level: str,
) -> None:
    status = probe_pi_extractor_runtime()
    if not status.ready:
        pytest.skip(f"Pi SDK worker not built: {status.reason}")

    kat = _compute_reference_kat()
    server, base_url, mock_state = _start_mock_openai_server(
        kat, scenario="quick_submit"
    )
    canary_secret = "sk-thinking-level-canary-998877"
    try:
        src_path = tmp_path / f"toy_arx_{level}.txt"
        src_path.write_text(
            "ToyARX32 32-bit block, 64-bit key, 4 rounds.\n"
            f"Test Vector: PT={kat.plaintext_hex} KEY={kat.key_hex} CT={kat.ciphertext_hex}\n",
            encoding="utf-8",
        )
        doc = IngestedDocument(
            source_path=str(src_path),
            source_kind="text",
            source_sha256="f" * 64,
            text=src_path.read_text(encoding="utf-8"),
            page_count=1,
            ocr_used=False,
        )
        store = RunStore.claim(tmp_path / "runs", f"pi-thinking-{level}")
        store.start_attempt()
        llm = GuardedLLMClient(
            max_calls=20,
            config=LLMConfig(
                api_key=canary_secret,
                base_url=base_url,
                api_type="openai-completions",
                model="mock-pi-model",
                temperature=0.0,
                timeout_sec=30.0,
                thinking_level=level,  # type: ignore[arg-type]
            ),
        )
        artifact = extract_and_verify_cipher_via_pi(
            doc,
            llm,
            store,
            max_repairs=1,
            max_tool_calls=8,
            external_kats=[kat],
        )
        assert artifact.verification.passed is True

        first_payload = mock_state["payloads"][0]
        assert first_payload.get("reasoning_effort") == level
        events = [
            json.loads(line)
            for line in store.events_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        session_started = next(
            ev for ev in events if ev.get("kind") == "session_started"
        )
        assert session_started["thinking_level"] == level
        assert session_started["requested_thinking_level"] == level
        assert session_started["thinking_level_clamped"] is False
    finally:
        server.shutdown()
        server.server_close()

