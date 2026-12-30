from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from cipher_agent.innovation1.data import load_cipher_module_from_path
from cipher_agent.innovation2.peelers import (
    FeistelBranchPeeler,
    build_peeler,
    detect_feistel_branch_mapping,
)
from cipher_agent.innovation2.runner import (
    _build_peel_target,
    _encrypt_bits,
    _train_peeler,
    run_innovation2_experiment,
)
from cipher_agent.schemas.cipher_spec import (
    CipherSpecIR,
    FinalRoundSpec,
    SandboxVerificationReport,
    VerifiedCipherArtifact,
    WordLayout,
)
from cipher_agent.schemas.experiment import BudgetPolicy
from cipher_agent.schemas.representation import RepresentationSpec, TopologyDiagnosis
from cipher_agent.storage import RunStore

_SIMON32_SOURCE = '''\
from __future__ import annotations

import numpy as np

BLOCK_BITS = 32
KEY_BITS = 64
TOTAL_ROUNDS = 32

_Z0 = 0b01100111000011010100100010111110110011100001101010010001011111


def _rol16(x: np.ndarray, r: int) -> np.ndarray:
    x32 = x.astype(np.uint32)
    return (((x32 << r) | (x32 >> (16 - r))) & 0xFFFF).astype(np.uint16)


def _ror16_int(x: int, r: int) -> int:
    return ((x >> r) | ((x << (16 - r)) & 0xFFFF)) & 0xFFFF


def _bits_to_words(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = np.asarray(bits, dtype=np.uint8)
    shifts = np.arange(15, -1, -1, dtype=np.uint32)
    left = (b[:, :16].astype(np.uint32) << shifts[None, :]).sum(axis=1).astype(np.uint16)
    right = (b[:, 16:].astype(np.uint32) << shifts[None, :]).sum(axis=1).astype(np.uint16)
    return left, right


def _words_to_bits(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    shifts = np.arange(15, -1, -1, dtype=np.uint32)
    l_bits = ((left.astype(np.uint32)[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
    r_bits = ((right.astype(np.uint32)[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
    return np.concatenate([l_bits, r_bits], axis=1)


def expand_key(master_key: bytes, total_rounds: int) -> list[int]:
    words = [int.from_bytes(master_key[i * 2 : (i + 1) * 2], "big") for i in range(4)]
    k = list(reversed(words))
    for i in range(4, total_rounds):
        tmp = _ror16_int(k[i - 1], 3) ^ k[i - 3]
        tmp ^= _ror16_int(tmp, 1)
        z_bit = (_Z0 >> (61 - ((i - 4) % 62))) & 1
        k.append((~k[i - 4] ^ tmp ^ z_bit ^ 3) & 0xFFFF)
    return k[:total_rounds]


def encrypt_round(state: np.ndarray, round_key: int, round_idx: int) -> np.ndarray:
    del round_idx
    x, y = _bits_to_words(state)
    f = (_rol16(x, 1) & _rol16(x, 8)) ^ _rol16(x, 2)
    new_x = (y ^ f ^ np.uint16(round_key & 0xFFFF)).astype(np.uint16)
    return _words_to_bits(new_x, x)


def encrypt_blocks(plaintexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
    state = np.asarray(plaintexts, dtype=np.uint8)
    keys = expand_key(key, rounds)
    for idx in range(rounds):
        state = encrypt_round(state, keys[idx], idx)
    return state


def decrypt_blocks(ciphertexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
    state = np.asarray(ciphertexts, dtype=np.uint8)
    keys = expand_key(key, rounds)
    for idx in range(rounds - 1, -1, -1):
        new_x, x = _bits_to_words(state)
        f = (_rol16(x, 1) & _rol16(x, 8)) ^ _rol16(x, 2)
        y = (new_x ^ f ^ np.uint16(keys[idx] & 0xFFFF)).astype(np.uint16)
        state = _words_to_bits(x, y)
    return state
'''

_OPAQUE_FEISTEL_SOURCE = '''\
from __future__ import annotations

import hashlib
import numpy as np

BLOCK_BITS = 32
KEY_BITS = 64
TOTAL_ROUNDS = 4


def _opaque_f(half_bits: np.ndarray, rk: int) -> np.ndarray:
    n = half_bits.shape[0]
    out = np.zeros((n, 16), dtype=np.uint8)
    rk_bytes = int(rk).to_bytes(4, "big")
    for idx in range(n):
        packed = np.packbits(half_bits[idx]).tobytes()
        digest = hashlib.sha256(packed + rk_bytes).digest()
        val = int.from_bytes(digest[:2], "big")
        for bit in range(16):
            out[idx, bit] = (val >> (15 - bit)) & 1
    return out


def expand_key(master_key: bytes, total_rounds: int) -> list[dict[str, int | bool]]:
    base = int.from_bytes(master_key[:4], "big")
    return [
        {
            "rk": (base + 0x9E3779B9 * (i + 1)) & 0xFFFFFFFF,
            "wk": (base ^ 0xA55A) & 0xFFFF,
            "last": i == total_rounds - 1,
        }
        for i in range(total_rounds)
    ]


def encrypt_round(
    state: np.ndarray, round_key: dict[str, int | bool], round_idx: int
) -> np.ndarray:
    del round_idx
    st = np.asarray(state, dtype=np.uint8)
    left = st[:, :16]
    right = st[:, 16:]
    f_out = _opaque_f(left, int(round_key["rk"]))
    y = right ^ f_out
    if bool(round_key["last"]):
        wk = int(round_key["wk"])
        wk_bits = np.array([(wk >> (15 - b)) & 1 for b in range(16)], dtype=np.uint8)
        return np.concatenate([left ^ wk_bits[None, :], y], axis=1).astype(np.uint8)
    return np.concatenate([y, left], axis=1).astype(np.uint8)


def encrypt_blocks(plaintexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
    st = np.asarray(plaintexts, dtype=np.uint8)
    keys = expand_key(key, rounds)
    for i in range(rounds):
        st = encrypt_round(st, keys[i], i)
    return st


def decrypt_blocks(ciphertexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
    st = np.asarray(ciphertexts, dtype=np.uint8)
    keys = expand_key(key, rounds)
    for i in range(rounds - 1, -1, -1):
        rk = keys[i]
        a, b = st[:, :16], st[:, 16:]
        if bool(rk["last"]):
            wk = int(rk["wk"])
            wk_bits = np.array([(wk >> (15 - bit)) & 1 for bit in range(16)], dtype=np.uint8)
            left = a ^ wk_bits[None, :]
            right = b ^ _opaque_f(left, int(rk["rk"]))
        else:
            left = b
            right = a ^ _opaque_f(left, int(rk["rk"]))
        st = np.concatenate([left, right], axis=1).astype(np.uint8)
    return st
'''


def test_build_peel_target_uses_true_intermediate_state_on_roadrunner() -> None:
    roadrunner_path = (
        Path(__file__).resolve().parents[2] / "examples" / "roadrunner128_verified.py"
    )
    assert roadrunner_path.is_file()
    module = load_cipher_module_from_path(roadrunner_path)
    spec = CipherSpecIR(
        name="RoadRunneR-128",
        family="Feistel",
        block_bits=64,
        key_bits=128,
        total_rounds=12,
        bit_order="MSB0",
        word_layout=WordLayout(num_words=2, word_bits=32),
        final_round=FinalRoundSpec(
            operations=["sbox", "linear_mix", "feistel_xor", "whitening"],
            has_bit_permutation=False,
            has_word_rotations=False,
            word_rotations=[],
            has_modular_addition=False,
            has_linear_mix=True,
            feistel_like=True,
        ),
    )
    rng = np.random.default_rng(7)
    pts = rng.integers(0, 2, size=(256, 64), dtype=np.uint8)
    key = bytes(range(16))

    c4 = torch.from_numpy(_encrypt_bits(module, pts, key, 4, 64).astype(np.float32))
    s3_true = _build_peel_target(module, spec, key, pts, 3, total_round=4)
    s3_naive = _build_peel_target(module, spec, key, pts, 3)

    # True S_3 shares the whitened left half with C_4: mapping (0, 0) detected.
    assert detect_feistel_branch_mapping(c4, s3_true) == (0, 0)
    # Naive encrypt_blocks(..., 3) uses different countdown constants and breaks correlation.
    assert detect_feistel_branch_mapping(c4, s3_naive) is None


def test_detect_feistel_branch_mapping_handles_swap_and_non_feistel(
    tmp_path: Path,
) -> None:
    simon_path = tmp_path / "simon32.py"
    simon_path.write_text(_SIMON32_SOURCE, encoding="utf-8")
    simon = load_cipher_module_from_path(simon_path)

    rng = np.random.default_rng(11)
    pts = rng.integers(0, 2, size=(256, 32), dtype=np.uint8)
    key = bytes(range(8))
    spec = CipherSpecIR(
        name="SIMON32-64",
        family="Feistel",
        block_bits=32,
        key_bits=64,
        total_rounds=32,
        bit_order="MSB0",
        word_layout=WordLayout(num_words=2, word_bits=16),
        final_round=FinalRoundSpec(
            operations=["bit_and", "word_rot", "feistel_xor"],
            has_bit_permutation=False,
            has_word_rotations=True,
            word_rotations=[1, 2, 8],
            has_modular_addition=False,
            has_linear_mix=False,
            feistel_like=True,
        ),
    )

    c4 = torch.from_numpy(_encrypt_bits(simon, pts, key, 4, 32).astype(np.float32))
    s3 = _build_peel_target(simon, spec, key, pts, 3, total_round=4)
    # Standard swap Feistel: input right half (1) maps to target left half (0).
    assert detect_feistel_branch_mapping(c4, s3) == (1, 0)

    # Both halves linear (pure identity / XOR) or invalid sample_cap must return None.
    x = torch.randint(0, 2, (128, 32)).float()
    assert detect_feistel_branch_mapping(x, x) is None
    assert detect_feistel_branch_mapping(x, 1.0 - x) is None
    assert detect_feistel_branch_mapping(c4, s3, sample_cap=0) is None

    # rounds_before_peel=0 returns plaintext copy; missing encrypt_round falls back cleanly.
    s0 = _build_peel_target(simon, spec, key, pts[:16], 0, total_round=1)
    assert torch.equal(s0, torch.from_numpy(pts[:16].astype(np.float32)))

    class _EncryptBlocksOnly:
        def encrypt_blocks(self, p: np.ndarray, k: bytes, r: int) -> np.ndarray:
            return np.asarray(simon.encrypt_blocks(p, k, r), dtype=np.uint8)

    s3_fallback = _build_peel_target(
        _EncryptBlocksOnly(), spec, key, pts[:16], 3, total_round=4
    )
    assert torch.equal(s3_fallback, s3[:16])


def test_feistel_branch_peeler_state_dict_and_simon32_1round_convergence(
    tmp_path: Path,
) -> None:
    torch.manual_seed(20261230)
    word_layout = WordLayout(num_words=2, word_bits=16)
    peeler = build_peeler(
        "feistel_branch_peeler",
        32,
        word_layout,
        copy_src=1,
        copy_dst=0,
    )
    assert isinstance(peeler, FeistelBranchPeeler)

    # Round-trip state_dict preserves branch_map even when reconstructed with defaults.
    sample_x = torch.randint(0, 2, (8, 32)).float()
    peeler.eval()
    with torch.no_grad():
        expected_out = peeler(sample_x)
    reloaded = build_peeler("feistel_branch_peeler", 32, word_layout)
    reloaded.load_state_dict(peeler.state_dict(), strict=True)
    reloaded.eval()
    with torch.no_grad():
        actual_out = reloaded(sample_x)
    assert torch.allclose(expected_out, actual_out, atol=1e-6)

    # Train 1-round Simon32 inverse peeler on CPU and verify F-branch convergence.
    simon_path = tmp_path / "simon32.py"
    simon_path.write_text(_SIMON32_SOURCE, encoding="utf-8")
    simon = load_cipher_module_from_path(simon_path)
    rng = np.random.default_rng(42)
    pts = rng.integers(0, 2, size=(5000, 32), dtype=np.uint8)
    key = bytes([0x19, 0x18, 0x11, 0x10, 0x09, 0x08, 0x01, 0x00])
    spec = CipherSpecIR(
        name="SIMON32-64",
        family="Feistel",
        block_bits=32,
        key_bits=64,
        total_rounds=32,
        bit_order="MSB0",
        word_layout=word_layout,
        final_round=FinalRoundSpec(
            operations=["bit_and", "word_rot", "feistel_xor"],
            has_bit_permutation=False,
            has_word_rotations=True,
            word_rotations=[1, 2, 8],
            has_modular_addition=False,
            has_linear_mix=False,
            feistel_like=True,
        ),
    )
    c4 = torch.from_numpy(_encrypt_bits(simon, pts, key, 4, 32).astype(np.float32))
    s3 = _build_peel_target(simon, spec, key, pts, 3, total_round=4)

    fit = _train_peeler(
        peeler,
        train_inputs=c4[:4000],
        train_targets=s3[:4000],
        dev_inputs=c4[4000:4500],
        dev_targets=s3[4000:4500],
        test_inputs=c4[4500:],
        test_targets=s3[4500:],
        epochs=15,
        batch_size=128,
        seed=2026,
        device=torch.device("cpu"),
        active_slice=(16, 32),
    )
    assert fit.active_bit_acc is not None
    assert fit.active_bit_acc >= 0.90
    assert fit.bit_acc >= 0.95
    assert fit.exact_block_acc >= 0.50


def test_feistel_active_branch_gate_rejects_copy_only_false_positive(
    tmp_path: Path,
) -> None:
    torch.manual_seed(20261230)
    module_path = tmp_path / "opaque_feistel.py"
    module_path.write_text(_OPAQUE_FEISTEL_SOURCE, encoding="utf-8")
    code_sha = hashlib.sha256(module_path.read_bytes()).hexdigest()

    spec = CipherSpecIR(
        name="OPAQUE-FEISTEL-32",
        family="Feistel",
        block_bits=32,
        key_bits=64,
        total_rounds=4,
        bit_order="MSB0",
        word_layout=WordLayout(num_words=2, word_bits=16),
        final_round=FinalRoundSpec(
            operations=["opaque_f", "feistel_xor", "whitening"],
            has_bit_permutation=False,
            has_word_rotations=False,
            word_rotations=[],
            has_modular_addition=False,
            has_linear_mix=False,
            feistel_like=True,
        ),
    )
    artifact = VerifiedCipherArtifact(
        spec=spec,
        module_path=str(module_path),
        code_sha256=code_sha,
        verification=SandboxVerificationReport(
            passed=True,
            ast_safe=True,
            roundtrip_ok=True,
            kat_status="UNVERIFIED_NO_KAT",
            avalanche_ok=True,
            code_sha256=code_sha,
            errors=[],
        ),
    )
    rep = RepresentationSpec(
        name="R0+",
        kind="R0+",
        block_bits=32,
        channels=3,
        length=32,
    )
    diagnosis = TopologyDiagnosis(
        block_bits=32,
        coupling_pairs=[(0, 1)],
        detected_word_grid=(2, 16),
        detected_word_rotations=None,
        detected_permutation=None,
        feistel_derived_verified=True,
        candidates=[rep],
        selected_representation="R0+",
    )
    budget = BudgetPolicy(
        execution_mode="demo_fast",
        device="cpu",
        train_samples=512,
        dev_samples=128,
        test_samples=256,
        batch_size=64,
        epochs=1,
        scan_train_samples=64,
        scan_dev_samples=32,
        scan_test_samples=32,
        scan_epochs=1,
        max_scan_rounds=2,
        max_peel_rounds=1,
        peel_epochs=4,
        fusion_epochs=1,
        seed=20261230,
    )
    store = RunStore.claim(tmp_path / "runs", "feistel-gate-check")
    store.start_attempt()
    result = run_innovation2_experiment(
        artifact,
        diagnosis,
        rep,
        "00000001",
        budget,
        store,
        forced_round=2,
    )
    assert len(result.peel_probes) == 1
    probe = result.peel_probes[0]
    assert probe.peeler_kind == "feistel_branch_peeler"
    # Total bit_acc is ~0.75 because the whitened left half is trivially copied,
    # while active_bit_acc on the opaque F-branch stays near 0.50 -> must reject.
    assert probe.bit_acc >= 0.70
    assert probe.active_bit_acc is not None
    assert probe.active_bit_acc < 0.55
    assert probe.feasible is False
    assert result.selected_peel_rounds == 0
    assert result.selected_peeler_kind is None
    assert result.arms == []
    assert store.verify_manifest() is True
