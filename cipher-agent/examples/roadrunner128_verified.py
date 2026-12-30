from __future__ import annotations

from typing import Any

import numpy as np

SBOX = np.array([0, 8, 6, 13, 5, 15, 7, 12, 4, 14, 2, 3, 9, 1, 11, 10], dtype=np.uint8)
BLOCK_BITS = 64
KEY_BITS = 128
TOTAL_ROUNDS = 12


def _bits_to_bytes(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint8)
    b = bits.reshape(bits.shape[0], 8, 8)
    out = np.zeros((bits.shape[0], 8), dtype=np.uint8)
    for j in range(8):
        out = out | (((b[:, :, j] << (7 - j)) & 0xFF).astype(np.uint8))
    return out.astype(np.uint8)


def _bytes_to_bits(bs: np.ndarray) -> np.ndarray:
    bs = np.asarray(bs, dtype=np.uint8)
    n = bs.shape[0]
    out = np.zeros((n, 8, 8), dtype=np.uint8)
    for j in range(8):
        out[:, :, j] = (bs >> (7 - j)) & 1
    return out.reshape(n, 64).astype(np.uint8)


def _sbox_layer(y: np.ndarray) -> np.ndarray:
    n = y.shape[0]
    res = np.zeros((n, 4), dtype=np.uint8)
    for i in range(8):
        sh = 7 - i
        a = (y[:, 0] >> sh) & 1
        b = (y[:, 1] >> sh) & 1
        c = (y[:, 2] >> sh) & 1
        d = (y[:, 3] >> sh) & 1
        v = ((a << 3) | (b << 2) | (c << 1) | d).astype(np.uint8)
        s = SBOX[v]
        res[:, 0] = res[:, 0] | (((s >> 3) & 1) << sh)
        res[:, 1] = res[:, 1] | (((s >> 2) & 1) << sh)
        res[:, 2] = res[:, 2] | (((s >> 1) & 1) << sh)
        res[:, 3] = res[:, 3] | ((s & 1) << sh)
    return res.astype(np.uint8)


def _diffuse(y: np.ndarray) -> np.ndarray:
    x = y.astype(np.int32)
    r1 = ((x << 1) | (x >> 7)) & 0xFF
    r2 = ((x << 2) | (x >> 6)) & 0xFF
    return ((x ^ r1 ^ r2) & 0xFF).astype(np.uint8)


def _F(y: np.ndarray, rk: Any, ci: int) -> np.ndarray:
    cur = y
    for k in range(3):
        cur = _sbox_layer(cur)
        cur = _diffuse(cur)
        kb = np.array(rk[4 * k:4 * k + 4], dtype=np.uint8).reshape(1, 4)
        cur = cur ^ kb
        if k == 1:
            cur[:, 3] = cur[:, 3] ^ np.uint8(ci & 0xFF)
    cur = _sbox_layer(cur)
    return cur


def expand_key(master_key: bytes, total_rounds: int) -> list[Any]:
    kb = bytes(master_key)
    if len(kb) == 16:
        A, B, C, D = kb[0:4], kb[4:8], kb[8:12], kb[12:16]
        wk0 = list(A)
        wk1 = list(B)
        sched = [(B, C, D), (A, B, C), (D, A, B), (C, D, A)]
        period = 4
    elif len(kb) == 10:
        A, B, C, D, E = kb[0:2], kb[2:4], kb[4:6], kb[6:8], kb[8:10]
        wk0 = list(A + B)
        wk1 = list(C + D)
        sched = [
            (C + D, E + A, B + C),
            (D + E, A + B, C + D),
            (E + A, B + C, D + E),
            (A + B, C + D, E + A),
            (B + C, D + E, A + B),
        ]
        period = 5
    else:
        raise ValueError("RoadRunneR supports 80-bit or 128-bit keys")
    keys: list[Any] = []
    for i in range(total_rounds):
        w = sched[i % period]
        rk = list(w[0]) + list(w[1]) + list(w[2])
        keys.append({
            "rk": rk,
            "ci": (total_rounds - i) & 0xFF,
            "wk0": wk0,
            "wk1": wk1,
            "first": i == 0,
            "last": i == total_rounds - 1,
        })
    return keys


def encrypt_round(state: np.ndarray, round_key: Any, round_idx: int) -> np.ndarray:
    st = np.asarray(state, dtype=np.uint8)
    xb = _bits_to_bytes(st)
    L = xb[:, 0:4].copy()
    R = xb[:, 4:8].copy()
    if round_key.get("first", False):
        L = L ^ np.array(round_key["wk0"], dtype=np.uint8).reshape(1, 4)
    fo = _F(L, round_key["rk"], round_key["ci"])
    Y = R ^ fo
    if round_key.get("last", False):
        Lout = L ^ np.array(round_key["wk1"], dtype=np.uint8).reshape(1, 4)
        Rout = Y
    else:
        Lout = Y
        Rout = L
    out = np.concatenate([Lout, Rout], axis=1).astype(np.uint8)
    return _bytes_to_bits(out)


def decrypt_round(state: np.ndarray, round_key: Any, round_idx: int) -> np.ndarray:
    st = np.asarray(state, dtype=np.uint8)
    xb = _bits_to_bytes(st)
    A = xb[:, 0:4]
    B = xb[:, 4:8]
    if round_key.get("last", False):
        L = A ^ np.array(round_key["wk1"], dtype=np.uint8).reshape(1, 4)
        R = B ^ _F(L, round_key["rk"], round_key["ci"])
    else:
        L = B.copy()
        R = A ^ _F(L, round_key["rk"], round_key["ci"])
    if round_key.get("first", False):
        L = L ^ np.array(round_key["wk0"], dtype=np.uint8).reshape(1, 4)
    out = np.concatenate([L, R], axis=1).astype(np.uint8)
    return _bytes_to_bits(out)


def encrypt_blocks(plaintexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
    st = np.asarray(plaintexts, dtype=np.uint8)
    keys = expand_key(key, rounds)
    for i in range(rounds):
        st = encrypt_round(st, keys[i], i)
    return st.astype(np.uint8)


def decrypt_blocks(ciphertexts: np.ndarray, key: bytes, rounds: int) -> np.ndarray:
    st = np.asarray(ciphertexts, dtype=np.uint8)
    keys = expand_key(key, rounds)
    for i in range(rounds - 1, -1, -1):
        st = decrypt_round(st, keys[i], i)
    return st.astype(np.uint8)
