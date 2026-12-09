# AES‑128 第 1–4 轮输出预测 Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development. Worktree `.superpowers/sdd/2026-12-09-aes128-prediction-frontier/repo` at `6fde3433c0815fc31bd46ed39fd3b2aec8d6ade6`.

**Goal:** Validate a bounded synthetic AES‑128 full-output prediction benchmark and measure the number of exact 128-bit output blocks. Its exact-block coverage is the input to planning a later state-pair experiment.

**Architecture:** Public AES specification verification and round sampling in the cipher module. Prediction, label materialization and scoring use distinct modules in one experiment plugin. Native fitting and checkpoint admission reuse `direct_block.fit`. The phase-2 experiment has its own budget and independent panels.

**Tech Stack:** Python, NumPy, PyTorch and the existing Cipher Lab CLI.

**Spec:** [Design](/workspace/blockcipher-structure-adaptive-nd-v3/docs/superpowers/specs/2026-12-09-aes128-prediction-frontier-design.md).

- [ ] Add `cipher-lab/src/cipher_lab/ciphers/aes128.py` with `encrypt_prefixes(plaintexts: NDArray[np.uint8], key: bytes, rounds: tuple[int, ...]) -> dict[int, NDArray[np.uint8]]`. Accept canonical `[N,16]` NIST byte order, `1 <= N <= 65_536`, key length 16, round points 0–4 and 10. Record standard states after AddRoundKey. Check independent NIST published values R0–R4 and C10. Test bounded shape, immutability, batch/scalar parity, unsupported rounds and standard 10-round vectors. It is a public fixture only at engineering time. Cipher code is independent of training and scoring.
- [ ] Add `cipher-lab/plugins/cipher_lab_plugins/direct_block/aes128_prediction_frontier/score.py` with `measure(labels, logits, *, positive_counts, train_rows) -> dict[str, object]`, `valid_metrics(value, rows) -> bool`. Use input binary `uint8 [N,128]` and finite `float32 [N,128]`. Compute saved bit/whole-row counts, per-byte accuracy, BCE, and Jeffreys TRAIN baseline. Construct eight simultaneous accuracy intervals treating each row as unit. Keep prediction lists inside the scorer. Validate correct counts with handcrafted artificial logits and test that one wrong bit changes the block count independently of mean bit accuracy.
- [ ] Set the public-wiring model, same geometry across four round targets. Use byte/group processing and a learned output head. Bind shape `[N,128]`, protected label-only keys, FP32 and fixed-e20 weight identity. Add a two-update artificial cycle with strict checkpoint round trip.
- [ ] Implement `config`, `data`, `runtime`, `training`, `cli`, and `report` for the frozen design. Fresh domain-separated sampling and late TEST after durable restore. Checkpoint evidence and TEST aggregates commit per completed slot. Release gate verifies stdlib-only configuration, complete source closure and hardware, and reports partial stops if any.
- [ ] Run focused regression tests, lint, typing, a clean-checkout lifecycle smoke and independent review. Formal training and remote publishing follow the project's compute confirmation; keep first local test scope limited to engineering fixtures.
- [ ] Read saved results by round and key. Estimate how many whole-block-correct anchors are available with a fresh candidate budget. Select follow-up design with explicit endpoint convention and coverage, then freeze a separate batch.
