"""Strict saved-only completion validation and Chinese public reports (stdlib)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from html import escape
from typing import Any, cast

from cipher_lab.config import Policy

from . import config, geometry, identity, reference, score
from .score import equal, integer, number, record


@dataclass(frozen=True)
class _Settings:
    """Explicit typed artificial-fixture seam; production always uses config.recipe()."""

    recipe: dict[str, object]


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _identity(value: object, source_sha: str) -> dict[str, object]:
    v = record(value)
    if (
        v.get("method") != config.METHOD
        or v.get("model_identity") != geometry.MODEL_IDENTITY
        or v.get("source_sha256") != source_sha
    ):
        raise ValueError("wrong completion identity")
    return v


def _audit(test: dict[str, object], recipe: dict[str, object]) -> None:
    for split in ("train", "test"):
        if integer(test.get(f"{split}_rows")) != integer(recipe[f"{split}_rows"]):
            raise ValueError("wrong public panel rows")
        expected = record(recipe["panel"])[f"{split}_plaintext_sha256"]
        if test.get(f"{split}_plaintext_sha256") != expected:
            raise ValueError("wrong ordered plaintext identity")
    if test.get("key_archive_sha256") != config.KEY_ARCHIVE_SHA256:
        raise ValueError("wrong original archive identity")
    keys = record(test.get("key_sha256"), set(config.CIPHERS))
    record(test.get("key_archive_ids"), set(config.CIPHERS))
    archives = record(test.get("key_archives"), {"routed64-v1", "simeck-cham-v1"})
    for value in archives.values():
        record(value, {"bytes", "sha256"})
    for cipher in config.CIPHERS:
        pair = record(keys[cipher], {"k01", "k02"})
        if identity.digest(pair["k01"]) == identity.digest(pair["k02"]):
            raise ValueError("duplicate public key identity")
    for slot in config.SLOTS:
        identity.key_digest(test, slot)


def _cells(
    saved: dict[str, object], settings: _Settings
) -> tuple[dict[str, object], dict[str, object]]:
    summary = record(saved["summary"])
    source = record(saved["source"])
    if not source:
        raise ValueError("missing source inventory")
    for digest in source.values():
        identity.digest(digest)
    source_sha = identity.canonical_sha(source)
    test = _identity(summary.get("test"), source_sha)
    if set(summary) != {"reason", "test"}:
        _identity(summary, source_sha)
    keys, activated, bindings = (
        record(test.get(k), None) for k in ("keys", "activated", "bindings")
    )
    if (
        not set(keys) <= set(config.SLOTS)
        or set(activated) != set(keys)
        or not set(keys) <= set(bindings) <= set(config.SLOTS)
        or any(v is not True for v in activated.values())
    ):
        raise ValueError("invalid committed TEST matrix")
    if keys or bindings or "key_archives" in test:
        _audit(test, settings.recipe)
    artifacts = record(saved.get("artifacts"))
    rows = integer(settings.recipe["test_rows"], 1)
    epochs = integer(settings.recipe["epochs"], 1)
    steps = epochs * (
        (integer(settings.recipe["train_rows"], 1) + integer(settings.recipe["batch_size"], 1) - 1)
        // integer(settings.recipe["batch_size"], 1)
    )
    seen_digests: set[str] = set()
    for slot, binding in bindings.items():
        b = record(binding, {"descriptor", "checkpoint_identity", "selected"})
        expected = identity.descriptor(
            slot, key_sha256=identity.key_digest(test, slot), source_sha256=source_sha
        )
        actual = record(b["descriptor"])
        if _canonical(actual) != _canonical(expected) or b[
            "checkpoint_identity"
        ] != identity.literal(actual):
            raise ValueError("wrong per-key checkpoint identity")
        selected = record(b["selected"], {"epoch", "step", "train_bce", "ref", "sha256"})
        if (
            integer(selected["epoch"]) != epochs
            or integer(selected["step"]) != steps
            or number(selected["train_bce"]) < 0
            or selected["ref"] != f"model/{slot}.pt"
        ):
            raise ValueError("not a fixed-final checkpoint")
        artifact = record(artifacts.get(f"model/{slot}.pt"), {"kind", "bytes", "sha256"})
        if (
            artifact["kind"] != "model"
            or not 0 < integer(artifact["bytes"]) <= integer(settings.recipe["checkpoint_bytes"])
            or identity.digest(artifact["sha256"]) != identity.digest(selected["sha256"])
        ):
            raise ValueError("wrong checkpoint artifact")
        digest = identity.digest(selected["sha256"])
        if digest in seen_digests:
            raise ValueError("duplicate per-key checkpoint bytes")
        seen_digests.add(digest)
    for slot, value in keys.items():
        score.validate(value, config.CELLS[slot][0], rows=rows)
    boundary = test.get("boundary")
    if boundary is not None and (
        set(keys) != set(config.SLOTS) or boundary != score.aggregate(keys)
    ):
        raise ValueError("wrong saved boundary")
    _arms(summary, test, settings.recipe, source_sha)
    return test, keys


def _arms(
    summary: dict[str, object], test: dict[str, object], recipe: dict[str, object], source_sha: str
) -> None:
    arms = record(summary.get("arms", {}))
    if not set(arms) <= set(config.SLOTS):
        raise ValueError("unknown partial arm")
    bindings, keys = record(test["bindings"]), record(test["keys"])
    if arms and not set(keys) <= set(arms):
        raise ValueError("missing committed arm")
    batch = integer(recipe["batch_size"], 1)
    steps = (integer(recipe["train_rows"], 1) + batch - 1) // batch
    for slot, value in arms.items():
        arm = record(value)
        cipher, rounds, key = config.CELLS[slot]
        for name, expected in dict(
            slot=slot, cipher=cipher, rounds=rounds, key=key, init_seed=config.INIT_SEED
        ).items():
            if type(arm.get(name)) is not type(expected) or arm[name] != expected:
                raise ValueError("wrong partial arm identity")
        if any(
            type(arm.get(k)) is not bool
            for k in ("fit_attempted", "fit_completed", "best_reloaded", "test_activated")
        ):
            raise ValueError("wrong partial stage flags")
        completed = integer(arm.get("epochs_completed"))
        curve = arm.get("train", [])
        if (
            type(curve) is not list
            or len(curve) != completed
            or completed > integer(recipe["epochs"])
        ):
            raise ValueError("wrong partial curve length")
        for epoch, point in enumerate(curve, 1):
            p = record(point, {"epoch", "step", "train_bce"})
            if (
                integer(p["epoch"]) != epoch
                or integer(p["step"]) != epoch * steps
                or number(p["train_bce"]) < 0
            ):
                raise ValueError("wrong partial curve point")
        if slot in keys and (
            completed != integer(recipe["epochs"])
            or any(
                arm[k] is not True
                for k in ("fit_attempted", "fit_completed", "best_reloaded", "test_activated")
            )
        ):
            raise ValueError("committed TEST requires a complete strictly restored fit")
        if "descriptor" in arm or arm["fit_attempted"]:
            desc = identity.descriptor(
                slot, key_sha256=identity.key_digest(test, slot), source_sha256=source_sha
            )
            actual = record(arm.get("descriptor"))
            if (
                _canonical(actual) != _canonical(desc)
                or arm.get("checkpoint_identity") != identity.literal(actual)
                or arm.get("wiring_sha") != geometry.wiring_sha(cipher)
                or integer(arm.get("parameters")) != config.PARAMETERS[cipher, rounds]
            ):
                raise ValueError("wrong partial model binding")
        if slot in bindings and any(
            _canonical(arm.get(k)) != _canonical(v) for k, v in record(bindings[slot]).items()
        ):
            raise ValueError("partial arm disagrees with committed binding")
        if arm["test_activated"] is not (slot in keys):
            raise ValueError("wrong partial TEST stage")


def _validate_complete(saved: dict[str, object], settings: _Settings) -> None:
    if saved.get("status") != "SUCCEEDED" or _canonical(saved.get("recipe")) != _canonical(
        settings.recipe
    ):
        raise ValueError("not the exact completion recipe")
    test, keys = _cells(saved, settings)
    if set(keys) != set(config.SLOTS) or test.get("boundary") is None:
        raise ValueError("incomplete 28-slot TEST matrix")
    summary = record(saved["summary"])
    if (
        summary.get("phase") != "COMPLETE"
        or summary.get("active_slot", "absent") is not None
        or summary.get("public_kat") != "PASSED"
        or summary.get("test_admitted") is not True
        or any(integer(summary.get(k)) != 0 for k in ("retry_count", "dev_selections"))
    ):
        raise ValueError("incomplete execution evidence")
    recipe = settings.recipe
    policy = record(
        saved.get("policy"),
        {
            "schema",
            "wall_seconds",
            "cpu_seconds",
            "deadline_utc",
            "rss_stop_bytes",
            "output_bytes",
            *config.CAPS,
        },
    )
    Policy(**cast(dict[str, Any], policy))
    device = record(summary.get("device"))
    for field, expected in dict(
        uuid=config.GPU_UUID, physical_gpu_index=1, logical_device="cuda:0", name="NVIDIA RTX A6000"
    ).items():
        if type(device.get(field)) is not type(expected) or device[field] != expected:
            raise ValueError("wrong admitted device identity")
    if integer(device.get("free_bytes_at_admission")) < config.GPU_FREE_BYTES:
        raise ValueError("insufficient admitted free device memory")
    for field, recipe_field in (
        ("wall_seconds", "wall_seconds"),
        ("cpu_seconds", "cpu_seconds"),
        ("rss_stop_bytes", "rss_bytes"),
        ("output_bytes", "output_bytes"),
    ):
        equal(policy[field], number(recipe[recipe_field]))
    counts, caps = record(saved["counts"]), record(recipe["count_caps"])
    for field, limit in (
        ("wall_elapsed_seconds", "wall_seconds"),
        ("cpu_elapsed_seconds", "cpu_seconds"),
    ):
        actual = number(counts.get(field))
        if not 0 <= actual <= number(policy[limit]):
            raise ValueError("invalid actual resource count")
    if integer(counts.get("rss_bytes")) > integer(policy["rss_stop_bytes"]):
        raise ValueError("invalid actual RSS count")
    for unit, amount in caps.items():
        n = integer(amount)
        if integer(policy[unit]) != n or any(
            integer(counts.get(f"{stage}_{unit}")) != n for stage in ("attempted", "completed")
        ):
            raise ValueError("incomplete exact counts")
    arms = record(summary.get("arms"), set(config.SLOTS))
    bindings = record(test["bindings"], set(config.SLOTS))
    steps_per_epoch = (
        integer(recipe["train_rows"]) + integer(recipe["batch_size"]) - 1
    ) // integer(recipe["batch_size"])
    for slot, value in arms.items():
        arm = record(value)
        cipher, rounds, key = config.CELLS[slot]
        for name, expected in dict(
            slot=slot,
            cipher=cipher,
            rounds=rounds,
            key=key,
            init_seed=config.INIT_SEED,
            parameters=config.PARAMETERS[cipher, rounds],
            wiring_sha=geometry.wiring_sha(cipher),
            epochs_completed=recipe["epochs"],
            **record(bindings[slot]),
        ).items():
            if type(arm.get(name)) is not type(expected) or _canonical(arm[name]) != _canonical(
                expected
            ):
                raise ValueError("wrong fit/checkpoint binding")
        if any(
            arm.get(name) is not True
            for name in ("fit_attempted", "fit_completed", "best_reloaded", "test_activated")
        ):
            raise ValueError("missing strict restore evidence")
        curve = arm.get("train")
        if type(curve) is not list or len(curve) != recipe["epochs"]:
            raise ValueError("missing 100 online TRAIN points")
        for epoch, value in enumerate(curve, 1):
            point = record(value, {"epoch", "step", "train_bce"})
            if (
                integer(point["epoch"]) != epoch
                or integer(point["step"]) != epoch * steps_per_epoch
                or number(point["train_bce"]) < 0
            ):
                raise ValueError("wrong online TRAIN curve")
        if record(arm["selected"])["train_bce"] != record(curve[-1])["train_bce"]:
            raise ValueError("wrong final TRAIN point")
    forwards = dict.fromkeys(
        ("attempted", "completed"), len(config.SLOTS) * integer(recipe["test_rows"])
    )
    expected_work = config.work_summary(counts, arms, test_forwards=forwards)
    if test.get("work") != expected_work or summary.get("work") != expected_work:
        raise ValueError("wrong work attribution")
    public = record(summary.get("panel"))
    if any(test.get(k) != v for k, v in public.items()) or not public:
        raise ValueError("wrong panel audit")


def validate_complete(saved: dict[str, object]) -> None:
    _validate_complete(saved, _Settings(config.recipe()))


def _report_files(saved: dict[str, object], settings: _Settings) -> dict[str, bytes]:
    if saved.get("status") not in ("SUCCEEDED", "FAILED", "STOPPED", "ALARM", "RUNNING"):
        raise ValueError("invalid saved status")
    test, keys = _cells(saved, settings)
    if saved["status"] == "SUCCEEDED":
        _validate_complete(saved, settings)
    run_id = saved.get("run_id")
    if run_id != config.RUN_ID or saved.get("run_ref") != f"data/{run_id}/run.json":
        raise ValueError("wrong saved run provenance")
    identity.digest(saved.get("run_sha256"))
    provenance = dict(
        schema=1, run_id=run_id, run_ref=saved["run_ref"], run_sha256=saved["run_sha256"]
    )
    lines = [
        "# 五算法完整状态预测补齐",
        "",
        f"状态：{saved['status']}；已保存 {len(keys)}/28 槽。",
        "未完成槽不补 0/50%。仅公开缩减轮数、本机合成两钥；不外推现实或跨 key 安全。",
        "",
        "## 方法与时序",
        "```text",
        "公开结构 + 明文 → routed LSTM → 64 logits",
        "标签侧独占原钥 → TRAIN → online TRAIN 100 点 → e100 model-only",
        "→ durable SHA → CPU strict restore → activate → 再核文件 SHA → late TEST",
        "→ 逐位/整块/BCE/56 项族行单位 CI → 保存 → RUNNING 时完整校验 → 唯一 finalize",
        "```",
        "online TRAIN 是训练批次在线损失，不是固定模型的严格 TRAIN 评价；未增加 TRAIN 前向。",
        "TEST 逐位区间用于 near-random/predictable；64 位置计数仅描述性，不挑最好位。",
        "r_usable 独立要求两钥整块 point accuracy 均 ≥98%，不假设轮数单调。",
        "",
        "## 保存 TEST",
        "| 槽 | 系列 | 位命中 | 整块命中 | BCE | 行单位 CI |",
        "|---|---|---|---|---|---|",
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="900" '
        'viewBox="0 0 1000 900"><title>保存 TEST 位准确率</title>'
    ]
    y = 22
    for slot, value in keys.items():
        v = record(value)
        for series in score.SERIES:
            m = record(v[series])
            lines.append(
                f"| {slot} | {series} | {m['correct_bits']}/{m['total_bits']} | "
                f"{m['correct_blocks']}/{m['rows']} | {number(m['bce']):.9g} | "
                f"[{number(m['ci_lo']):.5%}, {number(m['ci_hi']):.5%}] |"
            )
        m = record(v["model"])
        svg.append(
            f'<text x="0" y="{y}">{escape(slot)}</text><rect x="210" y="{y - 12}" '
            f'width="{600 * number(m["accuracy"]):.3f}" height="10" fill="#246"/>'
        )
        y += 25
    svg.append("</svg>")
    lines += ["", "## 64 位置正确计数（MSB0；描述性）"]
    for slot, value in keys.items():
        per_bit = record(record(value)["per_bit"])
        lines.append(f"- {slot}: rows={per_bit['rows']}; {per_bit['model_correct']}")
    lines += ["", "## online TRAIN 曲线（保存点，非严格 TRAIN eval）"]
    curves = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="220">'
        "<title>online TRAIN BCE</title>"
    ]
    for slot, value in record(record(saved["summary"]).get("arms", {})).items():
        curve = record(value).get("train", [])
        if type(curve) is list and curve:
            points = [record(p) for p in curve]
            lines.append(
                f"- {slot}: "
                + ", ".join(f"{p['epoch']}:{number(p['train_bce']):.7g}" for p in points)
            )
            coords = " ".join(
                f"{10 + 9 * integer(p['epoch'])},{200 - min(180.0, number(p['train_bce']) * 100)}"
                for p in points
            )
            curves.append(f'<polyline fill="none" stroke="#246" points="{coords}"/>')
    curves.append("</svg>")
    lines += [
        "",
        "## 旧新边界（不同批次）",
        "旧 R3/R4：冻结 public literal，原 family12 与原 CI；不加载权重、不重新评分。",
        "新 28 槽：family56。位预测边界与整块可用边界分开，R4 有信号也不外推 R5。",
        "| 算法 | 新批保存判定 | 旧 R3/R4 | r+d 规划 |",
        "|---|---|---|---|",
    ]
    # Presentation only: valid committed pairs remain informative even when the
    # complete-matrix boundary was never committed. Never fill the saved field.
    lines.append("新批展示为已保存双钥的描述性判定；缺任一钥为 UNKNOWN，不补全保存 boundary。")
    combined: list[str] = [
        "",
        "## 已知旧新结果联合规划（保留不同批次区间）",
        "| 算法 | 已测最大 r_usable | 已知首个 near-random | r+d |",
        "|---|---|---|---|",
    ]
    for cipher, suffix in (
        ("simon", 13),
        ("skinny", 8),
        ("speck", 8),
        ("simeck", 16),
        ("cham", 25),
    ):
        old_cells = []
        decisions: dict[str, str] = {}
        usable_rounds: list[int] = []
        near_rounds: list[int] = []
        for rounds in config.NEW_ROUNDS[cipher]:
            slots = [f"{cipher}-r{rounds}-k{k:02d}" for k in config.KEYS]
            if not all(slot in keys for slot in slots):
                decisions[str(rounds)] = "UNKNOWN"
                continue
            pair = [record(keys[slot]) for slot in slots]
            models = [record(p["model"]) for p in pair]
            if all(
                0.49 <= number(m["ci_lo"]) <= number(m["ci_hi"]) <= 0.51
                and number(p["bce_gain"]) <= 0.005
                for m, p in zip(models, pair, strict=True)
            ):
                decisions[str(rounds)] = "NEAR_RANDOM"
                near_rounds.append(rounds)
            elif all(
                number(m["ci_lo"]) > 0.51 and number(p["bce_gain"]) > 0
                for m, p in zip(models, pair, strict=True)
            ):
                decisions[str(rounds)] = "PREDICTABLE"
            else:
                decisions[str(rounds)] = "INCONCLUSIVE"
            if all(number(m["block_accuracy"]) >= 0.98 for m in models):
                usable_rounds.append(rounds)
        new = dict(
            rounds=decisions,
            usable_rounds=list(usable_rounds),
            r_usable=max(usable_rounds, default=None),
            first_near_random_round=min(near_rounds, default=None),
        )
        for historical_round, old in reference.HISTORICAL.items():
            old_keys = record(old["keys"])
            pair = [record(old_keys[s]) for s in old_keys if s.startswith(cipher + "-")]
            if pair:
                models = [record(p["model"]) for p in pair]
                near = all(
                    0.49 <= number(m["ci_lo"]) <= number(m["ci_hi"]) <= 0.51
                    and number(p["bce_gain"]) <= 0.005
                    for m, p in zip(models, pair, strict=True)
                )
                usable = all(number(m["block_accuracy"]) >= 0.98 for m in models)
                old_cells.append(f"R{historical_round}: near={near}, usable={usable}")
                if usable:
                    usable_rounds.append(int(historical_round))
                if near:
                    near_rounds.append(int(historical_round))
        lines.append(f"| {cipher} | {new} | {'; '.join(old_cells) or '无旧档'} | r+{suffix} |")
        best = max(usable_rounds, default=None)
        first = min(near_rounds, default=None)
        plan = f"{best}+{suffix}={best + suffix}" if best is not None else "阻塞：无可用 r"
        combined.append(f"| {cipher} | {best} | {first} | {plan} |")
    lines += combined
    lines += [
        "",
        "SPECK d=7 仅另列对照规划；r+d 尚未授权、未执行，不从第0轮重启 key schedule。",
        "## 原钥与全部权重可续接状态",
        f"新批已保存 {len(keys)} 份 strict-restore/TEST 证据；"
        "未完成/不可恢复槽阻塞后续，不重新造钥补救。",
        "两私档与全部 e100 weights 保留至后续区分研究显式结束；"
        "公开仅 SHA/ID，不含 raw 或私档位置。",
        "新档用 load_predictor(raw, device, slot, key_sha256, source_sha256)，"
        "先核可信 exact checkout。",
        "旧档必须 original exact source + 原 build + 原 checkpoint_identity；"
        "不能按新 METHOD 强加载或改档。",
        "旧批 source/run/checkpoint 身份：",
        "```json",
        json.dumps(reference.HISTORICAL, ensure_ascii=False, sort_keys=True),
        "```",
    ]
    markdown = "\n".join(lines) + "\n"
    html = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>五算法预测补齐</title>'
        "<style>body{max-width:1200px;margin:auto;font:16px/1.6 sans-serif}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere}"
        "svg{max-width:100%;height:auto}</style>"
        + "".join(svg)
        + "".join(curves)
        + "<pre>"
        + escape(markdown)
        + "</pre></html>"
    )
    return {
        "report.md": markdown.encode(),
        "index.html": html.encode(),
        "source.json": json.dumps(provenance, sort_keys=True).encode(),
    }


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    return _report_files(saved, _Settings(config.recipe()))
