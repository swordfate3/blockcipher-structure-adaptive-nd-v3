"""Unified CLI entrypoint for the cipher analysis agent.

Subcommands:

- ``check --input <path> --budget <json>``: offline preflight that must not
  import PyTorch, perform network calls, or create/write any files. It prints a
  single strict JSON object describing input hash, budget validity, LLM
  configuration presence, execution mode and device.
- ``analyze``: claim a new run, start ``attempts/001/``, and execute the full
  LangGraph workflow (optionally pausing at human approval interrupts).
- ``resume``: open an existing run, start the next append-only attempt
  directory and resume from the persisted LangGraph checkpoint.
- ``report``: read-only re-render of charts and the evidence-bound report from
  saved run artifacts.
- ``web``: launch the local FastAPI analysis workbench (imports uvicorn lazily).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SUPPORTED_SUFFIXES = frozenset(
    {
        ".pdf",
        ".py",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".cc",
        ".cxx",
        ".hh",
        ".hxx",
        ".txt",
        ".md",
    }
)


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def _load_budget(path: Path) -> Any:
    from cipher_agent.schemas.experiment import BudgetPolicy

    raw = path.read_text(encoding="utf-8")
    return BudgetPolicy.model_validate_json(raw)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cipher-agent",
        description="Neuro-symbolic block-cipher neural differential analysis agent",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser(
        "check", help="Offline preflight check without torch import or file writes"
    )
    check_parser.add_argument("--input", required=True, help="Input paper or source file")
    check_parser.add_argument("--budget", required=True, help="BudgetPolicy JSON file")

    analyze_parser = subparsers.add_parser(
        "analyze", help="Claim a new run and execute the full analysis workflow"
    )
    analyze_parser.add_argument("--input", required=True, help="Input paper or source file")
    analyze_parser.add_argument("--budget", required=True, help="BudgetPolicy JSON file")
    analyze_parser.add_argument("--root", required=True, help="Runs root directory")
    analyze_parser.add_argument("--run-id", required=True, help="Unique run identifier")
    analyze_parser.add_argument(
        "--input-diff", default=None, help="Optional input difference override (hex)"
    )
    analyze_parser.add_argument(
        "--rounds", type=int, default=None, help="Optional reduced-round override"
    )
    analyze_parser.add_argument(
        "--kat-file", default=None, help="Optional JSON list of public KAT vectors"
    )
    analyze_parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Skip human approval interrupt gates",
    )
    analyze_parser.add_argument(
        "--model", default=None, help="Optional LLM model ID override"
    )
    analyze_parser.add_argument(
        "--api-type",
        choices=("openai-completions", "openai-responses"),
        default=None,
        help="Optional OpenAI wire protocol (completions or responses)",
    )
    analyze_parser.add_argument(
        "--scope",
        choices=("both", "innovation1", "innovation2"),
        default=None,
        help="Optional analysis scope override (both, innovation1, or innovation2)",
    )
    analyze_parser.add_argument(
        "--extractor",
        choices=("pi_sdk", "auto", "langchain"),
        default=None,
        help="Optional cipher extractor backend override (default from budget: pi_sdk)",
    )
    analyze_parser.add_argument(
        "--max-extractor-tool-calls",
        type=int,
        default=None,
        help="Optional max tool calls for Pi SDK paper extraction",
    )
    analyze_parser.add_argument(
        "--thinking-level",
        choices=("off", "minimal", "low", "medium", "high", "xhigh", "max"),
        default=None,
        help="Optional LLM thinking/reasoning level",
    )
    analyze_parser.add_argument(
        "--context-window",
        type=int,
        default=None,
        help="Optional LLM context window in tokens (adapts source extraction limit)",
    )
    analyze_parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional LLM max output tokens",
    )
    analyze_parser.add_argument(
        "--max-source-chars",
        type=int,
        default=None,
        help="Optional extraction document character limit override",
    )
    analyze_parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional LLM sampling temperature",
    )
    analyze_parser.add_argument(
        "--timeout-sec",
        type=float,
        default=None,
        help="Optional LLM request timeout in seconds",
    )
    analyze_parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help="Optional transient 5xx retry count",
    )

    resume_parser = subparsers.add_parser(
        "resume", help="Resume an interrupted run in a new append-only attempt"
    )
    resume_parser.add_argument("--root", required=True, help="Runs root directory")
    resume_parser.add_argument("--run-id", required=True, help="Existing run identifier")
    resume_parser.add_argument(
        "--approve",
        action="store_true",
        help="Approve the pending human approval gate and continue",
    )
    resume_parser.add_argument(
        "--approve-all",
        action="store_true",
        help="Approve the pending gate and auto-approve all remaining gates",
    )

    report_parser = subparsers.add_parser(
        "report", help="Read-only re-render of charts and report from saved artifacts"
    )
    report_parser.add_argument("--root", required=True, help="Runs root directory")
    report_parser.add_argument("--run-id", required=True, help="Existing run identifier")
    report_parser.add_argument(
        "--out-dir", default=None, help="Optional output directory for report artifacts"
    )

    web_parser = subparsers.add_parser(
        "web", help="Launch the local interactive FastAPI analysis workbench"
    )
    web_parser.add_argument("--root", required=True, help="Runs root directory")
    web_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default 127.0.0.1; non-loopback requires --allow-non-local)",
    )
    web_parser.add_argument(
        "--port", type=int, default=8765, help="Bind port (default 8765)"
    )
    web_parser.add_argument(
        "--allow-non-local",
        action="store_true",
        help="Explicitly allow binding to a non-loopback host (not recommended)",
    )
    return parser


def _cmd_check(args: argparse.Namespace) -> int:
    from cipher_agent.schemas.experiment import BudgetPolicy

    input_path = Path(str(args.input))
    budget_path = Path(str(args.budget))
    payload: dict[str, Any] = {
        "ok": False,
        "input_path": str(input_path),
        "input_sha256": None,
        "budget_valid": False,
        "llm_configured": bool(os.environ.get("CIPHER_AGENT_API_KEY")),
        "execution_mode": None,
        "device": None,
    }
    errors: list[str] = []

    input_ok = False
    try:
        if not input_path.is_file():
            errors.append(f"input file not found: {input_path}")
        elif input_path.suffix.lower() not in _SUPPORTED_SUFFIXES:
            errors.append(f"unsupported input suffix: {input_path.suffix or '<none>'}")
        else:
            data = input_path.read_bytes()
            payload["input_sha256"] = hashlib.sha256(data).hexdigest()
            input_ok = True
    except OSError as exc:
        errors.append(f"failed to read input: {exc}")

    budget_ok = False
    try:
        raw_budget = budget_path.read_text(encoding="utf-8")
        budget = BudgetPolicy.model_validate_json(raw_budget)
        payload["budget_valid"] = True
        payload["execution_mode"] = budget.execution_mode
        payload["device"] = budget.device
        budget_ok = True
    except (OSError, ValueError) as exc:
        errors.append(f"invalid budget: {exc}")

    payload["ok"] = input_ok and budget_ok
    if errors:
        payload["error"] = "; ".join(errors)
    _print_json(payload)
    return 0 if bool(payload["ok"]) else 1


def _build_summary(
    result: dict[str, Any],
    *,
    run_id: str,
    run_dir: str,
    interrupted: bool,
    llm_call_count: int,
) -> dict[str, Any]:
    status = str(result.get("status", "UNKNOWN"))
    ok = interrupted or status in {"SUCCEEDED", "STOPPED_BUDGET"}
    return {
        "ok": ok,
        "run_id": run_id,
        "run_dir": run_dir,
        "status": status,
        "interrupted": interrupted,
        "llm_call_count": llm_call_count,
        "error": result.get("error"),
        "report_artifacts": result.get("report_artifacts"),
    }


def _cmd_analyze(args: argparse.Namespace) -> int:
    from cipher_agent.execution.backend import LocalExecutionBackend
    from cipher_agent.graph.workflow import build_analysis_graph
    from cipher_agent.llm.client import GuardedLLMClient, LLMConfig
    from cipher_agent.schemas.cipher_spec import KatVector
    from cipher_agent.storage.checkpoint import open_sqlite_checkpointer
    from cipher_agent.storage.run_store import RunStore

    budget = _load_budget(Path(str(args.budget)))
    budget_overrides: dict[str, Any] = {}
    if args.scope is not None:
        budget_overrides["analysis_scope"] = str(args.scope)
    if args.extractor is not None:
        budget_overrides["extractor_backend"] = str(args.extractor)
    if args.max_extractor_tool_calls is not None:
        budget_overrides["max_extractor_tool_calls"] = int(
            args.max_extractor_tool_calls
        )
    if budget_overrides:
        from cipher_agent.schemas.experiment import BudgetPolicy

        budget = BudgetPolicy.model_validate(
            {**budget.model_dump(), **budget_overrides}
        )
    input_path = Path(str(args.input))
    if not input_path.is_file():
        raise FileNotFoundError(f"input file not found: {input_path}")

    llm_config = LLMConfig.from_env()
    llm_overrides: dict[str, Any] = {}
    if args.model is not None:
        llm_overrides["model"] = str(args.model)
    if args.api_type is not None:
        llm_overrides["api_type"] = str(args.api_type)
    if args.thinking_level is not None:
        llm_overrides["thinking_level"] = str(args.thinking_level)
        llm_overrides["reasoning_effort"] = None
    if args.context_window is not None:
        llm_overrides["context_window"] = int(args.context_window)
    if args.max_tokens is not None:
        llm_overrides["max_tokens"] = int(args.max_tokens)
    if args.max_source_chars is not None:
        llm_overrides["max_source_chars"] = int(args.max_source_chars)
    if args.temperature is not None:
        llm_overrides["temperature"] = float(args.temperature)
    if args.timeout_sec is not None:
        llm_overrides["timeout_sec"] = float(args.timeout_sec)
    if args.max_retries is not None:
        llm_overrides["max_retries"] = int(args.max_retries)
    if llm_overrides:
        llm_config = LLMConfig.model_validate(
            {**llm_config.model_dump(), **llm_overrides}
        )

    kat_vectors: list[dict[str, Any]] = []
    if args.kat_file:
        raw_kats: object = json.loads(
            Path(str(args.kat_file)).read_text(encoding="utf-8")
        )
        if not isinstance(raw_kats, list):
            raise ValueError("--kat-file must contain a JSON list of KAT objects")
        for item in raw_kats:
            if not isinstance(item, dict):
                raise ValueError("each KAT entry must be a JSON object")
            kat = KatVector.model_validate(item)
            kat_vectors.append(kat.model_dump(mode="json"))

    run_id = str(args.run_id)
    store = RunStore.claim(Path(str(args.root)), run_id)
    store.start_attempt()
    store.write_json_atomic("budget.json", budget.model_dump(mode="json"))

    llm = GuardedLLMClient(max_calls=budget.max_llm_calls, config=llm_config)
    checkpointer_path = store.run_dir / "checkpoints.sqlite"
    initial: dict[str, Any] = {
        "run_id": run_id,
        "input_path": str(input_path),
        "input_diff_hex": args.input_diff,
        "rounds_override": args.rounds,
        "kat_vectors": kat_vectors,
        "auto_approve": bool(args.auto_approve),
        "budget": budget.model_dump(mode="json"),
        "status": "RUNNING",
        "approved": False,
        "llm_call_count": 0,
        "events": [],
    }
    config = {"configurable": {"thread_id": run_id}}
    with open_sqlite_checkpointer(checkpointer_path) as saver:
        graph = build_analysis_graph(
            llm=llm,
            store=store,
            backend=LocalExecutionBackend(),
            budget=budget,
            checkpointer=saver,
            auto_approve=bool(args.auto_approve),
        )
        raw_result: object = graph.invoke(initial, config)
        result: dict[str, Any] = (
            dict(raw_result) if isinstance(raw_result, dict) else {}
        )
        interrupted = bool(result.get("__interrupt__"))
        summary = _build_summary(
            result,
            run_id=run_id,
            run_dir=str(store.run_dir),
            interrupted=interrupted,
            llm_call_count=llm.call_count,
        )
        _print_json(summary)
        return 0 if bool(summary["ok"]) else 1


def _load_resume_budget(
    store: Any, checkpointer_path: Path, run_id: str
) -> Any:
    from cipher_agent.execution.backend import LocalExecutionBackend
    from cipher_agent.graph.workflow import build_analysis_graph
    from cipher_agent.llm.client import GuardedLLMClient
    from cipher_agent.schemas.experiment import BudgetPolicy
    from cipher_agent.storage.checkpoint import open_sqlite_checkpointer

    saved = store.load_step_json("budget.json")
    if saved is not None:
        return BudgetPolicy.model_validate(saved)
    placeholder = BudgetPolicy()
    with open_sqlite_checkpointer(checkpointer_path) as saver:
        probe = build_analysis_graph(
            llm=GuardedLLMClient(max_calls=0),
            store=store,
            backend=LocalExecutionBackend(),
            budget=placeholder,
            checkpointer=saver,
        )
        snapshot: Any = probe.get_state({"configurable": {"thread_id": run_id}})
        values: Any = getattr(snapshot, "values", None)
        if isinstance(values, dict):
            raw_budget = values.get("budget")
            if isinstance(raw_budget, dict):
                return BudgetPolicy.model_validate(raw_budget)
    raise RuntimeError(f"unable to load budget for run {run_id}")


def _cmd_resume(args: argparse.Namespace) -> int:
    from langgraph.types import Command

    from cipher_agent.execution.backend import LocalExecutionBackend
    from cipher_agent.graph.workflow import build_analysis_graph
    from cipher_agent.llm.client import GuardedLLMClient
    from cipher_agent.storage.checkpoint import open_sqlite_checkpointer
    from cipher_agent.storage.run_store import RunStore

    root = Path(str(args.root))
    run_id = str(args.run_id)
    store = RunStore.open_existing(root, run_id)
    checkpointer_path = store.run_dir / "checkpoints.sqlite"
    if not checkpointer_path.is_file():
        raise FileNotFoundError(f"checkpoint database not found for run {run_id}")

    budget = _load_resume_budget(store, checkpointer_path, run_id)
    llm = GuardedLLMClient(max_calls=budget.max_llm_calls)
    config = {"configurable": {"thread_id": run_id}}
    with open_sqlite_checkpointer(checkpointer_path) as saver:
        graph = build_analysis_graph(
            llm=llm,
            store=store,
            backend=LocalExecutionBackend(),
            budget=budget,
            checkpointer=saver,
            auto_approve=False,
        )
        snapshot: Any = graph.get_state(config)
        interrupts = getattr(snapshot, "interrupts", ()) if snapshot is not None else ()
        if not interrupts:
            values_raw: Any = getattr(snapshot, "values", None)
            values: dict[str, Any] = (
                dict(values_raw) if isinstance(values_raw, dict) else {}
            )
            summary = _build_summary(
                values,
                run_id=run_id,
                run_dir=str(store.run_dir),
                interrupted=False,
                llm_call_count=int(values.get("llm_call_count", 0) or 0),
            )
            _print_json(summary)
            return 0 if bool(summary["ok"]) else 1

        store.start_attempt()
        approved = bool(args.approve or args.approve_all)
        approve_all = bool(args.approve_all)
        raw_result: object = graph.invoke(
            Command(
                resume={"approved": approved, "approve_all": approve_all}
            ),
            config,
        )
        result: dict[str, Any] = (
            dict(raw_result) if isinstance(raw_result, dict) else {}
        )
        interrupted = bool(result.get("__interrupt__"))
        summary = _build_summary(
            result,
            run_id=run_id,
            run_dir=str(store.run_dir),
            interrupted=interrupted,
            llm_call_count=int(result.get("llm_call_count", llm.call_count) or 0),
        )
        _print_json(summary)
        return 0 if bool(summary["ok"]) else 1


def _cmd_report(args: argparse.Namespace) -> int:
    from cipher_agent.reporting.report import render_report
    from cipher_agent.storage.run_store import RunStore

    store = RunStore.open_existing(Path(str(args.root)), str(args.run_id))
    out_dir = (
        Path(str(args.out_dir)) if args.out_dir else (store.run_dir / "report")
    )
    artifacts = render_report(store.run_dir, out_dir)
    payload = {
        "ok": True,
        "run_id": store.run_id,
        "run_dir": str(store.run_dir),
        "report": artifacts.model_dump(mode="json"),
    }
    _print_json(payload)
    return 0


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _cmd_web(args: argparse.Namespace) -> int:
    host = str(args.host)
    allow_non_local = bool(args.allow_non_local)
    if host.lower() not in _LOOPBACK_HOSTS and not allow_non_local:
        _print_json(
            {
                "ok": False,
                "command": "web",
                "error": (
                    f"refusing to bind non-loopback host {host!r}; "
                    "pass --allow-non-local to override"
                ),
            }
        )
        return 1
    port = int(args.port)
    if port < 1 or port > 65535:
        _print_json(
            {
                "ok": False,
                "command": "web",
                "error": f"invalid port: {port}",
            }
        )
        return 1
    import uvicorn

    from cipher_agent.web.app import create_app

    app = create_app(Path(str(args.root)))
    uvicorn.run(app, host=host, port=port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    command = str(args.command)
    if command == "check":
        return _cmd_check(args)
    try:
        if command == "analyze":
            return _cmd_analyze(args)
        if command == "resume":
            return _cmd_resume(args)
        if command == "report":
            return _cmd_report(args)
        if command == "web":
            return _cmd_web(args)
    except Exception as exc:  # noqa: BLE001 - CLI top-level error boundary
        _print_json({"ok": False, "command": command, "error": str(exc)})
        return 1
    parser.error(f"unknown command: {command}")
    return 2
