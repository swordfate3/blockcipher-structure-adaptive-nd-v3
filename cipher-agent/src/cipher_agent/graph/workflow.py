"""LangGraph StateGraph assembly for the cipher analysis workflow."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from cipher_agent.execution.backend import ExecutionBackend
from cipher_agent.execution.budget import BudgetMeter
from cipher_agent.graph import edges as edge_routes
from cipher_agent.graph import nodes
from cipher_agent.llm.client import GuardedLLMClient
from cipher_agent.schemas.experiment import BudgetPolicy
from cipher_agent.schemas.state import AnalysisState
from cipher_agent.storage.run_store import RunStore


def build_analysis_graph(
    *,
    llm: GuardedLLMClient,
    store: RunStore,
    backend: ExecutionBackend,
    budget: BudgetPolicy,
    checkpointer: Any = None,
    auto_approve: bool = False,
) -> Any:
    """Build and compile the LangGraph ``StateGraph(AnalysisState)`` workflow.

    When ``checkpointer`` is provided (for example the ``SqliteSaver`` returned
    by :func:`cipher_agent.storage.checkpoint.open_sqlite_checkpointer`), the
    compiled graph supports ``interrupt`` approval gates and resumption through
    ``Command(resume=...)``.
    """

    ctx = nodes.WorkflowContext(
        llm=llm,
        store=store,
        backend=backend,
        budget=budget,
        meter=BudgetMeter(budget),
        auto_approve=auto_approve,
    )

    def _ingest(state: AnalysisState) -> dict[str, Any]:
        return nodes.ingest_input(state, ctx)

    def _extract(state: AnalysisState) -> dict[str, Any]:
        return nodes.extract_and_verify(state, ctx)

    def _approval_extraction(state: AnalysisState) -> dict[str, Any]:
        return nodes.approval_extraction(state, ctx)

    def _diagnose(state: AnalysisState) -> dict[str, Any]:
        return nodes.diagnose_topology(state, ctx)

    def _approval_training(state: AnalysisState) -> dict[str, Any]:
        return nodes.approval_training(state, ctx)

    def _innovation1(state: AnalysisState) -> dict[str, Any]:
        return nodes.run_innovation1(state, ctx)

    def _innovation2(state: AnalysisState) -> dict[str, Any]:
        return nodes.run_innovation2(state, ctx)

    def _report(state: AnalysisState) -> dict[str, Any]:
        return nodes.render_charts_and_report(state, ctx)

    builder: Any = StateGraph(AnalysisState)
    builder.add_node("ingest_input", _ingest)
    builder.add_node("extract_and_verify", _extract)
    builder.add_node("approval_extraction", _approval_extraction)
    builder.add_node("diagnose_topology", _diagnose)
    builder.add_node("approval_training", _approval_training)
    builder.add_node("run_innovation1", _innovation1)
    builder.add_node("run_innovation2", _innovation2)
    builder.add_node("render_charts_and_report", _report)

    builder.add_edge(START, "ingest_input")
    builder.add_conditional_edges(
        "ingest_input", edge_routes.route_after_ingest
    )
    builder.add_conditional_edges(
        "extract_and_verify", edge_routes.route_after_extraction
    )
    builder.add_conditional_edges(
        "approval_extraction", edge_routes.route_after_extraction_approval
    )
    builder.add_edge("diagnose_topology", "approval_training")
    builder.add_conditional_edges(
        "approval_training", edge_routes.route_after_training_approval
    )
    builder.add_conditional_edges(
        "run_innovation1", edge_routes.route_after_innovation1
    )
    builder.add_conditional_edges(
        "run_innovation2", edge_routes.route_after_innovation2
    )
    builder.add_edge("render_charts_and_report", END)

    if checkpointer is None:
        return builder.compile()
    return builder.compile(checkpointer=checkpointer)
