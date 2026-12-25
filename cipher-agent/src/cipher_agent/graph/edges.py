"""Conditional routing functions for the LangGraph analysis workflow."""

from __future__ import annotations

from langgraph.graph import END

from cipher_agent.schemas.state import AnalysisState


def route_after_ingest(state: AnalysisState) -> str:
    if state.get("status") == "FAILED_EXTRACTION":
        return END
    return "extract_and_verify"


def route_after_extraction(state: AnalysisState) -> str:
    if state.get("status") == "FAILED_EXTRACTION":
        return END
    return "approval_extraction"


def route_after_extraction_approval(state: AnalysisState) -> str:
    if state.get("status") == "REJECTED_BY_USER":
        return END
    return "diagnose_topology"


def route_after_training_approval(state: AnalysisState) -> str:
    if state.get("status") == "REJECTED_BY_USER":
        return END
    return "run_innovation1"


def route_after_innovation1(state: AnalysisState) -> str:
    if state.get("status") == "STOPPED_BUDGET":
        return "render_charts_and_report"
    return "run_innovation2"


def route_after_innovation2(state: AnalysisState) -> str:
    return "render_charts_and_report"
