"""ctxir: Prefix-cache-safe Context IR and AI pipeline primitives (Rust core)."""

from ctxir._core import (
    ContextFrame,
    Divergence,
    LintFinding,
    LintReport,
    PrefixCacheSimulator,
    PrefixEntry,
    PrefixMatch,
    PricingModel,
    Provenance,
    RequestSimResult,
    SequenceLintReport,
    SimulationSummary,
    ToolDef,
    WorkloadComparison,
    compare_workloads,
    lint_sequence,
)

__all__ = [
    "ContextFrame",
    "Divergence",
    "LintFinding",
    "LintReport",
    "PrefixCacheSimulator",
    "PrefixEntry",
    "PrefixMatch",
    "PricingModel",
    "Provenance",
    "RequestSimResult",
    "SequenceLintReport",
    "SimulationSummary",
    "ToolDef",
    "WorkloadComparison",
    "compare_workloads",
    "lint_sequence",
]

__version__ = "0.1.0"
