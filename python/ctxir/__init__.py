"""ctxir: Prefix-cache-safe Context IR and AI pipeline primitives (Rust core)."""

from ctxir._core import (
    ContextFrame,
    Divergence,
    PrefixEntry,
    PrefixMatch,
    Provenance,
    ToolDef,
)

__all__ = [
    "ContextFrame",
    "Divergence",
    "PrefixEntry",
    "PrefixMatch",
    "Provenance",
    "ToolDef",
]

__version__ = "0.1.0"
