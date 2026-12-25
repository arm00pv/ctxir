"""ctxir-flow: Prefix-native multi-agent workflow framework built on `ctxir`."""

from ctxir_flow.flow import (
    AgentContext,
    AgentDef,
    BudgetExceededError,
    CacheGateError,
    Flow,
    FlowRunResult,
    StepRecord,
)
from ctxir_flow.models import BaseModel, HybridModel, MockModel, Model, ModelResponse, ToolCallRequest
from ctxir_flow.schema import extract_json_object, schema_for, validate_output
from ctxir_flow.tools import ToolSpec, fingerprint_tools, tool

__version__ = "0.1.0"

__all__ = [
    "AgentContext",
    "AgentDef",
    "BaseModel",
    "BudgetExceededError",
    "CacheGateError",
    "Flow",
    "FlowRunResult",
    "HybridModel",
    "MockModel",
    "Model",
    "ModelResponse",
    "StepRecord",
    "ToolCallRequest",
    "ToolSpec",
    "__version__",
    "extract_json_object",
    "fingerprint_tools",
    "schema_for",
    "tool",
    "validate_output",
]
