"""ctxir-flow: Prefix-native multi-agent workflow framework built on `ctxir`."""

from ctxir_flow.flow import (
    AgentContext,
    AgentDef,
    BudgetExceededError,
    CacheGateError,
    Flow,
    FlowRunResult,
    StepRecord,
    StreamEvent,
)
from ctxir_flow.mcp import McpDriftError, McpHttpClient, McpMountResult, McpStdioClient
from ctxir_flow.models import BaseModel, HybridModel, MockModel, Model, ModelResponse, ToolCallRequest
from ctxir_flow.review import ArchitectureReport, SecurityReport, build_review_flow, review_git_diff
from ctxir_flow.schema import extract_json_object, schema_for, validate_output
from ctxir_flow.tools import ToolSpec, fingerprint_tools, tool

__version__ = "0.3.0"

__all__ = [
    "AgentContext",
    "AgentDef",
    "ArchitectureReport",
    "BaseModel",
    "BudgetExceededError",
    "CacheGateError",
    "Flow",
    "FlowRunResult",
    "HybridModel",
    "McpDriftError",
    "McpHttpClient",
    "McpMountResult",
    "McpStdioClient",
    "MockModel",
    "Model",
    "ModelResponse",
    "SecurityReport",
    "StepRecord",
    "StreamEvent",
    "ToolCallRequest",
    "ToolSpec",
    "__version__",
    "build_review_flow",
    "extract_json_object",
    "fingerprint_tools",
    "review_git_diff",
    "schema_for",
    "tool",
    "validate_output",
]
