"""Zero-dependency typed output schema compiler and validator for `ctxir-flow`.

Supports standard Python `@dataclass` types (and optional Pydantic v2 `BaseModel` if
installed, without requiring Pydantic as a dependency) to produce canonical sorted
JSON Schemas and validate/coerce LLM responses into typed objects with structured
error messages for automatic retry self-healing.
"""

from __future__ import annotations

import dataclasses
import json
import re
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

T = TypeVar("T")

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL | re.IGNORECASE)


def _python_type_to_schema(tp: Any) -> dict[str, Any]:
    if tp is Any or tp is None:
        return {}
    if tp is str:
        return {"type": "string"}
    if tp is bool:
        return {"type": "boolean"}
    if tp is int:
        return {"type": "integer"}
    if tp is float:
        return {"type": "number"}

    origin = get_origin(tp)
    args = get_args(tp)

    if origin in (list, tuple, set):
        item_schema = _python_type_to_schema(args[0]) if args else {}
        return {"type": "array", "items": item_schema}

    if origin is dict:
        val_schema = _python_type_to_schema(args[1]) if len(args) >= 2 else {}
        return {"type": "object", "additionalProperties": val_schema}

    if origin is Union:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _python_type_to_schema(non_none[0])
        return {"anyOf": [_python_type_to_schema(a) for a in non_none]}

    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        return schema_for(tp)

    if hasattr(tp, "model_json_schema") and callable(tp.model_json_schema):
        return _sort_keys(tp.model_json_schema())

    return {"type": "string"}


def _sort_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sort_keys(obj[k]) for k in sorted(obj.keys())}
    if isinstance(obj, list):
        return [_sort_keys(v) for v in obj]
    return obj


def schema_for(output_type: type[Any]) -> dict[str, Any]:
    """Generate a deterministic, key-sorted JSON Schema for a dataclass or Pydantic model."""
    if hasattr(output_type, "model_json_schema") and callable(output_type.model_json_schema):
        return _sort_keys(output_type.model_json_schema())

    if not dataclasses.is_dataclass(output_type):
        raise TypeError(
            f"output_type must be a @dataclass or Pydantic BaseModel, got {output_type!r}"
        )

    hints = get_type_hints(output_type)
    props: dict[str, Any] = {}
    required: list[str] = []
    for f in dataclasses.fields(output_type):
        f_type = hints.get(f.name, str)
        props[f.name] = _python_type_to_schema(f_type)
        has_default = (
            f.default is not dataclasses.MISSING
            or f.default_factory is not dataclasses.MISSING
        )
        if not has_default:
            required.append(f.name)

    return _sort_keys(
        {
            "type": "object",
            "title": output_type.__name__,
            "properties": props,
            "required": sorted(required),
            "additionalProperties": False,
        }
    )


def extract_json_object(text: str) -> Any:
    """Extract a JSON object/array from raw LLM text (supporting fenced ```json blocks)."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("empty response; expected JSON object")
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    m = _FENCED_JSON_RE.search(stripped)
    if m:
        return json.loads(m.group(1))

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return json.loads(stripped[start : end + 1])

    raise ValueError(f"no valid JSON object found in model output: {stripped[:160]!r}")


def _coerce_value(val: Any, tp: Any, field_name: str) -> Any:
    if tp is Any or tp is None:
        return val
    origin = get_origin(tp)
    args = get_args(tp)
    if origin is Union:
        if val is None and type(None) in args:
            return None
        for candidate in args:
            if candidate is type(None):
                continue
            try:
                return _coerce_value(val, candidate, field_name)
            except (TypeError, ValueError):
                continue
        raise ValueError(f"field `{field_name}` failed union validation for {val!r}")

    if tp is bool:
        if isinstance(val, bool):
            return val
        if isinstance(val, str) and val.lower() in ("true", "false"):
            return val.lower() == "true"
        raise ValueError(f"field `{field_name}` expected bool, got {type(val).__name__}")
    if tp is int:
        if isinstance(val, bool):
            raise ValueError(f"field `{field_name}` expected int, got bool")
        if isinstance(val, int):
            return val
        if isinstance(val, (float, str)) and str(val).strip().lstrip("-").isdigit():
            return int(val)
        raise ValueError(f"field `{field_name}` expected int, got {val!r}")
    if tp is float:
        if isinstance(val, bool):
            raise ValueError(f"field `{field_name}` expected float, got bool")
        return float(val)
    if tp is str:
        return val if isinstance(val, str) else str(val)
    if origin is list:
        if not isinstance(val, list):
            raise ValueError(f"field `{field_name}` expected list, got {type(val).__name__}")
        item_t = args[0] if args else Any
        return [_coerce_value(x, item_t, f"{field_name}[]") for x in val]
    if dataclasses.is_dataclass(tp) and isinstance(tp, type):
        if not isinstance(val, dict):
            raise ValueError(f"field `{field_name}` expected object for {tp.__name__}")
        return _validate_dataclass(tp, val)
    return val


def _validate_dataclass(cls: type[T], data: dict[str, Any]) -> T:
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    missing: list[str] = []
    for f in dataclasses.fields(cls):  # type: ignore[arg-type]
        if f.name in data:
            kwargs[f.name] = _coerce_value(data[f.name], hints.get(f.name, Any), f.name)
        else:
            has_default = (
                f.default is not dataclasses.MISSING
                or f.default_factory is not dataclasses.MISSING
            )
            if not has_default:
                missing.append(f.name)
    if missing:
        raise ValueError(f"missing required fields for {cls.__name__}: {', '.join(missing)}")
    return cls(**kwargs)


def validate_output(output_type: type[T], raw_text: str) -> T:
    """Parse and validate raw LLM text into a typed `@dataclass` or Pydantic `BaseModel`."""
    parsed = extract_json_object(raw_text)
    if hasattr(output_type, "model_validate") and callable(output_type.model_validate):
        return output_type.model_validate(parsed)  # type: ignore[no-any-return]
    if dataclasses.is_dataclass(output_type):
        if not isinstance(parsed, dict):
            raise ValueError(f"expected JSON object for {output_type.__name__}, got {type(parsed).__name__}")
        return _validate_dataclass(output_type, parsed)
    raise TypeError(f"unsupported output_type: {output_type!r}")
