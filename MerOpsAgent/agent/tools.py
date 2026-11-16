"""Tools: schemas, registry, argument validation.

Model output is untrusted input, so every call is validated against a JSON
Schema before the function runs. The schema is also what the model sees, so
the description of each argument doubles as a prompt.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

JSONValue = str | int | float | bool | None


class ToolError(Exception):
    """Raised when a tool cannot be called (bad args, unknown tool, etc.)."""


class ValidationError(ToolError):
    """Raised when arguments do not satisfy the tool's schema."""


@dataclass
class Tool:
    """A single callable capability exposed to the model.

    Attributes:
        name: unique identifier the model calls.
        description: read by the *model*, not the IDE. Write it for a new hire.
        parameters: JSON Schema (object type) describing the arguments.
        fn: the implementation. May raise; the loop turns exceptions into
            ``{"ok": false, "error": ...}`` observations.
        dangerous: when True the call requires human approval before it runs.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]
    dangerous: bool = False
    tags: tuple[str, ...] = ()

    def schema(self) -> dict[str, Any]:
        """The OpenAI-compatible function schema for this tool."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolCall:
    """A model's request to run a tool."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""


@dataclass
class ToolEnvelope:
    """The observation handed back to the model after a tool ran."""

    ok: bool
    data: Any = None
    error: str | None = None
    tool: str = ""
    call_id: str = ""

    def to_observation(self) -> dict[str, Any]:
        """Shape the envelope for the transcript.

        Data goes back as structured JSON, never prose: every token here is
        paid for on every later turn of the conversation.
        """
        if self.ok:
            return {"ok": True, "result": self.data}
        return {"ok": False, "error": self.error or "unknown error"}


# --------------------------------------------------------------------------
# Schema validation
# --------------------------------------------------------------------------

_TYPE_MAP: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


def _type_name(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    if value is None:
        return "null"
    return type(value).__name__


def _validate_value(value: Any, schema: dict[str, Any], path: str) -> Any:
    expected = schema.get("type")
    if expected:
        types = _TYPE_MAP.get(expected, ())
        # bool is a subclass of int; "number"/"integer" must not accept bool
        if expected in {"number", "integer"} and isinstance(value, bool):
            raise ValidationError(f"{path}: expected {expected}, got boolean")
        if types and not isinstance(value, types):
            raise ValidationError(f"{path}: expected {expected}, got {_type_name(value)}")

    if "enum" in schema and value not in schema["enum"]:
        allowed = ", ".join(repr(v) for v in schema["enum"])
        raise ValidationError(f"{path}: must be one of [{allowed}]")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ValidationError(f"{path}: shorter than minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ValidationError(f"{path}: longer than maxLength {schema['maxLength']}")
        if "pattern" in schema:
            import re

            if not re.search(schema["pattern"], value):
                raise ValidationError(f"{path}: does not match pattern {schema['pattern']!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ValidationError(f"{path}: below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ValidationError(f"{path}: above maximum {schema['maximum']}")

    if isinstance(value, list):
        item_schema = schema.get("items")
        if item_schema:
            for i, item in enumerate(value):
                _validate_value(item, item_schema, f"{path}[{i}]")
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise ValidationError(f"{path}: fewer than minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ValidationError(f"{path}: more than maxItems {schema['maxItems']}")

    if isinstance(value, dict):
        props: dict[str, Any] = schema.get("properties", {})
        for key in props:
            if key in value:
                _validate_value(value[key], props[key], f"{path}.{key}")
        if schema.get("additionalProperties") is False:
            unknown = sorted(set(value) - set(props))
            if unknown:
                raise ValidationError(f"{path}: unknown argument(s) {', '.join(unknown)}")

    return value


def validate_args(schema: dict[str, Any], args: Any) -> dict[str, Any]:
    """Validate ``args`` against ``schema`` and fill in defaults.

    Raises:
        ValidationError: with a message the model can act on.
    """
    if args is None:
        args = {}
    if isinstance(args, str):
        # Some providers emit the arguments object as a JSON string.
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError as exc:
            raise ValidationError(f"arguments is not valid JSON: {exc}") from exc
    if not isinstance(args, dict):
        raise ValidationError(f"arguments must be an object, got {_type_name(args)}")

    props: dict[str, Any] = schema.get("properties", {})
    required: Iterable[str] = schema.get("required", [])

    missing = [key for key in required if key not in args]
    if missing:
        raise ValidationError(f"missing required argument(s): {', '.join(missing)}")

    unknown = sorted(set(args) - set(props))
    if unknown and schema.get("additionalProperties") is False:
        raise ValidationError(f"unknown argument(s): {', '.join(unknown)}")

    validated: dict[str, Any] = {}
    for key, value in args.items():
        if key in props:
            validated[key] = _validate_value(value, props[key], key)
        elif schema.get("additionalProperties") is not False:
            validated[key] = value

    for key, prop_schema in props.items():
        if key not in validated and "default" in prop_schema:
            validated[key] = prop_schema["default"]

    return validated


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


class ToolRegistry:
    """Holds the tools the model may call and dispatches calls safely."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def add(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        fn: Callable[..., Any],
        *,
        dangerous: bool = False,
        tags: tuple[str, ...] = (),
    ) -> Tool:
        return self.register(
            Tool(
                name=name,
                description=description,
                parameters=parameters,
                fn=fn,
                dangerous=dangerous,
                tags=tags,
            )
        )

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def dispatch(self, call: ToolCall) -> ToolEnvelope:
        """Validate, execute and package a tool call.

        Never raises: a failure becomes an error observation the model can
        repair on the next step.
        """
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolEnvelope(
                ok=False,
                error=f"unknown tool '{call.name}'. Available tools: {', '.join(self.names())}",
                tool=call.name,
                call_id=call.id,
            )

        try:
            args = validate_args(tool.parameters, call.arguments)
        except ValidationError as exc:
            return ToolEnvelope(
                ok=False,
                error=f"invalid arguments for '{call.name}': {exc}. "
                f"Expected schema: {json.dumps(tool.parameters)}",
                tool=call.name,
                call_id=call.id,
            )

        try:
            result = tool.fn(**args)
        except TypeError as exc:
            return ToolEnvelope(
                ok=False,
                error=f"could not call '{call.name}': {exc}",
                tool=call.name,
                call_id=call.id,
            )
        except Exception as exc:  # noqa: BLE001 - tool errors are data, not crashes
            return ToolEnvelope(
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                tool=call.name,
                call_id=call.id,
            )

        return ToolEnvelope(ok=True, data=result, tool=call.name, call_id=call.id)
