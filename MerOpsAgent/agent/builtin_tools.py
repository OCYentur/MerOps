"""Built-in tools: the agent's hands for reading local knowledge.

Rules that keep tools reliable:
- one action per tool
- narrow, typed parameters
- the description is a prompt
- never let the model build a path blindly (see ``_safe_path``)
- return data, not prose
"""

from __future__ import annotations

import ast
import operator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import SETTINGS
from .corpus import Corpus
from .timeutil import zone_for
from .tools import ToolRegistry


class SandboxError(Exception):
    """Raised when a path escapes the allowed roots."""


def _safe_path(roots: list[Path], candidate: str, *, default: str = "") -> Path:
    """Resolve ``candidate`` inside one of ``roots`` or raise.

    The model must never be able to build a path blindly: everything is
    resolved and then checked against the sandbox roots.
    """
    raw = (candidate or default).strip()
    if not raw:
        raise SandboxError("path is empty")
    if "\x00" in raw:
        raise SandboxError("path contains a null byte")

    path = Path(raw)
    if path.is_absolute():
        resolved = path.resolve()
    else:
        resolved = None
        for root in roots:
            candidate_path = (root / path).resolve()
            if candidate_path.exists() or resolved is None:
                resolved = candidate_path
            if candidate_path.exists():
                break
        if resolved is None:
            raise SandboxError(f"could not resolve path: {raw}")

    for root in roots:
        root_resolved = root.resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError:
            continue
        return resolved

    raise SandboxError(
        f"path '{raw}' is outside the allowed roots: {', '.join(str(r) for r in roots)}"
    )


# --------------------------------------------------------------------------
# calculator
# --------------------------------------------------------------------------

_OPERATORS: dict[type[ast.AST], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_ALLOWED_NAMES: dict[str, Any] = {"pi": 3.141592653589793, "e": 2.718281828459045, "tau": 6.283185307179586}


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("only numeric constants are allowed")
    if isinstance(node, ast.BinOp):
        op = _OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"unsupported operator: {type(node.op).__name__}")
        return op(_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"unsupported unary operator: {type(node.op).__name__}")
        return op(_eval_node(node.operand))
    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_NAMES:
            return _ALLOWED_NAMES[node.id]
        raise ValueError(f"unknown name: {node.id}")
    if isinstance(node, ast.Call):
        raise ValueError("function calls are not allowed")
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def safe_calculate(expression: str) -> dict[str, Any]:
    """Evaluate an arithmetic expression without ``eval`` on raw text."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"could not parse expression: {exc.msg}") from exc

    value = _eval_node(tree)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return {"expression": expression, "result": value}


# --------------------------------------------------------------------------
# registration
# --------------------------------------------------------------------------


def register_builtin_tools(registry: ToolRegistry, settings: Any = None) -> ToolRegistry:
    settings = settings or SETTINGS
    roots = [
        Path(r) if Path(r).is_absolute() else settings.project_root / r
        for r in settings.sandbox_roots
    ]
    roots = [r for r in roots if r.exists()] or [Path.cwd()]

    corpus = Corpus(roots) if roots else None

    def search_docs(query: str, k: int = 3) -> dict[str, Any]:
        """Search the internal knowledge base for documents matching a query.

        Use this for policies, product documentation, setup guides and any
        other internal text. Returns ranked file paths with a short snippet;
        it does not return the full document.
        """
        if corpus is None:
            return {"results": [], "note": "knowledge base is empty"}
        results = corpus.search(query, k=k)
        return {"query": query, "count": len(results), "results": results}

    def read_text_file(path: str, max_chars: int = 8000) -> dict[str, Any]:
        """Read one UTF-8 text file from the knowledge base.

        The path is resolved inside the knowledge base; paths outside it are
        rejected. Use `search_docs` first to find the right file.
        """
        safe = _safe_path(roots, path)
        if not safe.exists():
            raise FileNotFoundError(f"file not found: {path}")
        if not safe.is_file():
            raise IsADirectoryError(f"not a file: {path}")
        text = safe.read_text(encoding="utf-8", errors="replace")
        truncated = len(text) > max_chars
        return {
            "path": str(safe),
            "chars": len(text),
            "truncated": truncated,
            "content": text[:max_chars],
        }

    def list_dir(path: str = "") -> dict[str, Any]:
        """List the entries of a directory inside the knowledge base.

        Use `path` relative to the knowledge base root, e.g. "products".
        Returns entry names, types and sizes.
        """
        safe = _safe_path(roots, path, default=".")
        if not safe.exists():
            raise FileNotFoundError(f"directory not found: {path or '.'}")
        if not safe.is_dir():
            raise NotADirectoryError(f"not a directory: {path}")
        entries = []
        for entry in sorted(safe.iterdir()):
            entries.append(
                {
                    "name": entry.name,
                    "type": "dir" if entry.is_dir() else "file",
                    "size": entry.stat().st_size if entry.is_file() else None,
                }
            )
        return {"path": str(safe), "count": len(entries), "entries": entries}

    def calculator(expression: str) -> dict[str, Any]:
        """Evaluate an arithmetic expression and return the result.

        Supports + - * / // % ** and parentheses, plus the constants pi, e
        and tau. Use it for any arithmetic instead of computing in your head.
        """
        return safe_calculate(expression)

    def now(timezone_name: str = "") -> dict[str, Any]:
        """Return the current date and time in ISO-8601.

        Use it whenever the current time matters (today, tomorrow, next
        week). `timezone_name` is optional and defaults to the configured
        timezone; give an IANA name such as 'Europe/Amsterdam'. The result
        carries the offset, so two zones can be compared directly.
        """
        tz, resolved = zone_for(timezone_name, settings.timezone)
        current = datetime.now(tz)
        return {
            "iso": current.isoformat(),
            "date": current.date().isoformat(),
            "time": current.strftime("%H:%M:%S"),
            "timezone": resolved,
            "timezone_abbreviation": current.strftime("%Z"),
            "utc_offset": current.strftime("%z"),
            "epoch": int(current.timestamp()),
        }

    registry.add(
        "search_docs",
        "Search the internal knowledge base for documents matching a query. "
        "Use it for policies, setup guides and internal documentation. "
        "Returns ranked file paths with a short snippet.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords describing what to look for.", "minLength": 1},
                "k": {"type": "integer", "description": "How many results to return.", "minimum": 1, "maximum": 10, "default": 3},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        search_docs,
        tags=("knowledge",),
    )
    registry.add(
        "read_text_file",
        "Read one UTF-8 text file from the knowledge base. The path must resolve "
        "inside the knowledge base. Use search_docs to find the right file first.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the knowledge base root.", "minLength": 1},
                "max_chars": {"type": "integer", "description": "Maximum number of characters to return.", "minimum": 100, "maximum": 100000, "default": 8000},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        read_text_file,
        tags=("knowledge",),
    )
    registry.add(
        "list_dir",
        "List the entries of a directory inside the knowledge base.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path relative to the knowledge base root. Empty means the root.", "default": ""},
            },
            "required": [],
            "additionalProperties": False,
        },
        list_dir,
        tags=("knowledge",),
    )
    registry.add(
        "calculator",
        "Evaluate an arithmetic expression and return the result. Supports + - * / // % ** and parentheses.",
        {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "The arithmetic expression, e.g. '19 * 23 + 4'.", "minLength": 1},
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        calculator,
        tags=("utility",),
    )
    registry.add(
        "now",
        "Return the current date and time in ISO-8601.",
        {
            "type": "object",
            "properties": {
                "timezone_name": {"type": "string", "description": "IANA timezone name, e.g. 'Europe/Amsterdam'. Defaults to the configured timezone.", "default": ""},
            },
            "required": [],
            "additionalProperties": False,
        },
        now,
        tags=("utility",),
    )
    return registry
