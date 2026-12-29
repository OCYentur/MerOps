"""Model adapters.

``ChatLLM`` speaks the OpenAI chat-completions wire format, so it works with
OpenAI, MiniMax, DeepSeek, Groq, Together, vLLM, Ollama and LM Studio by
changing ``LLM_BASE_URL`` / ``LLM_MODEL``.

``MockLLM`` is a scripted, offline stand-in used by the test-suite so the loop
can be exercised without an API key.

Only two things matter for the model to succeed: it must support tool calling,
and the system prompt must make the evidence path explicit.
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .tools import ToolCall


# Provider wording for "too many requests right now". This is not a broken
# plan - it is a busy provider, and the agent simply has to try again.
RATE_LIMIT_MARKERS = (
    "rate limit",
    "rate_limit",
    "too many requests",
    "requests per minute",
    "requests per day",
    "rpm",
    "tpm",
    "concurrency",
    "slow down",
)


class LLMError(RuntimeError):
    """Raised when the model backend fails."""


# Provider wording for "your plan is over". Every one of these means the
# same thing to the operator: no more tokens until somebody pays.
PLAN_MARKERS = (
    "insufficient balance",
    "insufficient quota",
    "insufficient funds",
    "insufficient credit",
    "quota exceeded",
    "plan has expired",
    "plan expired",
    "token plan",
    "billing",
    "arrearage",
    "credit balance",
    "payment required",
    "no credits",
    "account has been closed",
)

# Provider wording for "I could not read your prompt".
PROMPT_MARKERS = (
    "invalid prompt",
    "context length",
    "context_length",
    "too long",
    "maximum context",
    "could not process",
    "unable to process",
    "prompt is invalid",
    "invalid_request_error",
)


@dataclass
class LLMReply:
    """What the model said: either prose, or tool calls."""

    output: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str = ""

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


class ChatLLM:
    """OpenAI-compatible chat client (stdlib only)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        *,
        timeout: float = 60.0,
        temperature: float = 0.0,
        max_retries: int = 4,
        transport: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.max_retries = max_retries
        self._transport = transport or self._http_post

    # -- public API ------------------------------------------------------
    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMReply:
        if not self.api_key:
            raise LLMError("LLM_API_KEY is not set")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"

        data = self._request(payload)
        return self._parse(data)

    # -- internals -------------------------------------------------------
    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self._transport(self.base_url, payload, self.timeout)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:800]
                status = exc.code
                overloaded = status == 529 or "overloaded" in detail.lower() or "high load" in detail.lower()
                # A 429 that is really an exhausted plan is not worth
                # retrying: the money has to be topped up first.
                plan_over = status == 402 or any(
                    marker in detail.lower() for marker in PLAN_MARKERS
                )
                retryable = (status == 429 and not plan_over) or status >= 500
                last_error = self._http_error(status, detail)
                if not retryable or attempt == self.max_retries - 1:
                    raise last_error from exc
                time.sleep(self._backoff(attempt, overloaded, exc.headers))
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = LLMError(f"could not reach model API: {exc}")
                if attempt == self.max_retries - 1:
                    raise last_error from exc
                time.sleep(self._backoff(attempt, False, None))
        raise last_error or LLMError("model request failed")

    @staticmethod
    def _backoff(attempt: int, overloaded: bool, headers: Any) -> float:
        """Exponential backoff, with a longer wait when the provider is busy."""
        if headers is not None:
            retry_after = headers.get("Retry-After") if hasattr(headers, "get") else None
            if retry_after:
                try:
                    return min(float(retry_after), 60.0)
                except (TypeError, ValueError):
                    pass
        base = 6.0 if overloaded else 1.0
        return min(base * (2**attempt), 45.0) * (0.5 + random.random() / 2)

    def _http_error(self, status: int, detail: str) -> LLMError:
        """Turn an HTTP failure into a message the operator can act on."""
        lowered = detail.lower()
        if status == 400 and ("unknown model" in lowered or "model_not_found" in lowered):
            return LLMError(
                f"the model id '{self.model}' is not known to {self.base_url}. "
                f"Run 'python -m agent.main models' to list the ids this provider serves. "
                f"Provider said: {detail}"
            )
        # The plan ran out: no credits, an expired token plan, a lapsed
        # subscription. This is the failure an operator has to act on, so it
        # says so in as few words as possible. Checked first: MiniMax phrases
        # this as a rate limit ("Token Plan rate limit reached") but the fix
        # is to top up, not to wait.
        if status == 402 or any(marker in lowered for marker in PLAN_MARKERS):
            return LLMError(
                f"the model provider reports the token plan is exhausted or expired "
                f"(HTTP {status}). Top up or renew the plan, or point the agent at "
                f"another provider. Provider said: {detail}"
            )
        # The provider is busy, not broke: a plain request rate limit.
        if status == 429 or any(marker in lowered for marker in RATE_LIMIT_MARKERS):
            return LLMError(
                f"the model provider is rate limiting requests (HTTP {status}). "
                f"Try again shortly. Provider said: {detail}"
            )
        if status == 401 or status == 403:
            return LLMError(f"the model API rejected the key (HTTP {status}): {detail}")
        if status == 529 or "overloaded" in lowered or "high load" in lowered:
            return LLMError(
                f"the model provider is overloaded (HTTP {status}) and did not recover "
                f"after {self.max_retries} attempts. Try again shortly. Provider said: {detail}"
            )
        if status == 404:
            return LLMError(
                f"the endpoint {self.base_url}/chat/completions was not found (HTTP 404). "
                f"Check LLM_BASE_URL. Provider said: {detail}"
            )
        if status == 400 and any(marker in lowered for marker in PROMPT_MARKERS):
            return LLMError(
                f"the model provider could not process the prompt (HTTP 400). The prompt "
                f"may be too long or malformed. Provider said: {detail}"
            )
        return LLMError(f"HTTP {status} from model API: {detail}")

    def _http_post(
        self, base_url: str, payload: dict[str, Any], timeout: float
    ) -> dict[str, Any]:
        url = f"{base_url}/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    @staticmethod
    def _parse(data: dict[str, Any]) -> LLMReply:
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"model returned no choices: {json.dumps(data)[:400]}")
        message = choices[0].get("message") or {}
        calls: list[ToolCall] = []
        for raw_call in message.get("tool_calls") or []:
            fn = raw_call.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {}
            calls.append(
                ToolCall(
                    id=str(raw_call.get("id") or f"call_{len(calls)}"),
                    name=str(fn.get("name") or ""),
                    arguments=args if isinstance(args, dict) else {},
                    raw_arguments=raw_args if isinstance(raw_args, str) else json.dumps(raw_args),
                )
            )
        return LLMReply(
            output=message.get("content") or "",
            tool_calls=calls,
            raw=data,
            usage=data.get("usage") or {},
            finish_reason=choices[0].get("finish_reason") or "",
        )


class MockLLM:
    """Scripted model for offline tests.

    ``script`` is a list of replies consumed in order. Each reply is either a
    string (final answer) or a dict ``{"tool": name, "args": {...}}``.
    """

    def __init__(
        self,
        script: Sequence[str | dict[str, Any]] | None = None,
        *,
        handler: Callable[[Sequence[dict[str, Any]], Sequence[dict[str, Any]]], Any] | None = None,
    ) -> None:
        self.script = list(script or [])
        self.handler = handler
        self.calls: list[list[dict[str, Any]]] = []
        self.tools_offered: list[list[str]] = []

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> LLMReply:
        self.calls.append(list(messages))
        self.tools_offered.append([t["function"]["name"] for t in (tools or [])])

        if self.handler is not None:
            result = self.handler(messages, tools or [])
            if isinstance(result, LLMReply):
                return result
            if isinstance(result, str):
                return LLMReply(output=result)
            reply = LLMReply()
            for i, item in enumerate(result or []):
                if isinstance(item, str):
                    reply.output = item
                else:
                    reply.tool_calls.append(
                        ToolCall(
                            id=item.get("id", f"call_{i}"),
                            name=item["tool"],
                            arguments=item.get("args", {}),
                        )
                    )
            return reply

        if not self.script:
            return LLMReply(output="(mock) no scripted reply available")
        item = self.script.pop(0)
        if isinstance(item, str):
            return LLMReply(output=item)
        return LLMReply(
            tool_calls=[
                ToolCall(
                    id=item.get("id", "call_0"),
                    name=item["tool"],
                    arguments=item.get("args", {}),
                )
            ]
        )


def list_models(base_url: str, api_key: str, timeout: float = 30.0) -> list[str]:
    """Ask an OpenAI-compatible provider which model ids it serves."""
    if not api_key:
        raise LLMError("LLM_API_KEY is not set")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    ids = [item.get("id") for item in data.get("data", []) if item.get("id")]
    return sorted(ids)


def build_llm(settings: Any = None, *, mock: bool = False) -> ChatLLM | MockLLM:
    """Factory used by the CLI and the channels."""
    from .config import SETTINGS

    settings = settings or SETTINGS
    if mock or not settings.llm_api_key:
        return MockLLM()
    return ChatLLM(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        timeout=settings.llm_timeout,
        temperature=settings.llm_temperature,
    )
