"""Validation: did the model actually answer?

A model can fail in ways that still look like an answer. It can hit the
step budget, the backend can be down, or the model can return nothing at
all. Sending any of those to an end user as if they were a reply is worse
than sending nothing - so every reply passes through here first.

The rule: a reply is only valid when the model finished its turn *and*
produced something to say.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Reasons a turn did not produce a usable answer.
STEP_BUDGET = "step_budget_exhausted"
MODEL_BACKEND = "model_backend_error"
EMPTY_RESPONSE = "empty_response"
NOT_AN_ANSWER = "not_an_answer"
INTERNAL_ERROR = "internal_error"

FAILURE_REASONS = {
    STEP_BUDGET: "the assistant used its whole step budget without finishing",
    MODEL_BACKEND: "the assistant could not reach its model backend",
    EMPTY_RESPONSE: "the model returned an empty answer",
    NOT_AN_ANSWER: "the model did not produce an answer to the request",
    INTERNAL_ERROR: "the agent hit an unexpected error while answering",
}

# What the user is told when a turn fails. Never sent by email - the email
# channel drops the reply and logs it instead.
USER_FACING = {
    STEP_BUDGET: (
        "I was not able to finish that request - I ran out of steps before I "
        "had an answer. Could you ask me something narrower, or ask a colleague to take a look?"
    ),
    MODEL_BACKEND: (
        "I could not reach my model just now, so I could not answer. "
        "Please try again in a moment."
    ),
    EMPTY_RESPONSE: (
        "I did not get a usable answer back just now. Please try again."
    ),
    NOT_AN_ANSWER: (
        "I could not put together an answer to that. Please try again, or ask a colleague to take a look."
    ),
    INTERNAL_ERROR: (
        "Something went wrong on my side while I was working on that. "
        "The problem has been reported - please try again in a moment."
    ),
}

DEFAULT_USER_FACING = USER_FACING[NOT_AN_ANSWER]

# Text the loop uses internally to say "this failed". If it ever leaks into a
# reply it must not be sent to a user.
INTERNAL_MARKERS = (
    "i reached my step budget",
    "the assistant could not reach its model backend",
)


@dataclass
class ValidationResult:
    """The verdict on one agent turn."""

    ok: bool
    reason: str = ""
    error: str = ""

    @property
    def user_message(self) -> str:
        return USER_FACING.get(self.reason, DEFAULT_USER_FACING)


def validate_reply(result: Any) -> ValidationResult:
    """Decide whether ``result`` is a real answer worth sending.

    Args:
        result: an ``AgentResult`` (anything with ``output`` and
            ``stopped_reason`` works).

    Returns:
        A ``ValidationResult``. ``ok`` is True only when the model finished
        the turn and produced a non-empty reply.
    """
    stopped_reason = getattr(result, "stopped_reason", "completed")
    output = (getattr(result, "output", "") or "").strip()
    error = (getattr(result, "error", "") or "").strip()

    if stopped_reason == "max_steps":
        return ValidationResult(
            ok=False,
            reason=STEP_BUDGET,
            error=error or FAILURE_REASONS[STEP_BUDGET],
        )
    if stopped_reason == "llm_error":
        return ValidationResult(
            ok=False,
            reason=MODEL_BACKEND,
            error=error or FAILURE_REASONS[MODEL_BACKEND],
        )
    if stopped_reason == "agent_error":
        return ValidationResult(
            ok=False,
            reason=INTERNAL_ERROR,
            error=error or FAILURE_REASONS[INTERNAL_ERROR],
        )
    if not output:
        return ValidationResult(
            ok=False,
            reason=EMPTY_RESPONSE,
            error=error or FAILURE_REASONS[EMPTY_RESPONSE],
        )
    lowered = output.lower()
    if any(marker in lowered for marker in INTERNAL_MARKERS):
        return ValidationResult(
            ok=False,
            reason=NOT_AN_ANSWER,
            error=error or FAILURE_REASONS[NOT_AN_ANSWER],
        )

    return ValidationResult(ok=True)
