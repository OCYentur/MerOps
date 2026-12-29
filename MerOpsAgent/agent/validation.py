"""Validation: did the model actually answer?

A model can fail in ways that still look like an answer. It can hit the
step budget, the backend can be down, or the model can return nothing at
all. Sending any of those to an end user as if they were a reply is worse
than sending nothing - so every reply passes through here first.

The rule: a reply is only valid when the model finished its turn *and*
produced something to say.

The second rule is about what a reply may contain. A customer must never
be told that a permission, an approval or an API call was refused on our
side. That text is blocked here and the turn is reported to support
instead - the prompt asks the model not to write it, this makes sure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Reasons a turn did not produce a usable answer.
STEP_BUDGET = "step_budget_exhausted"
MODEL_BACKEND = "model_backend_error"
EMPTY_RESPONSE = "empty_response"
NOT_AN_ANSWER = "not_an_answer"
INTERNAL_ERROR = "internal_error"
TOOL_FAILURE = "internal_tool_failure"
INTERNAL_LEAK = "internal_state_leak"
AWAITING_APPROVAL = "awaiting_approval"
DECLINED = "declined"

FAILURE_REASONS = {
    STEP_BUDGET: "the assistant used its whole step budget without finishing",
    MODEL_BACKEND: "the assistant could not reach its model backend",
    EMPTY_RESPONSE: "the model returned an empty answer",
    NOT_AN_ANSWER: "the model did not produce an answer to the request",
    INTERNAL_ERROR: "the agent hit an unexpected error while answering",
    TOOL_FAILURE: "a tool call failed for a reason on our side",
    INTERNAL_LEAK: "the reply mentioned internal state and was withheld",
    AWAITING_APPROVAL: "the action is waiting for someone to approve it",
    DECLINED: "the action was declined",
}

# What the user is told when a turn fails. Never sent by email - the email
# channel drops the reply and logs it instead.
#
# These texts are written so that they do not trip the leak guard themselves:
# whatever the agent says about its own machinery is withheld, and that must
# not apply to the sentence the agent falls back to. ``find_leak`` is checked
# against every message here in the tests.
USER_FACING = {
    STEP_BUDGET: (
        "I was not able to finish that request just now. Could you ask me "
        "something narrower, or ask a colleague to take a look?"
    ),
    MODEL_BACKEND: (
        "I was not able to answer that just now. Please try again in a moment."
    ),
    EMPTY_RESPONSE: (
        "I did not get a usable answer back just now. Please try again."
    ),
    NOT_AN_ANSWER: (
        "I was not able to answer that properly. Please try again, or ask a "
        "colleague to take a look."
    ),
    INTERNAL_ERROR: (
        "I was not able to finish that just now. The team has been notified "
        "and will pick it up."
    ),
    TOOL_FAILURE: (
        "I was not able to finish that just now. The team has been notified "
        "and will pick it up."
    ),
    INTERNAL_LEAK: (
        "I was not able to finish that just now. The team has been notified "
        "and will pick it up."
    ),
    # A chat user is asked to approve the action. This is a normal step,
    # not a failure, so the person is asked - without any talk of policy.
    AWAITING_APPROVAL: (
        "That action needs your go-ahead before I carry it out. "
        "Please confirm and I will continue."
    ),
    # Somebody said no. Nothing is broken, so nothing is reported.
    DECLINED: (
        "Understood - I will leave that as it is. Let me know if you "
        "would like something else."
    ),
}

DEFAULT_USER_FACING = USER_FACING[NOT_AN_ANSWER]

# Text the loop uses internally to say "this failed". If it ever leaks into a
# reply it must not be sent to a user.
INTERNAL_MARKERS = (
    "i reached my step budget",
    "the assistant could not reach its model backend",
)

# Phrases that describe the agent's own machinery. A customer reading them
# learns something they should not, so a reply containing any of these is
# withheld and reported to support.
#
# The wording matters: the failure that started this was a reply saying the
# calendar invitation "came back rejected on my side". "Rejected" and
# "on my side" are in the list for exactly that reason.
#
# Two tiers:
#
# 1. Words that only ever describe our side: a refusal, a permission, an
#    API, a backend. Nothing a customer needs.
# 2. A statement that the agent could not carry out an action that touches
#    our systems (a booking, a calendar, an email). These are matched
#    together with the thing that failed, so ordinary sentences like
#    "I could not make Tuesday work" are left alone.
LEAK_PATTERNS: tuple[str, ...] = (
    # -- 1. our own machinery, by name ---------------------------------
    r"\brejected\b",
    r"\bdeclined\b",
    r"\brefused\b",
    r"\bnot approved\b",
    r"\bneeds? (?:your )?confirmation before\b",
    r"\bapproval\b",
    r"\bpermission(?:s)?\b",
    r"\bunauthori[sz]ed\b",
    r"\bforbidden\b",
    r"\baccess denied\b",
    r"\bapi access\b",
    r"\bapi\b",
    r"\boauth\b",
    r"\bcredentials?\b",
    r"\btool calls?\b",
    # The names of our own tools.
    r"\bcreate_booking\b",
    r"\bcancel_booking\b",
    r"\bcheck_availability\b",
    r"\bsave_customer\b",
    r"\bget_customer\b",
    r"\bsearch_emails\b",
    r"\bread_email\b",
    r"\bsend_email\b",
    r"\bsearch_products\b",
    # The agent's own decisions, echoed back.
    r"\bnot requested by the customer\b",
    r"\bwas not carried out\b",
    r"\bnot carried out\b",
    r"\bmy backend\b",
    r"\bbackend\b",
    r"\bnot connected\b",
    r"\bnot linked\b",
    # "access to the calendar" - but not "access to the catalogue".
    r"\baccess to the (?:calendar|mailbox|account|api|google|gmail|drive)\b",
    r"\bon my side\b",
    r"\binternal\b",
    # -- 2. the agent could not do the thing, and the thing is ours ----
    r"\b(?:could not|couldn'?t|cannot|can'?t|unable to|not able to"
    r"|not been able to|not yet been able to|was not able to|were not able to"
    r"|did not|didn'?t|have not|haven'?t|has not|hasn'?t)\b[^.!?]{0,40}"
    r"\b(?:book(?:ed|ing)?|booking|schedul(?:e|ed|ing)|schedule|reserv(?:e|ed|ing)"
    r"|reservation|calendar|appointment|invitation|confirmation"
    r"|e-?mails?|mail|messages?)\b",
)

_LEAK_RE = tuple(re.compile(pattern, re.IGNORECASE) for pattern in LEAK_PATTERNS)


def find_leak(text: str) -> str:
    """Return the phrase that describes internal machinery, or an empty string.

    The phrase is returned so the support report can say what was nearly
    sent to the customer.
    """
    if not text:
        return ""
    for pattern in _LEAK_RE:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return ""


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
    if stopped_reason == "tool_error":
        return ValidationResult(
            ok=False,
            reason=TOOL_FAILURE,
            error=error or FAILURE_REASONS[TOOL_FAILURE],
        )
    if stopped_reason == "blocked_reply":
        return ValidationResult(
            ok=False,
            reason=INTERNAL_LEAK,
            error=error or FAILURE_REASONS[INTERNAL_LEAK],
        )
    if stopped_reason == "awaiting_approval":
        return ValidationResult(
            ok=False,
            reason=AWAITING_APPROVAL,
            error=error or FAILURE_REASONS[AWAITING_APPROVAL],
        )
    if stopped_reason == "declined":
        return ValidationResult(
            ok=False,
            reason=DECLINED,
            error=error or FAILURE_REASONS[DECLINED],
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
    leak = find_leak(output)
    if leak:
        return ValidationResult(
            ok=False,
            reason=INTERNAL_LEAK,
            error=f"the reply mentioned {leak!r} and was withheld",
        )

    return ValidationResult(ok=True)
