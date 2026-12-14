"""Customer tools.

The model extracts what the customer actually said about themselves and
writes it here. The store decides which record that is and what to keep: the
identity comes from the channel, not from the model, and an empty value never
replaces a known one.
"""

from __future__ import annotations

from typing import Any

from ..context import get_turn_context
from ..customers import CustomerStore
from ..tools import ToolRegistry


def register_customer_tools(registry: ToolRegistry, customers: CustomerStore) -> ToolRegistry:
    def get_customer() -> dict[str, Any]:
        """Look up the customer record for the person you are talking to.

        Use it before greeting or quoting, to see what is already known:
        name, email, phone, social profile and their preferred method of
        communication.
        """
        context = get_turn_context()
        if not context.is_known:
            return {"found": False, "note": "no customer identity for this turn"}

        customer = customers.find_by_identity(context.channel, context.external_id)
        if customer is None:
            return {"found": False, "note": "this customer has no record yet"}

        return {
            "found": True,
            "customer": customer.to_dict(),
            "identities": customers.identities(customer.id),
        }

    def save_customer(
        first_name: str = "",
        last_name: str = "",
        email: str = "",
        phone: str = "",
        social_profile: str = "",
    ) -> dict[str, Any]:
        """Create or update the customer record for the person you are talking to.

        Call it as soon as the customer tells you something about themselves.
        Pass ONLY what they actually stated - leave a field empty rather than
        guessing, and never invent a name, number or profile. The email
        address is already known for an email conversation, so you do not
        need to repeat it.

        Returns the stored record, so you can address the customer by name.
        """
        context = get_turn_context()
        if not context.is_known:
            return {
                "ok": False,
                "error": "no customer identity for this turn - cannot save",
            }

        customer, created = customers.upsert(
            channel=context.channel,
            external_id=context.external_id,
            first_name=first_name,
            last_name=last_name,
            email=email,
            phone=phone,
            social_profile=social_profile,
        )
        return {
            "ok": True,
            "created": created,
            "customer": customer.to_dict(),
        }

    registry.add(
        "get_customer",
        "Look up the customer record for the person you are talking to: name, "
        "email, phone, social profile and preferred method of communication. "
        "Use it before greeting or quoting.",
        {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        get_customer,
        tags=("customer",),
    )

    registry.add(
        "save_customer",
        "Create or update the customer record for the person you are talking to. "
        "Call it as soon as they tell you their name, phone number or social "
        "profile. Pass only what they actually stated; leave unknown fields "
        "empty and never guess.",
        {
            "type": "object",
            "properties": {
                "first_name": {
                    "type": "string",
                    "description": "The customer's first name, exactly as they gave it.",
                    "default": "",
                    "maxLength": 120,
                },
                "last_name": {
                    "type": "string",
                    "description": "The customer's last name, exactly as they gave it.",
                    "default": "",
                    "maxLength": 120,
                },
                "email": {
                    "type": "string",
                    "description": "An email address the customer stated. Already known for email conversations, so leave empty unless they give a different one.",
                    "default": "",
                    "maxLength": 320,
                },
                "phone": {
                    "type": "string",
                    "description": "A phone number the customer stated, e.g. '+31 6 1234 5678'.",
                    "default": "",
                    "maxLength": 40,
                },
                "social_profile": {
                    "type": "string",
                    "description": "A social media profile or handle the customer stated, e.g. 'linkedin.com/in/jane' or '@jane'.",
                    "default": "",
                    "maxLength": 300,
                },
            },
            "required": [],
            "additionalProperties": False,
        },
        save_customer,
        tags=("customer",),
    )
    return registry
