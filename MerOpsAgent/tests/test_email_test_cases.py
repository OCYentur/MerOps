"""Validation tests for the generated customer email test cases.

The fixture at ``data/email_test_cases.json`` is a repeatable test template:
100 dummy customer inquiries, 10 of which also request a product demo booking,
each paired with a catalog-backed response from the MerOps support address.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from generate_email_test_cases import (  # noqa: E402
    DEFAULT_BOOKINGS,
    DEFAULT_COUNT,
    DEFAULT_REFERENCE_DATE,
    DEFAULT_SEED,
    SUPPORT_EMAIL,
    generate_cases,
)

FIXTURE_PATH = PROJECT_ROOT / "data" / "email_test_cases.json"
CATALOG_PATH = PROJECT_ROOT / "data" / "catalog.json"


def load_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def load_catalog() -> dict[str, dict]:
    raw = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    products = raw.get("products", raw) if isinstance(raw, dict) else raw
    return {str(product["id"]): product for product in products}


def test_fixture_has_100_incremental_customers_and_10_bookings() -> None:
    document = load_fixture()
    cases = document["test_cases"]

    assert document["schema_version"] == 1
    assert document["support"]["email"] == SUPPORT_EMAIL
    assert document["summary"]["total_cases"] == DEFAULT_COUNT == 100
    assert document["summary"]["booking_requests"] == DEFAULT_BOOKINGS == 10
    assert len(cases) == 100

    emails = [case["email"] for case in cases]
    expected_emails = [f"meropstestcase{number:03d}@test.com" for number in range(1, 101)]
    assert emails == expected_emails

    names = [case["name"] for case in cases]
    assert len(set(names)) == 100
    assert all(name.strip() and len(name.split()) >= 2 for name in names)
    for case in cases:
        assert case["first_name"] == case["name"].split(" ", 1)[0]
        assert case["email"].startswith("meropstestcase")
        assert case["inquiry"]["to"] == SUPPORT_EMAIL
        assert case["inquiry"]["from"] == f"{case['name']} <{case['email']}>"
        assert case["name"] in case["inquiry"]["body"]
        assert case["inquiry"]["body"].startswith("Hi MerOps team,")

    booking_cases = [case for case in cases if case["booking_requested"]]
    assert len(booking_cases) == 10
    for case in booking_cases:
        assert case["booking"] is not None
        assert case["booking"]["duration_minutes"] == 60
        assert case["booking"]["attendee_email"] == case["email"]
        assert case["booking"]["product_id"] == case["products"][0]["id"]
        assert "product demo" in case["inquiry"]["body"].lower()
        assert case["booking"]["topic"].endswith(f" - {case['name']}")
        assert case["booking"]["topic"].index(case["name"]) > case["booking"]["topic"].index(
            "Product demo"
        )


def test_inquiry_types_cover_definition_price_and_same_category_comparisons() -> None:
    document = load_fixture()
    cases = document["test_cases"]
    catalog = load_catalog()

    counts = Counter(case["inquiry_type"] for case in cases)
    assert counts == {"definition": 34, "price": 33, "comparison": 33}
    assert document["summary"]["inquiry_types"] == dict(counts)

    for case in cases:
        products = case["products"]
        if case["inquiry_type"] == "comparison":
            assert len(products) == 2
            first, second = products
            assert first["id"] != second["id"]
            assert first["category"] == second["category"]
            assert catalog[first["id"]]["category"] == catalog[second["id"]]["category"]
            assert first["name"] in case["inquiry"]["body"]
            assert second["name"] in case["inquiry"]["body"]
        else:
            assert len(products) == 1
            assert products[0]["name"] in case["inquiry"]["body"]

        product = catalog[products[0]["id"]]
        assert products[0]["name"] == product["name"]
        assert products[0]["price_display"] == f"{float(product['price']):.2f} {product['currency']}"

    comparison_pairs = {
        tuple(p["id"] for p in case["products"])
        for case in cases
        if case["inquiry_type"] == "comparison"
    }
    assert len(comparison_pairs) == 9


def test_every_response_is_catalog_backed_and_addressed_to_the_customer() -> None:
    document = load_fixture()
    catalog = load_catalog()
    support = document["support"]

    for case in document["test_cases"]:
        response = case["response"]
        body = response["body"]
        products = [catalog[p["id"]] for p in case["products"]]

        assert response["from"] == f"{support['company']} <{SUPPORT_EMAIL}>"
        assert response["to"] == case["inquiry"]["from"]
        assert response["subject"] == f"Re: {case['inquiry']['subject']}"
        assert body.startswith(f"Hi {case['first_name']},\n\n")
        assert body.endswith(f"--\n{support['company']}\n{SUPPORT_EMAIL}")
        assert "USD" not in body and "EUR" not in body

        for product in products:
            assert product["name"] in body
            assert f"{float(product['price']):.2f} {product['currency']}" in body
            description = product["description"]
            if case["inquiry_type"] == "definition":
                description = description[0].lower() + description[1:]
            assert description in body

        if case["booking_requested"]:
            booking = case["booking"]
            assert "60-minute product demo" in body
            assert booking["date"] in body
            assert booking["weekday"] in body
            assert booking["start_time"] in body
            assert booking["end_time"] in body
            assert booking["timezone"] in body
            assert case["email"] in body
        else:
            assert "I have arranged a 60-minute product demo" not in body


def test_fixture_is_reproducible_from_the_generator() -> None:
    document = load_fixture()
    regenerated = generate_cases(
        CATALOG_PATH,
        count=DEFAULT_COUNT,
        booking_count=DEFAULT_BOOKINGS,
        seed=DEFAULT_SEED,
        reference_date=date.fromisoformat(DEFAULT_REFERENCE_DATE),
    )
    assert regenerated == document


def test_price_and_definition_responses_use_the_catalog_description() -> None:
    document = load_fixture()
    for case in document["test_cases"]:
        if case["inquiry_type"] == "definition":
            product_name = case["products"][0]["name"]
            assert re.search(
                rf"The {re.escape(product_name)} is a ",
                case["response"]["body"],
            )
        if case["inquiry_type"] == "price":
            assert "per unit (list price, excludes VAT and shipping)" in case["response"]["body"]
