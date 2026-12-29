"""Generate a repeatable set of customer email test cases for MerOps support.

The generated fixture is used to exercise the email channel with realistic
customer inquiries:

* a brief definition of one catalog product,
* the price / availability of one catalog product,
* a comparison between two products from the same category.

A configurable, deterministic subset of cases also asks for a 60-minute
product demo booking.  Every case carries the customer's inbound email and a
short, catalog-backed reply from the MerOps support address.

Run from the ``MerOpsAgent`` directory::

    python scripts/generate_email_test_cases.py
    python scripts/generate_email_test_cases.py --count 100 --bookings 10 --seed 20261229

The output is deterministic for a given catalog, seed, count and reference
date, so regenerating the file should produce no diff.  Use ``--out`` to
generate a temporary copy without touching the committed fixture.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

SUPPORT_COMPANY = "MerOps Company"
SUPPORT_EMAIL = "clawmain3004@gmail.com"
SUPPORT_TIMEZONE = "America/Toronto"
DEFAULT_SEED = 20261229
DEFAULT_COUNT = 100
DEFAULT_BOOKINGS = 10
DEFAULT_REFERENCE_DATE = "2027-01-04"

FIRST_NAMES = [
    "Avery", "Maya", "Liam", "Sofia", "Noah", "Emma", "Lucas", "Chloe",
    "Ethan", "Zoe", "Mason", "Nora", "Owen", "Aria", "Leo", "Mila",
    "Caleb", "Layla", "Julian", "Hannah", "Ryan", "Grace", "Nathan", "Ella",
    "Isaac", "Scarlett", "Dylan", "Lily", "Adam", "Aurora", "Miles", "Hazel",
    "Logan", "Violet", "Carter", "Stella", "Wyatt", "Naomi", "Hunter", "Clara",
    "Evan", "Alice", "Cameron", "Ivy", "Jordan", "Ruby", "Taylor", "Freya",
    "Morgan", "Elise", "Casey", "Sienna", "Reid", "Lydia", "Quinn", "Tessa",
    "Blake", "Paige", "Rowan", "Celeste",
]

LAST_NAMES = [
    "Thompson", "Patel", "Nguyen", "Martin", "Garcia", "Wilson", "Anderson", "Taylor",
    "Thomas", "Moore", "Jackson", "Lee", "Harris", "Clark", "Lewis", "Young",
    "Walker", "Hall", "Allen", "Wright", "Scott", "Green", "Baker", "Adams",
    "Nelson", "Hill", "Ramirez", "Campbell", "Mitchell", "Roberts", "Carter", "Phillips",
    "Evans", "Turner", "Torres", "Parker", "Collins", "Edwards", "Stewart", "Morris",
    "Murphy", "Cook", "Rogers", "Morgan", "Peterson", "Cooper", "Reed", "Bailey",
    "Bell", "Gomez", "Kelly", "Howard", "Ward", "Cox", "Diaz", "Richardson",
    "Wood", "Watson", "Brooks", "Bennett",
]

QUOTES = {
    "definition": [
        "Could you please give me a brief description of the {product}?",
        "I'm looking for a short overview of the {product}. What kind of product is it and what does it include?",
        "Can you tell me what the {product} is and what it is designed for?",
    ],
    "price": [
        "How much does the {product} cost, and is it currently in stock?",
        "Could you please confirm the price and availability of the {product}?",
        "I'd like to know the list price of the {product} and whether it is available for immediate dispatch.",
    ],
    "comparison": [
        "Could you compare the {product_a} and the {product_b} for me? I'm trying to decide which one fits my needs.",
        "What are the main differences between the {product_a} and the {product_b}, including price?",
        "I'm considering the {product_a} and the {product_b}. How do they differ in features and price?",
    ],
}

BOOKING_START_TIMES = [
    "09:00", "09:30", "10:00", "10:30", "11:00", "11:30",
    "13:00", "13:30", "14:00", "14:30", "15:00", "15:30", "16:00",
]

DEMO_DURATION_MINUTES = 60
WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def load_catalog(path: Path) -> tuple[list[dict[str, Any]], str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    products = raw.get("products", raw) if isinstance(raw, dict) else raw
    if not isinstance(products, list) or not products:
        raise ValueError(f"catalog has no products: {path}")
    currency_note = str(raw.get("currency_note", "")) if isinstance(raw, dict) else ""
    return products, currency_note


def price_display(product: dict[str, Any]) -> str:
    """Match CatalogStore.Product.summary()'s price_display string."""
    return f"{float(product['price']):.2f} {product.get('currency', '')}"


def stock_sentence(product: dict[str, Any]) -> str:
    stock = int(product.get("stock", 0))
    if stock > 0:
        return f"{stock} units are in stock and available for immediate dispatch."
    return "This item is currently out of stock; the lead time is 2-4 weeks."


def stock_short(product: dict[str, Any]) -> str:
    stock = int(product.get("stock", 0))
    if stock > 0:
        return f"{stock} in stock"
    return "out of stock, lead time 2-4 weeks"


def calendar_block(product: dict[str, Any], booking: dict[str, Any] | None) -> str:
    if not booking:
        return ""
    return (
        f"Product demo: I have arranged a 60-minute product demo for the "
        f"{product['name']} on {booking['weekday']}, {booking['date']} from "
        f"{booking['start_time']} to {booking['end_time']} "
        f"({booking['timezone']}). A calendar invitation has been sent to "
        f"{booking['attendee_email']}."
    )


def signature() -> str:
    return f"--\n{SUPPORT_COMPANY}\n{SUPPORT_EMAIL}"


def build_inquiry(
    rng: random.Random,
    customer: dict[str, str],
    inquiry_type: str,
    products: list[dict[str, Any]],
    booking: dict[str, Any] | None,
) -> tuple[str, str]:
    if inquiry_type == "comparison":
        product_a, product_b = products[0], products[1]
        subject = f"Product comparison: {product_a['name']} vs {product_b['name']}"
        question = rng.choice(QUOTES[inquiry_type]).format(
            product_a=product_a["name"], product_b=product_b["name"]
        )
    else:
        product = products[0]
        if inquiry_type == "definition":
            subject = f"Product overview request: {product['name']}"
        else:
            subject = f"Price inquiry: {product['name']}"
        question = rng.choice(QUOTES[inquiry_type]).format(product=product["name"])

    paragraphs = [
        "Hi MerOps team,",
        f"My name is {customer['name']}. {question}",
    ]
    if booking:
        paragraphs.append(
            "I would also like to book a 60-minute product demo for the "
            f"{booking['product_name']} on {booking['weekday']}, "
            f"{booking['date']} at {booking['start_time']} "
            f"({booking['timezone']})."
        )
    paragraphs.append(f"Kind regards,\n{customer['name']}")
    body = "\n\n".join(paragraphs)
    return subject, body


def build_response(
    first_name: str,
    inquiry_type: str,
    products: list[dict[str, Any]],
    booking: dict[str, Any] | None,
) -> str:
    parts: list[str] = [f"Hi {first_name},"]

    if inquiry_type == "definition":
        product = products[0]
        parts.append(
            f"Thanks for reaching out. The {product['name']} is a "
            f"{product['description'][0].lower() + product['description'][1:]} "
            f"It is listed at {price_display(product)} (list price, excludes "
            f"VAT and shipping), and {stock_sentence(product).lower()}"
        )
        parts.append(
            "Let us know if you would like a formal quote, valid for 30 days, "
            "or a product demo."
        )
    elif inquiry_type == "price":
        product = products[0]
        parts.append(
            f"Thanks for your inquiry. The {product['name']} is priced at "
            f"{price_display(product)} per unit (list price, excludes VAT and "
            f"shipping). {stock_sentence(product)} {product['description']}"
        )
        parts.append(
            "A formal quote is valid for 30 days, and the standard new-customer "
            "discount of up to 10% is available on request. Reply with the "
            "quantity and delivery address if you would like a quote."
        )
    else:
        product_a, product_b = products[0], products[1]
        comparison_lines = [
            f"Thanks for your inquiry. Here is a quick comparison of the "
            f"{product_a['name']} and the {product_b['name']}:",
            f"- {product_a['name']}: {price_display(product_a)}; "
            f"{stock_short(product_a)}. {product_a['description']}",
            f"- {product_b['name']}: {price_display(product_b)}; "
            f"{stock_short(product_b)}. {product_b['description']}",
        ]
        parts.append("\n".join(comparison_lines))
        price_a = float(product_a["price"])
        price_b = float(product_b["price"])
        if price_a != price_b:
            cheaper, pricier = (
                (product_a, product_b) if price_a < price_b else (product_b, product_a)
            )
            difference = abs(price_a - price_b)
            currency = product_a.get("currency", "")
            parts.append(
                f"The {cheaper['name']} is the lower-priced option, while the "
                f"{pricier['name']} costs {difference:.2f} {currency} more. "
                "Let us know if you would like a formal quote or a product demo."
            )
        else:
            parts.append(
                "Both products are the same price. Let us know if you would "
                "like a formal quote or a product demo."
            )

    if booking:
        parts.append(
            calendar_block(booking["_product"], booking)
        )

    parts.append(signature())
    return "\n\n".join(parts)


def unique_customer_names(rng: random.Random, count: int) -> list[str]:
    pairs = [f"{first} {last}" for first, last in itertools.product(FIRST_NAMES, LAST_NAMES)]
    return rng.sample(pairs, count)


def cyclic_products(
    rng: random.Random, products: list[dict[str, Any]], count: int
) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    while len(chosen) < count:
        batch = list(products)
        rng.shuffle(batch)
        chosen.extend(batch)
    return chosen[:count]


def cyclic_comparison_pairs(
    rng: random.Random, products: list[dict[str, Any]], count: int
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    categories: dict[str, list[dict[str, Any]]] = {}
    for product in products:
        categories.setdefault(product["category"], []).append(product)
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for category in sorted(categories):
        category_products = categories[category]
        if len(category_products) < 2:
            continue
        pairs.extend(itertools.combinations(category_products, 2))
    if not pairs:
        raise ValueError("catalog needs at least two products in one category for comparisons")
    chosen: list[tuple[dict[str, Any], dict[str, Any]]] = []
    while len(chosen) < count:
        batch = list(pairs)
        rng.shuffle(batch)
        chosen.extend(batch)
    return chosen[:count]


def business_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def make_booking(
    rng: random.Random,
    reference_date: date,
    slot_index: int,
    email: str,
    customer_name: str,
    product: dict[str, Any],
) -> dict[str, Any]:
    day = business_days(reference_date, slot_index + 1)[-1]
    start_time = rng.choice(BOOKING_START_TIMES)
    hours, minutes = (int(part) for part in start_time.split(":"))
    end_minutes = hours * 60 + minutes + DEMO_DURATION_MINUTES
    end_time = f"{end_minutes // 60:02d}:{end_minutes % 60:02d}"
    booking = {
        "topic": f"Product demo - {product['name']} - {customer_name}",
        "product_id": product["id"],
        "product_name": product["name"],
        "date": day.isoformat(),
        "weekday": WEEKDAY_NAMES[day.weekday()],
        "start_time": start_time,
        "end_time": end_time,
        "timezone": SUPPORT_TIMEZONE,
        "duration_minutes": DEMO_DURATION_MINUTES,
        "attendee_email": email,
    }
    booking["_product"] = product  # removed before serialisation
    return booking


def generate_cases(
    catalog_path: Path,
    *,
    count: int = DEFAULT_COUNT,
    booking_count: int = DEFAULT_BOOKINGS,
    seed: int = DEFAULT_SEED,
    reference_date: date = date.fromisoformat(DEFAULT_REFERENCE_DATE),
) -> dict[str, Any]:
    if count < 1:
        raise ValueError("count must be at least 1")
    if booking_count < 0 or booking_count > count:
        raise ValueError("bookings must be between 0 and count")

    products, currency_note = load_catalog(catalog_path)
    rng = random.Random(seed)

    type_counts = {
        "definition": count // 3 + (1 if count % 3 > 0 else 0),
        "price": count // 3 + (1 if count % 3 > 1 else 0),
        "comparison": count // 3,
    }
    inquiry_types = (
        ["definition"] * type_counts["definition"]
        + ["price"] * type_counts["price"]
        + ["comparison"] * type_counts["comparison"]
    )
    rng.shuffle(inquiry_types)

    product_pool = {
        "definition": cyclic_products(rng, products, type_counts["definition"]),
        "price": cyclic_products(rng, products, type_counts["price"]),
    }
    comparison_pool = cyclic_comparison_pairs(rng, products, type_counts["comparison"])
    product_cursors = {"definition": 0, "price": 0, "comparison": 0}

    names = unique_customer_names(rng, count)
    booking_indices = set(rng.sample(range(count), booking_count)) if booking_count else set()
    ordered_booking_slots = sorted(booking_indices)

    cases: list[dict[str, Any]] = []
    for index in range(count):
        case_number = index + 1
        email = f"meropstestcase{case_number:03d}@test.com"
        name = names[index]
        first_name = name.split(" ", 1)[0]
        inquiry_type = inquiry_types[index]

        if inquiry_type == "comparison":
            products_for_case = list(comparison_pool[product_cursors[inquiry_type]])
            product_cursors[inquiry_type] += 1
        else:
            product = product_pool[inquiry_type][product_cursors[inquiry_type]]
            products_for_case = [product]
            product_cursors[inquiry_type] += 1

        booking = None
        if index in booking_indices:
            slot_index = ordered_booking_slots.index(index)
            booking = make_booking(
                rng,
                reference_date,
                slot_index,
                email,
                name,
                products_for_case[0],
            )
            booking_for_response = dict(booking)
            booking_for_response["_product"] = booking["_product"]
        else:
            booking_for_response = None

        customer = {"name": name, "first_name": first_name, "email": email}
        subject, inquiry_body = build_inquiry(
            rng, customer, inquiry_type, products_for_case, booking
        )
        response_body = build_response(
            first_name, inquiry_type, products_for_case, booking_for_response
        )

        serial_booking = None
        if booking is not None:
            serial_booking = {k: v for k, v in booking.items() if not k.startswith("_")}

        cases.append(
            {
                "id": f"meropstestcase{case_number:03d}",
                "case_number": case_number,
                "email": email,
                "name": name,
                "first_name": first_name,
                "inquiry_type": inquiry_type,
                "products": [
                    {
                        "id": product["id"],
                        "name": product["name"],
                        "category": product["category"],
                        "price_display": price_display(product),
                    }
                    for product in products_for_case
                ],
                "booking_requested": booking is not None,
                "booking": serial_booking,
                "inquiry": {
                    "from": f"{name} <{email}>",
                    "to": SUPPORT_EMAIL,
                    "subject": subject,
                    "body": inquiry_body,
                },
                "response": {
                    "from": f"{SUPPORT_COMPANY} <{SUPPORT_EMAIL}>",
                    "to": f"{name} <{email}>",
                    "subject": f"Re: {subject}",
                    "body": response_body,
                },
            }
        )

    return {
        "schema_version": 1,
        "description": (
            "Deterministic customer email test cases for the MerOps support "
            "mailbox, including catalog-backed expected replies."
        ),
        "generated_by": "scripts/generate_email_test_cases.py",
        "seed": seed,
        "reference_date": reference_date.isoformat(),
        "catalog": {
            "path": "data/catalog.json",
            "currency_note": currency_note,
            "product_count": len(products),
        },
        "support": {
            "company": SUPPORT_COMPANY,
            "email": SUPPORT_EMAIL,
            "timezone": SUPPORT_TIMEZONE,
        },
        "summary": {
            "total_cases": count,
            "booking_requests": booking_count,
            "inquiry_types": type_counts,
        },
        "test_cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=PROJECT_ROOT / "data" / "catalog.json",
        help="Path to the product catalog JSON.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "data" / "email_test_cases.json",
        help="Where to write the generated fixture.",
    )
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help="Number of test cases.")
    parser.add_argument(
        "--bookings",
        type=int,
        default=DEFAULT_BOOKINGS,
        help="How many random cases also request a product demo booking.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument(
        "--reference-date",
        default=DEFAULT_REFERENCE_DATE,
        help="First date considered when scheduling demo requests (YYYY-MM-DD).",
    )
    args = parser.parse_args(argv)

    document = generate_cases(
        args.catalog,
        count=args.count,
        booking_count=args.bookings,
        seed=args.seed,
        reference_date=date.fromisoformat(args.reference_date),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {document['summary']['total_cases']} test cases "
        f"({document['summary']['booking_requests']} with demo bookings) to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
