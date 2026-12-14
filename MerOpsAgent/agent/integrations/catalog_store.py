"""Product catalog store.

Backed by a JSON file so it can be committed, diffed and edited without a
database. Replace ``CatalogStore`` with a real PIM call and nothing else in
the agent has to change.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class Product:
    id: str
    name: str
    category: str
    price: float
    currency: str
    description: str = ""
    stock: int = 0
    attributes: dict[str, Any] = None  # type: ignore[assignment]
    tags: list[str] = None  # type: ignore[assignment]

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "price": self.price,
            "currency": self.currency,
            # One unambiguous string: models pair a bare number with the wrong
            # currency far less often when the currency is already attached.
            "price_display": f"{self.price:.2f} {self.currency}",
            "stock": self.stock,
            "tags": self.tags or [],
        }

    def detail(self) -> dict[str, Any]:
        data = self.summary()
        data["description"] = self.description
        data["attributes"] = self.attributes or {}
        return data


class CatalogStore:
    """Loads the catalog file and answers lookups."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.products: list[Product] = []
        self.currency_note = ""
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self.products = []
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self.products = []
            return
        items = raw.get("products", raw) if isinstance(raw, dict) else raw
        self.currency_note = (
            str(raw.get("currency_note", "")) if isinstance(raw, dict) else ""
        )
        products: list[Product] = []
        for item in items or []:
            products.append(
                Product(
                    id=str(item.get("id", "")),
                    name=str(item.get("name", "")),
                    category=str(item.get("category", "general")),
                    price=float(item.get("price", 0.0)),
                    currency=str(item.get("currency", "USD")),
                    description=str(item.get("description", "")),
                    stock=int(item.get("stock", 0)),
                    attributes=item.get("attributes", {}) or {},
                    tags=list(item.get("tags", []) or []),
                )
            )
        self.products = products

    def reload(self) -> None:
        with self._lock:
            self._load()

    # -- queries ---------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        category: str = "",
        in_stock: bool = False,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        query_tokens = _tokens(query)
        category_token = _tokens(category.lower())
        results: list[tuple[float, Product]] = []

        for product in self.products:
            if category_token and category_token[0] not in _tokens(product.category):
                continue
            if in_stock and product.stock <= 0:
                continue

            haystack = _tokens(
                " ".join(
                    [
                        product.name,
                        product.category,
                        product.description,
                        " ".join(product.tags or []),
                        " ".join(f"{k} {v}" for k, v in (product.attributes or {}).items()),
                    ]
                )
            )
            if not query_tokens:
                score = 1.0
            else:
                score = 0.0
                for token in query_tokens:
                    if token in haystack:
                        score += 2.0
                    elif any(token in candidate for candidate in haystack):
                        score += 0.5
                if score == 0:
                    continue
            results.append((score, product))

        results.sort(key=lambda pair: (-pair[0], pair[1].name))
        return [product.summary() for _, product in results[: max(1, limit)]]

    def get(self, product_id: str) -> dict[str, Any] | None:
        wanted = product_id.strip().lower()
        for product in self.products:
            if product.id.lower() == wanted:
                return product.detail()
        return None

    def categories(self) -> list[str]:
        return sorted({p.category for p in self.products})
