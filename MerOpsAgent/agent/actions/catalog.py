"""Product catalog tools."""

from __future__ import annotations

from typing import Any

from ..clients import Clients
from ..config import Settings
from ..tools import ToolRegistry


def register_catalog_tools(registry: ToolRegistry, clients: Clients, settings: Settings) -> ToolRegistry:
    catalog = clients.catalog

    def search_products(
        query: str = "",
        category: str = "",
        in_stock: bool = False,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Search the product catalog and return matching products.

        Use this for any question about what the company sells, prices or
        availability. `query` matches name, description, category and tags -
        pass an empty string to browse the whole catalog. The response also
        lists the available categories. Call get_product for full details on
        one item.
        """
        results = catalog.search(query, category=category, in_stock=in_stock, limit=limit)
        return {
            "query": query,
            "category_filter": category or None,
            "count": len(results),
            "products": results,
            "categories": catalog.categories(),
            "currency_note": catalog.currency_note
            or "all catalog prices are in the currency given in price_display",
        }

    def get_product(product_id: str) -> dict[str, Any]:
        """Get the full details of one product by its catalog id.

        Use the id returned by search_products. Returns price, stock,
        description and attributes. Returns `found: false` for an unknown id.
        """
        product = catalog.get(product_id)
        if product is None:
            return {
                "found": False,
                "product_id": product_id,
                "hint": "unknown product id - use search_products to list valid ids",
            }
        return {"found": True, "product": product}

    registry.add(
        "search_products",
        "Search the product catalog for products matching a query. Use it for "
        "any question about what is sold, its price, or availability. Returns "
        "product ids, names, prices, stock and the list of categories. An "
        "empty query browses the whole catalog.",
        {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search terms matched against product name, description, category and tags. Use \"\" to browse everything.",
                    "default": "",
                    "maxLength": 200,
                },
                "category": {
                    "type": "string",
                    "description": "Restrict results to one category, e.g. 'coffee'. Empty means all categories.",
                    "default": "",
                    "maxLength": 80,
                },
                "in_stock": {
                    "type": "boolean",
                    "description": "When true, only return products currently in stock.",
                    "default": False,
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of products to return.",
                    "minimum": 1,
                    "maximum": 20,
                    "default": 5,
                },
            },
            "required": [],
            "additionalProperties": False,
        },
        search_products,
        tags=("catalog",),
    )

    registry.add(
        "get_product",
        "Get full details (price, stock, description, attributes) for one "
        "product by its catalog id.",
        {
            "type": "object",
            "properties": {
                "product_id": {
                    "type": "string",
                    "description": "The product id from search_products, e.g. 'PRD-1001'.",
                    "minLength": 1,
                    "maxLength": 64,
                }
            },
            "required": ["product_id"],
            "additionalProperties": False,
        },
        get_product,
        tags=("catalog",),
    )
    return registry
