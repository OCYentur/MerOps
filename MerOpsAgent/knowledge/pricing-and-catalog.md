# Pricing and catalog notes

## Catalog
The catalog is the single source of truth for products, list prices, stock
levels and technical attributes. Search it with `search_products` and read
one item with `get_product`.

## Prices
- All list prices are in USD and exclude VAT and shipping.
- A quotation is valid for 30 days.
- Standard discount for a new customer: up to 10%. Above 10% needs a human.

## Stock
`stock` is the number of units available for immediate dispatch. A stock
level of 0 means "not in stock"; a lead time is then 2-4 weeks depending on
the model. Never invent a delivery date - say the lead time is 2-4 weeks.

## Categories in the catalog
coffee-machines, grinders, accessories, audio, services.
