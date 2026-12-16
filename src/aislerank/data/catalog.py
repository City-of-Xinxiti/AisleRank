"""Load Amazon product metadata JSONL without changing original records."""

import json
import logging
import math
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import HttpUrl, TypeAdapter, ValidationError

from aislerank.schemas.catalog import Product, ProductImage, ProductSource

logger = logging.getLogger(__name__)
_HTTP_URL = TypeAdapter(HttpUrl)
_MISSING_TEXT = {"none", "null", "nan", "n/a"}
AMAZON_USD_SOURCES = (
    "meta_All_Beauty.jsonl",
    "meta_Appliances.jsonl",
    "meta_Musical_Instruments.jsonl",
)


def historical_price(product: Product) -> Product:
    """Apply the Amazon Reviews 2023 USD assumption to priced records."""
    if (
        product.price is not None
        and product.currency is None
        and product.source.dataset in AMAZON_USD_SOURCES
    ):
        return product.model_copy(update={"currency": "USD", "currency_assumed": True})
    return product


def load_catalog(path: Path) -> list[Product]:
    """Read metadata and retain repeated parent IDs as separate source records.

    Missing names get an explicit display label if other useful metadata exists.
    Bad optional values become None; bad JSON and review input fail with a line
    location. Missing IDs and uninformative records are skipped and counted.
    Source dataset/file and 1-based physical line follow the existing convention.
    """
    return list(iter_catalog(path))


def iter_catalog(path: Path) -> Iterator[Product]:
    loaded = 0
    counts: Counter[str] = Counter()
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as catalog_file:
        for line_number, line in enumerate(catalog_file, start=1):
            if not line.strip():
                counts["blank_lines"] += 1
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path.name}, line {line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected a metadata object in {path.name}, line {line_number}")
            if "user_id" in record and ("text" in record or "rating" in record):
                raise ValueError(
                    f"Review record in {path.name}, line {line_number}; "
                    "load_catalog expects product metadata, not reviews"
                )
            counts["records"] += 1
            product_id = _text(record.get("parent_asin"))
            if product_id is None:
                counts["skipped_missing_id"] += 1
                continue

            price = _price(record.get("price"))
            currency = _currency(record.get("currency"))
            images = _images(record.get("images"), counts)
            if _text(str(record.get("price"))) is not None and price is None:
                counts["invalid_prices"] += 1
            if _text(str(record.get("currency"))) is not None and currency is None:
                counts["invalid_currencies"] += 1

            title = _text(record.get("title"))
            if title is None:
                hint = _first_text(record.get("description")) or _first_text(record.get("features"))
                average_rating = _price(record.get("average_rating"))
                has_rating = average_rating is not None and 1 <= average_rating <= 5
                if not (hint or images or price is not None or has_rating):
                    counts["skipped_no_product_info"] += 1
                    continue
                # A labelled display value, not an invented original product name.
                title = f"商品名称缺失：{hint[:120]}" if hint else f"商品名称缺失（{product_id}）"
                counts["missing_title_labels"] += 1

            loaded += 1
            product = Product(
                product_id=product_id,
                title=title,
                description=_texts(record.get("description")),
                features=_texts(record.get("features")),
                average_rating=_rating(record.get("average_rating")),
                rating_number=_rating_count(record.get("rating_number")),
                price=price,
                currency=currency,
                images=images,
                score=None,
                source=ProductSource(
                    dataset=path.name,
                    record_id=str(line_number),
                    url=_url(record.get("url")),
                ),
            )
            yield historical_price(product)
            if product_id in seen_ids:
                counts["repeated_parent_ids"] += 1
            seen_ids.add(product_id)

    logger.info("catalog_loaded file=%s loaded=%d counts=%s", path.name, loaded, dict(counts))


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if value and value.casefold() not in _MISSING_TEXT else None


def _first_text(value: Any) -> str | None:
    if isinstance(value, list):
        return next((text for item in value if (text := _text(item)) is not None), None)
    return _text(value)


def _texts(value: Any) -> list[str]:
    values = value if isinstance(value, list) else [value]
    return [text for item in values if (text := _text(item)) is not None]


def _rating(value: Any) -> float | None:
    number = _price(value)
    return number if number is not None and 1 <= number <= 5 else None


def _rating_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    try:
        number = int(value)
    except ValueError:
        return None
    return number if number >= 0 else None


def _price(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _currency(value: Any) -> str | None:
    text = _text(value)
    if text is None:
        return None
    text = text.upper()
    return text if len(text) == 3 and text.isascii() and text.isalpha() else None


def _url(value: Any) -> HttpUrl | None:
    text = _text(value)
    if text is None:
        return None
    try:
        return _HTTP_URL.validate_python(text)
    except ValidationError:
        return None


def _images(value: Any, counts: Counter[str]) -> list[ProductImage]:
    if value is None:
        return []
    if not isinstance(value, list):
        counts["invalid_image_records"] += 1
        return []
    images = []
    for item in value:
        if not isinstance(item, dict):
            counts["invalid_image_records"] += 1
            continue
        urls = {size: _url(item.get(size)) for size in ("thumb", "large", "hi_res")}
        for size, url in urls.items():
            if _text(item.get(size)) is not None and url is None:
                counts["invalid_image_urls"] += 1
        if not any(urls.values()):
            counts["skipped_empty_images"] += 1
            continue
        images.append(ProductImage(variant=_text(item.get("variant")), **urls))
    return images
