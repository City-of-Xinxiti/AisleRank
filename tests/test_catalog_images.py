"""Verify that the catalog preserves image views and available resolutions."""

import pytest
from pydantic import ValidationError

from aislerank.schemas.catalog import Product


def test_product_preserves_multiple_image_views_and_resolutions():
    images = [
        {
            "variant": "MAIN",
            "thumb": "https://example.com/main-thumb.jpg",
            "large": "https://example.com/main-large.jpg",
            "hi_res": None,
        },
        {
            "variant": "PT01",
            "thumb": None,
            "large": "https://example.com/side-large.jpg",
            "hi_res": "https://example.com/side-hires.jpg",
        },
    ]
    product = Product(
        product_id="fixture-1",
        title="Image fixture",
        images=images,
        source={"dataset": "fixture", "record_id": "fixture-1"},
    )
    assert product.model_dump(mode="json")["images"] == images
    assert product.source.url is None


def test_product_can_have_no_images_and_reports_invalid_image_urls():
    fields = {
        "product_id": "fixture-1",
        "title": "Image fixture",
        "source": {"dataset": "fixture", "record_id": "fixture-1"},
    }
    assert Product(**fields).images == []
    with pytest.raises(ValidationError) as error:
        Product(**fields, images=[{"large": "not-a-url"}])
    assert error.value.errors()[0]["loc"] == ("images", 0, "large")
