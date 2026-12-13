"""Exercise metadata loading and cleaning using explicit engineering fixtures."""

import json
import logging

import pytest

from aislerank.data.catalog import load_catalog


def write_metadata(tmp_path, records):
    path = tmp_path / "meta_fixture.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    return path


def test_maps_parent_id_and_keeps_all_image_views_and_source_locations(tmp_path):
    path = write_metadata(
        tmp_path,
        [
            {
                "parent_asin": " PARENT-1 ",
                "asin": "CHILD-1",
                "title": " 商品名称 ",
                "price": "19.99",
                "images": [
                    {"variant": "MAIN", "thumb": "https://example.com/thumb.jpg", "hi_res": None},
                    {
                        "variant": "PT01",
                        "large": "https://example.com/side.jpg",
                        "hi_res": "https://example.com/side-hires.jpg",
                    },
                ],
                "average_rating": 4.8,
            }
        ],
    )
    original = path.read_bytes()
    [product] = load_catalog(path)
    assert product.product_id == "PARENT-1"
    assert product.title == "商品名称"
    assert product.price == 19.99
    assert product.currency is None  # Numeric prices do not establish a currency.
    assert product.score is None  # Average ratings are not ranking scores.
    assert [image.variant for image in product.images] == ["MAIN", "PT01"]
    assert str(product.images[1].hi_res) == "https://example.com/side-hires.jpg"
    assert product.source.dataset == path.name
    assert product.source.record_id == "1"
    assert product.source.url is None
    assert path.read_bytes() == original


@pytest.mark.parametrize("price", [None, "None", "", "nan", "inf", -1, True, {}, [], "$19.99"])
def test_invalid_or_missing_prices_remain_unknown(tmp_path, price):
    path = write_metadata(tmp_path, [{"parent_asin": "P1", "title": "Fixture", "price": price}])
    [product] = load_catalog(path)
    assert product.price is None


@pytest.mark.parametrize("price", [0, "0", 19.99, " 19.99 "])
def test_accepts_nonnegative_numeric_prices(tmp_path, price):
    path = write_metadata(tmp_path, [{"parent_asin": "P1", "title": "Fixture", "price": price}])
    assert load_catalog(path)[0].price == float(price)


def test_keeps_missing_titles_with_useful_metadata_and_skips_empty_records(tmp_path, caplog):
    path = write_metadata(
        tmp_path,
        [
            {"parent_asin": "DESCRIBED", "title": " ", "description": [None, "描述信息"]},
            {"parent_asin": "FEATURED", "features": ["特征信息"]},
            {"parent_asin": "RATED", "average_rating": 4.2},
            {"parent_asin": "PRICED", "price": 0},
            {"parent_asin": "EMPTY", "title": None, "description": [], "average_rating": None},
            {"parent_asin": "INVALID", "title": "None", "price": "nan", "average_rating": 99},
            {"title": "Missing parent ID"},
            {"parent_asin": "  ", "title": "Blank parent ID"},
        ],
    )
    with caplog.at_level(logging.INFO, logger="aislerank.data.catalog"):
        products = load_catalog(path)
    assert [product.product_id for product in products] == [
        "DESCRIBED",
        "FEATURED",
        "RATED",
        "PRICED",
    ]
    assert products[0].title == "商品名称缺失：描述信息"
    assert products[1].title == "商品名称缺失：特征信息"
    assert products[2].title == "商品名称缺失（RATED）"
    assert all(product.score is None for product in products)
    assert "skipped_no_product_info" in caplog.text
    assert "skipped_missing_id" in caplog.text


def test_repeated_parent_ids_are_preserved_with_distinct_source_lines(tmp_path, caplog):
    path = tmp_path / "meta_fixture.jsonl"
    record = {"parent_asin": "SAME-PARENT", "title": "Fixture"}
    path.write_text("\n" + json.dumps(record) + "\n\n" + json.dumps(record), encoding="utf-8")
    with caplog.at_level(logging.INFO, logger="aislerank.data.catalog"):
        products = load_catalog(path)
    assert len(products) == 2
    assert [product.product_id for product in products] == ["SAME-PARENT", "SAME-PARENT"]
    assert [product.source.record_id for product in products] == ["2", "4"]
    assert "repeated_parent_ids" in caplog.text


def test_bad_image_size_does_not_remove_other_sizes_or_views(tmp_path):
    path = write_metadata(
        tmp_path,
        [
            {
                "parent_asin": "P1",
                "title": "Fixture",
                "images": [
                    {
                        "variant": "MAIN",
                        "thumb": "bad-url",
                        "large": "https://example.com/main.jpg",
                    },
                    {"variant": "PT01", "hi_res": "https://example.com/side.jpg"},
                    {"thumb": "bad-url"},
                    None,
                ],
                "url": "not-a-url",
            }
        ],
    )
    [product] = load_catalog(path)
    assert len(product.images) == 2
    assert product.images[0].thumb is None
    assert str(product.images[0].large) == "https://example.com/main.jpg"
    assert product.images[1].variant == "PT01"
    assert product.source.url is None


@pytest.mark.parametrize(
    "currency,expected", [(None, None), ("usd", "USD"), ("", None), ("dollars", None)]
)
def test_currency_is_only_mapped_from_an_explicit_code(tmp_path, currency, expected):
    path = write_metadata(
        tmp_path, [{"parent_asin": "P1", "title": "Fixture", "currency": currency}]
    )
    assert load_catalog(path)[0].currency == expected


@pytest.mark.parametrize("line", ["not json", "[]", "null"])
def test_malformed_records_report_the_file_and_physical_line(tmp_path, line):
    path = tmp_path / "meta_fixture.jsonl"
    path.write_text("\n" + line, encoding="utf-8")
    with pytest.raises(ValueError, match=r"meta_fixture.jsonl, line 2"):
        load_catalog(path)


def test_review_input_is_rejected_instead_of_becoming_a_product(tmp_path):
    path = write_metadata(
        tmp_path,
        [
            {
                "parent_asin": "P1",
                "asin": "C1",
                "user_id": "U1",
                "title": "Review title",
                "text": "Review body",
                "rating": 5,
            }
        ],
    )
    with pytest.raises(ValueError, match="expects product metadata, not reviews"):
        load_catalog(path)


def test_empty_file_returns_empty_list_and_missing_file_still_raises(tmp_path):
    path = write_metadata(tmp_path, [])
    assert load_catalog(path) == []
    with pytest.raises(FileNotFoundError):
        load_catalog(tmp_path / "missing.jsonl")
