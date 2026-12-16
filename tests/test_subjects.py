import json

import pytest

from aislerank.config import Settings
from aislerank.data.index import build
from aislerank.schemas.catalog import SearchRequest
from aislerank.services.products import ProductService


@pytest.fixture(params=["hybrid", "indexed"])
def search(tmp_path, request):
    titles = {
        "fridge": "Compact refrigerator with water filter",
        "filter": "Water filter for refrigerator",
        "bin": "Refrigerator storage bin",
        "organizer": "Fridge-Plus Drink Organizer",
        "washer": "Portable washer with drain pump",
        "pump": "Washer drain pump replacement",
        "hat": "Hat washer for washing machine",
        "oven": "Convection wall oven with rack",
        "element": "Electric oven heating element",
        "rack": "Oven rack",
        "microwave": "Countertop microwave oven",
        "audio": "Sony Bluetooth headphones with travel case",
        "piano": "Yamaha digital piano + Sony headphones",
        "case": "Travel case for Sony headphones",
        "other": "Wireless headphones compatible with Sony phones",
        "mic": "Sony professional headset microphone",
        "stand": "Aluminum headphone stand",
        "control": "Oven control replaces 316455420 (Electric Oven)",
        "relay": "Electric oven relay",
        "metal": "Metal tension rod washer",
        "lamp": "Wall oven lamp halogen",
        "cleaner": "Wireless earbuds cleaning pen",
        "alarm": "Refrigerator door alarm for mini fridge",
    }
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text(
        "\n".join(
            json.dumps(dict(parent_asin=k, title=v, price=i, currency="USD", average_rating=4))
            for i, (k, v) in enumerate(titles.items(), 1)
        ),
        encoding="utf8",
    )
    index = tmp_path / "index.db"
    if request.param == "indexed":
        build([catalog], index)
    service = ProductService(
        Settings(
            _env_file=None,
            engine=request.param,
            catalog_path=catalog,
            index_path=index,
            feedback_db=tmp_path / "feedback.db",
        )
    )

    def ids(query, **params):
        result = service.search_products(SearchRequest(query=query, **params))
        return [p.product_id for p in result.items]

    return ids


def test_appliances_and_explicit_parts(search):
    assert search("冰箱") == ["fridge"]
    assert search("冰箱滤芯") == ["filter"]
    assert search("洗衣机") == ["washer"]
    assert search("洗衣机排水泵") == ["pump"]
    assert search("烤箱") == ["oven"]
    assert search("烤箱加热管") == ["element"]
    assert search("oven rack") == ["rack"]
    assert search("microwave oven") == ["microwave"]
    assert search("oven", sort="price_asc", currency="USD", max_price=7) == []
    assert search("oven", sort="price_asc", currency="USD") == ["oven"]


def test_headphone_brand_and_bundles(search):
    assert search("索尼耳机") == ["audio"]
    assert search("耳机必须蓝牙") == ["audio"]
    assert search("耳机支架") == ["stand"]
    assert search("Sony headphone case") == ["case"]
    assert set(search("耳机", sort="rating_desc")) == {"audio", "other"}
