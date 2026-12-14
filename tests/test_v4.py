import json

import pytest

from aislerank.config import Settings
from aislerank.data.windows import Windows
from aislerank.retrieval.query import parse
from aislerank.retrieval.relations import classify, relation
from aislerank.services.releases import assignment, publish, rollback


def test_windows():
    stream = Windows()
    row = dict(user_id="u", event_id="a", ts=3599, received=4199, kind="favorite")
    stream.add(row)
    stream.add(row)
    stream.add({**row, "event_id": "b", "received": 4200})
    assert stream.snapshot(4199) == {}
    assert stream.snapshot(4200) == {("u", 0, "favorite"): 1}
    assert stream.rejected == {"duplicate": 1, "late": 1}


def test_allocations():
    with pytest.raises(ValueError):
        Settings(_env_file=None, itemcf_percent=80, multi_interest_percent=21)
    for i in range(100):
        assert assignment(str(i), "a", {"itemcf": 100}) == "itemcf"
        assert assignment(str(i), "a", {}) == "hybrid"


def test_rollback_and_digest(tmp_path):
    a = tmp_path / "model"
    a.write_bytes(b"a")
    root = tmp_path / "versions"
    assert not publish(root, "none", a, "c", True, float("nan"), 0.5)
    assert publish(root, "one", a, "c", True, 0.6, 0.5)
    assert not publish(root, "two", a, "d", False, 0.9, 0.5)
    assert publish(root, "three", a, "e", True, 0.9, 0.5)
    a.write_bytes(b"modified")
    with pytest.raises(ValueError):
        rollback(root)
    assert json.loads((root / "active.json").read_text())["release"] == "three"
    a.write_bytes(b"a")
    assert rollback(root)["release"] == "one"


@pytest.mark.parametrize(
    ("query", "title", "eligible"),
    [
        ("雅马哈吉他", "Yamaha Acoustic Guitar with Strings", True),
        ("雅马哈吉他", "Fender acoustic guitar", False),
        ("Shure SM58 麦克风", "Shure SM57 microphone", False),
        ("吉他", "Fender Guitar Fret Wire", False),
        ("吉他", "Guitar Chords Chart", False),
        ("吉他弦", "Guitar Strings", True),
        ("coffee maker filters", "Coffee Maker Filters", True),
        ("咖啡机", "Milk Frothing Pitcher for Coffee Maker", False),
        ("洗面奶", "Wound and Skin Cleanser", False),
        ("麦克风", "Wireless microphone with stand", True),
    ],
)
def test_relationships(query, title, eligible):
    assert relation(classify(parse(query).query), title)[0] is eligible
