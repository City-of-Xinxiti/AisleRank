"""Product families, accessory evidence and query completions."""

import re
from dataclasses import dataclass

from aislerank.retrieval.subjects import Subject, subject_for

# The canonical phrase, its title evidence and the corresponding search shortcut.
FAMILIES = {
    "coffee maker": (
        r"coffee\s*(?:makers?|machines?)|espresso machine",
        {
            "coffee filter": (r"filters?|filtering|papers?|cloth", "咖啡滤纸"),
            "coffee replacement": (
                r"straws?|reusable (?:mesh )?cups?|compatible|pitchers?|frothing|replacements?|carafes?|parts?|reservoirs?|pods?|gaskets?|baskets?|descaler|cleaner|lids?|pump|valve|capsules?|seals?|tanks?|holders?|brush|mugs?|trays?|switch|accessories|repair|tubing|adapter|covers?",
                "咖啡机配件",
            ),
        },
    ),
    "guitar": (
        r"guitars?",
        {
            "guitar strings": (r"strings?", "吉他弦"),
            "guitar fretwire": (r"fret\s*wires?|frets?", "吉他品丝"),
            "guitar stand": (r"stands?|hangers?", "吉他支架"),
            "guitar accessory": (
                r"transmitters?|receivers?|wireless guitar system|systems?|preamps?|effects?|strings? sets?|gifts?|mugs?|trainers?|charts?|posters?|lifters?|rests?|stools?|cards?|socks?|necklaces?|straps?|picks?|cases?|bags?|cables?|capos?|tuners?|pedals?|amps?|amplifiers?|parts?|accessories|pickups?|bridges?|nuts?|saddles?|knobs?|pickguards?|patch|lessons?|books?|neck|repair|tools?|slides?|holders?|stickers?|strings? winder",
                "吉他配件",
            ),
        },
    ),
    "microphone": (
        r"microphones?|mics?",
        {
            "microphone stand": (r"stands?|arms?|mounts?|tripod|holders?|brackets?", "麦克风支架"),
            "microphone cable": (r"cables?|cords?", "麦克风线"),
            "microphone accessory": (
                r"toys?|props?|clips?|windscreens?|cases?|adapters?|covers?|filters?|shockmount|accessories|foams?|sleeves?",
                "麦克风配件",
            ),
        },
    ),
    "cleanser": (r"cleansers?|face wash|facial wash", {}),
}
BRANDS = (
    "yamaha",
    "fender",
    "gibson",
    "takamine",
    "shure",
    "sony",
    "philips",
    "keurig",
    "cuisinart",
    "fifine",
    "diguo",
    "osea",
)
SHORTCUTS = {
    "coffee maker": "咖啡机",
    "guitar": "吉他",
    "microphone": "麦克风",
    "cleanser": "洗面奶",
}
OPTIONS = (
    list(SHORTCUTS.values())
    + [label for _, edges in FAMILIES.values() for _, label in edges.values()]
    + ["无线麦克风", "木吉他", "电吉他", "冰箱滤芯", "洗发水", "假发"]
)


@dataclass(frozen=True)
class Target:
    family: str = ""
    accessory: str = ""
    brand: str = ""
    model: str = ""
    subject: Subject | None = None


def match(pattern, text):
    return re.search(r"\b(?:" + pattern + r")\b", text, re.I)


def classify(q):
    brand = next((b for b in BRANDS if match(b, q)), "")
    code = match(r"[a-z]{1,6}-?\d{2,6}[a-z0-9-]*", q)
    model = code[0] if code else ""
    if match("wound wash", q):
        return Target("wound wash", "", brand, model)
    q = re.sub(r"coffee makers? (?:paper )?filters?", "coffee filter", q)
    for family, (_, edges) in FAMILIES.items():
        for key in edges:
            if match(re.escape(key) + r"s?", q):
                return Target(family, key, brand, model)
        if (
            family == "guitar"
            and match(r"guitars?", q)
            and match("picks?|straps?|bags?|cases?|amps?|capos?|tuners?|pedals?", q)
        ):
            return Target(family, "guitar accessory", brand, model)
        if match(family + r"s?", q):
            return Target(family, "", brand, model)
    return Target(brand=brand, model=model, subject=subject_for(q))


def relation(target, title):
    """Return eligibility and a possible alternative backed by the title."""
    text = title.casefold()
    if (
        target.brand
        and not match(target.brand, text)
        or target.model
        and not match(re.escape(target.model), text)
    ):
        return False, ""
    family = target.family
    if target.subject:
        return target.subject.accepts(title, target.brand), ""
    if not family:
        return True, ""
    if family == "wound wash":
        return bool(match("wound", text) and match("wash|cleanser|cleaner", text)), ""
    if family == "cleanser" and match(
        "demodex|eyelids?|lens|lashes|pet|wound|injury|brush|shampoo|denture|jewelry|device|tool|scalp|floor|toilet",
        text,
    ):
        return False, ""
    pattern, edges = FAMILIES[family]
    head = re.split(r"\b(?:with|includes|including)\b", text, maxsplit=1)[0]
    if not match(pattern, text) and not (
        family == "coffee maker" and match("coffee", text) and match("filters?", text)
    ):
        return False, ""
    for key, (evidence, label) in edges.items():
        if (
            key == "guitar strings"
            and match(r"(?:[4-9]|12)[ -]string(?:s)? (?:acoustic |electric )?guitar", head)
            and not match(r"guitar strings?|strings? (?:set|for)|gauge", head)
        ):
            continue
        if match(evidence, head):
            return target.accessory == key or target.accessory.endswith(
                "accessory"
            ) or target.accessory == "coffee replacement", label
    return not target.accessory and bool(match(pattern, head)), ""


def complete(prefix, counts, limit):
    q = prefix.strip().casefold()
    choices = [name for name in OPTIONS if name.startswith(q)]
    if q and q.isascii():
        choices = [
            s
            for s in [*FAMILIES, *[k for _, edges in FAMILIES.values() for k in edges]]
            if s.startswith(q)
        ]
    return sorted(choices, key=lambda name: -counts.get(name, 0))[:limit]
