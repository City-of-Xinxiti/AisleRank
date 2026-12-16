"""Identify the item being sold in titles that also name compatible products."""

import re
from dataclasses import dataclass


def words(pattern):
    return re.compile(r"\b(?:" + pattern + r")\b", re.I)


NAMES = {
    "refrigerator": words(r"refrigerators?|fridges?"),
    "washer": words(r"washers?|washing machines?"),
    "oven": words(r"ovens?"),
    "headphones": words(r"headphones?|earbuds?|headsets?|earphones?"),
}
COMMON_PARTS = (
    r"parts?|accessories|accessory|replacements?|replaces?|repair|kits?|covers?|stands?|holders?|"
    r"filters?|racks?|trays?|sensors?|switch(?:es)?|boards?|bulbs?|handles?|knobs?|"
    r"hinges?|gaskets?|seals?|brackets?|motors?|valves?|fans?|timers?|thermostats?|"
    r"belts?|screws?|springs?|latches|latch|locks?|shelves|shelf|liners?|mats?|"
    r"lamps?|lights?|adapters?|clips?|clamps?|capacitors?|modules?|thermistors?|"
    r"protectors?|straps?|alarms?|decals?|toys?|rod|boot|drive block|OEM parts?"
)
PARTS = {
    "refrigerator": words(
        COMMON_PARTS + r"|bins?|drawers?|organizers?|magnets?|containers?|dispenser|"
        r"compressors?|relays?|starters?|ice makers?|thermometers?|hoses?|coils?|"
        r"defrost heaters?|crisper|deodorizers?|cleaners?|bags?|boxes|storage|cartridges?|keys?|"
        r"drip|pickles|start device|evaporators?"
    ),
    "washer": words(
        COMMON_PARTS + r"|pumps?|drains?|hoses?|couplers?|suspension|bearings?|"
        r"agitators?|connectors?|inlets?|pulsators?|cleaners?|bags?|bases?|"
        r"pads?|props?|doll(?:y|ies)|wheels?|hat|cap|pressure|power washer|grommets?|"
        r"strikers?|strike|rubber|felt|clutch|nylon|back washer|nuts?|guitar|potentiometer"
    ),
    "oven": words(
        COMMON_PARTS + r"|elements?|ignit(?:er|or)s?|fuses?|probes?|protectors?|"
        r"burners?|pans?|mitts?|gloves?|shields?|gap|thermometers?|cleaners?|sockets?|"
        r"drawer|glide|trim|nuts?|receptacles?|blades?|lmp|regulators?|relays?|overlay"
    ),
    "headphones": words(
        r"ear[ -]?pads?|pads?|cushions?|replacement|ear tips?|adapters?|cases?|"
        r"stands?|cables?|holders?|hangers?|pouches?|covers?|splitters?|amplifiers?|"
        r"amps?|accessories|accessory|hooks?|chargers?|transmitters?|receivers?|"
        r"windscreens?|cleaning|cleaners?|windshields?|pop filters?|lavalier|prints?|posters?"
    ),
}
CONTEXT = words(r"for|with|includes?|including|fits?|compatible|bundle")
OTHER_AUDIO = words(
    r"pianos?|keyboards?|guitars?|drums?|interfaces?|mixers?|microphones?|"
    r"recorders?|turntables?|controllers?|speakers?"
)
HEADPHONE_MIC = words(
    r"(?:neckband|headsets?|headphones?) (?:boom )?(?:mic|microphone)|external microphone"
)
FEATURES = {
    "refrigerator": words(
        r"compact|mini|portable|beverage|wine|french door|double door|side by side|cu\.? ?ft|cubic feet|frost free"
    ),
    "washer": words(
        r"portable|automatic|mini|twin tub|cu\.? ?ft|front load|top load|compact|cycles?"
    ),
    "oven": words(
        r"convection|rotisserie|built[ -]in|wall ovens?|toaster ovens?|cu\.? ?ft|countertop|microwave|electric ovens?|gas ovens?"
    ),
}


@dataclass(frozen=True)
class Subject:
    name: str
    part: str = ""
    microwave: bool = False

    def accepts(self, title, brand):
        noun = NAMES[self.name].search(title)
        if not noun:
            return False
        head = CONTEXT.split(title, maxsplit=1)[0]
        if self.name == "headphones" and OTHER_AUDIO.search(title, 0, noun.start()):
            return False
        if self.part:
            if self.part in {"part", "accessory", "accessories"}:
                return bool(PARTS[self.name].search(head))
            return bool(re.search(r"\b" + re.escape(self.part) + r"s?\b", head, re.I))
        if noun.start() >= len(head) or PARTS[self.name].search(head):
            return False
        if self.name == "headphones":
            if HEADPHONE_MIC.search(head):
                return False
            if brand and not re.search(r"\b" + re.escape(brand) + r"\b", head, re.I):
                return False
        if self.name == "oven" and self.microwave != ("microwave" in head.casefold()):
            return False
        if self.name in FEATURES and not self.has_features(head):
            # A bare product name can end the main phrase, as in "GE Refrigerator".
            prefix = head[: noun.start()].strip()
            return (
                not head[noun.end() :].strip(" ,.-")
                and (not prefix or prefix.isalpha())
                and not re.match(r"for\b", title[len(head) :], re.I)
            )
        return True

    def has_features(self, title):
        return not self.part and self.name in FEATURES and bool(FEATURES[self.name].search(title))


def subject_for(query):
    for name, pattern in NAMES.items():
        if pattern.search(query):
            part = PARTS[name].search(re.split(r"\bwith\b", query, maxsplit=1, flags=re.I)[0])
            keyword = part[0].lower() if part else ""
            if keyword.endswith("s") and not keyword.endswith("ies"):
                keyword = keyword[:-1]
            return Subject(name, keyword, "microwave" in query.casefold())
    return None
