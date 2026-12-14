"""Hourly event-time features with a bounded lateness policy."""

from collections import Counter
from dataclasses import dataclass, field

HOUR = 3600
LATENESS = 600


@dataclass
class Windows:
    seen: set = field(default_factory=set)
    counts: Counter = field(default_factory=Counter)
    rejected: Counter = field(default_factory=Counter)

    def add(self, event):
        key = event["event_id"]
        if key in self.seen:
            self.rejected["duplicate"] += 1
            return
        self.seen.add(key)
        start = event["ts"] // HOUR * HOUR
        if event["received"] >= start + HOUR + LATENESS:
            self.rejected["late"] += 1
            return
        self.counts[event["user_id"], start, event["kind"]] += 1

    def snapshot(self, as_of):
        return {key: n for key, n in self.counts.items() if key[1] + HOUR + LATENESS <= as_of}
