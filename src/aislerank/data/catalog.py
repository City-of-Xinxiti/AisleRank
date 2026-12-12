"""A-01: implement data reading and cleaning here; never change source files."""

from pathlib import Path

from aislerank.schemas.catalog import Product


def load_catalog(path: Path) -> list[Product]:
    """TODO: map real fields, handle missing values, deduplicate IDs, retain provenance."""
    raise NotImplementedError("A-01: implement catalog loading and cleaning")
