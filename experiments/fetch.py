"""Fetch benchmark inputs into the workspace and verify file identities."""

import hashlib
import json
import subprocess
from pathlib import Path


def verify(path, spec):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"Source revision mismatch: {path}")


def main():
    for spec in json.loads(Path(__file__).with_name("inputs.json").read_text())["files"]:
        path = Path("data/raw") / spec["path"]
        if path.exists():
            verify(path, spec)
            continue
        path.parent.mkdir(exist_ok=True, parents=True)
        part = path.with_suffix(".part")
        cmd = ["curl", "-fsSL", "--retry", "2", "-o", str(part)]
        if spec["path"] == "criteo/attribution.tsv.gz":
            cmd.extend(["--range", f"0-{spec['size'] - 1}"])
        subprocess.run([*cmd, spec["url"]], check=True)
        verify(part, spec)
        part.replace(path)


if __name__ == "__main__":
    main()
