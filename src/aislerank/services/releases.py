"""Sticky experiment layers and versioned local release pointers."""

import json
import math
from hashlib import sha256
from pathlib import Path
from uuid import uuid4


def assignment(user, layer, allocations):
    if any(weight < 0 for weight in allocations.values()) or sum(allocations.values()) > 100:
        raise ValueError("Allocation exceeds layer capacity")
    bucket = int(sha256(f"{layer}:{user}".encode()).hexdigest()[:8], 16) % 100
    for name, weight in allocations.items():
        if bucket < weight:
            return name
        bucket -= weight
    return "hybrid"


def publish(root: Path, version, model, index, approval, quality, minimum):
    if not approval or not math.isfinite(quality) or quality < minimum:
        return False
    root.mkdir(exist_ok=True, parents=True)
    model = Path(model).resolve()
    manifest = dict(
        release=version,
        model=str(model),
        digest=sha256(model.read_bytes()).hexdigest(),
        index=index,
    )
    current = root / "active.json"
    tmp = root / f"{uuid4()}.tmp"
    if current.exists():
        (root / "previous.json").write_bytes(current.read_bytes())
    tmp.write_text(json.dumps(manifest))
    tmp.replace(current)
    return True


def rollback(root):
    previous = root / "previous.json"
    manifest = json.loads(previous.read_text())
    if sha256(Path(manifest["model"]).read_bytes()).hexdigest() != manifest["digest"]:
        raise ValueError("Model checksum mismatch")
    previous.replace(root / "active.json")
    return manifest
