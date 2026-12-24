"""Apply source-keyed JSONL changes to immutable SQLite replicas."""

import argparse
import hashlib
import json
import re
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from aislerank.data.index import VERSION, insert_product
from aislerank.schemas.catalog import Product


def remove(db, key):
    body = db.execute("select body from payload where id=?", (key,)).fetchone()[0]
    p = Product.model_validate_json(body)
    db.execute(
        "insert into words(words,rowid,title,details) values('delete',?,?,?)",
        (key, p.title, " ".join([*p.features, *p.description])[:1800]),
    )
    for table in ("links", "payload", "docs"):
        db.execute(f"delete from {table} where id=?", (key,))
    return p


def apply(db, changes):
    version, base, n = db.execute("select * from manifest").fetchone()
    if version != VERSION:
        raise ValueError("Index version mismatch")
    db.execute("create unique index if not exists source_key on docs(source,line)")
    digest = hashlib.sha256(base.encode())
    touched = set()
    count = 0
    for event in changes:
        count += 1
        if event["base"] != base:
            raise ValueError("Stale change batch")
        source, line = event["dataset"], event["record_id"]
        row = db.execute("select id from docs where source=? and line=?", (source, line)).fetchone()
        digest.update(json.dumps(event, sort_keys=True).encode())
        if row:
            touched.add(remove(db, row[0]).product_id)
        if event["op"] == "delete":
            if not row:
                raise ValueError("Unknown record")
            if row[0] != n:
                insert_product(db, row[0], remove(db, n))
            n -= 1
        elif event["op"] == "upsert":
            p = Product.model_validate(event["product"])
            if (p.source.dataset, p.source.record_id) != (source, line) or p.ad_id or p.campaign_id:
                raise ValueError("Record identity mismatch")
            if not row:
                n += 1
            insert_product(db, row[0] if row else n, p)
        else:
            raise ValueError("Unknown operation")
    if count == 0:
        raise ValueError("Empty change batch")
    if n < 1:
        raise ValueError("Empty catalog")
    for parent in touched:
        if not db.execute("select 1 from docs where parent=?", (parent,)).fetchone():
            db.execute("delete from neighbors where seed=? or item=?", (parent, parent))
    key = digest.hexdigest()[:20]
    db.execute("update manifest set catalog=?,records=?", (key, n))
    db.execute("insert into words(words) values('integrity-check')")
    if db.execute("select count(*),max(id) from docs join payload using(id)").fetchone() != (n, n):
        raise ValueError("Incomplete replica")
    return key


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pin(root, replica, release="active"):
    manifest = json.loads((root / f"{release}.json").read_text())
    if (
        not re.fullmatch("[a-f0-9]{20}", manifest["catalog"])
        or not 0 <= replica < manifest["copies"]
    ):
        raise ValueError("Invalid replica")
    return root / manifest["catalog"] / f"{replica}.db"


def artifacts(index, key, base, matching_root, vector_root, encoder_root, tower_path):
    files = []
    if matching_root:
        from aislerank.retrieval.matching import build

        build(index, matching_root)
        files.extend([matching_root / (key + ".json"), matching_root / "weights.pt"])
        files.extend(
            matching_root / "blocks" / name
            for name, _ in json.loads(files[0].read_text())["blocks"]
        )
    if vector_root:
        from aislerank.data import vector_build, vector_index

        previous = vector_root / base.parent.name if base else None
        for name in ("bge-small-en-v1.5", "multilingual"):
            folder = encoder_root / name
            vector_build.build(index, folder, vector_root, previous, base, cpu=True)
            vector_index.build(index, vector_root, folder)
            shard_root = vector_root / key / name
            files.extend(
                shard_root / f
                for f in json.loads((shard_root / "manifest.json").read_text())["shards"]
            )
            files.extend(
                vector_root / key / name / f
                for f in ["validation.json", "ivf.faiss", "manifest.json"]
            )
        if tower_path:
            from aislerank.data.title_channels import build

            build(index, vector_root, tower_path)
            files.extend(p for p in (vector_root / key).iterdir() if p.is_file())
    return {str(p.resolve()): checksum(p) for p in files}


def activate(root, manifest):
    for path, digest in manifest.get("files", {}).items():
        if checksum(Path(path)) != digest:
            raise ValueError("Channel checksum mismatch")
    for i in range(manifest["copies"]):
        path = root / manifest["catalog"] / f"{i}.db"
        if checksum(path) != manifest["digest"]:
            raise ValueError("Replica checksum mismatch")
    active = root / "active.json"
    for name, data in ([("previous", active.read_bytes())] if active.exists() else []) + [
        ("active", json.dumps(manifest).encode())
    ]:
        tmp = root / f".{uuid4().hex}"
        tmp.write_bytes(data)
        tmp.replace(root / f"{name}.json")


def publish(
    root,
    base=None,
    changes=None,
    copies=2,
    rollback=False,
    matching_root=None,
    vector_root=None,
    encoder_root=Path("data/raw"),
    tower_path=None,
):
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if rollback:
            manifest = json.loads((root / "previous.json").read_text())
            activate(root, manifest)
            return manifest
        if not 1 <= copies <= 16:
            raise ValueError("Invalid replica count")
        active = {}
        if (root / "active.json").exists():
            if base or not changes:
                raise ValueError("Provide a change batch for this release")
            active = json.loads((root / "active.json").read_text())
            for field, value in (
                ("vector_root", vector_root),
                ("matching_root", matching_root),
                ("tower_path", tower_path),
            ):
                if active.get(field) and (not value or active[field] != str(value.resolve())):
                    raise ValueError(f"Missing release dependency {field}")
            base = pin(root, 0)
            if checksum(base) != active["digest"] or any(
                checksum(Path(f)) != d for f, d in active.get("files", {}).items()
            ):
                raise ValueError("Release input checksum mismatch")
        if not base:
            raise ValueError("Initial index required")
        folder = root / uuid4().hex
        folder.mkdir()
        try:
            first = folder / "0.db"
            shutil.copyfile(base, first)
            with closing(sqlite3.connect(first)) as db, db:
                if changes:
                    with changes.open() as rows:
                        key = apply(db, (json.loads(line) for line in rows if line.strip()))
                else:
                    key = db.execute("select catalog from manifest").fetchone()[0]
                if not re.fullmatch("[a-f0-9]{20}", key) or db.execute(
                    "pragma quick_check"
                ).fetchone() != ("ok",):
                    raise ValueError("Invalid snapshot")
            for i in range(1, copies):
                shutil.copyfile(first, folder / f"{i}.db")
            manifest = dict(catalog=key, copies=copies, digest=checksum(first))
            if vector_root or matching_root:
                manifest["files"] = artifacts(
                    first,
                    key,
                    base if changes and active.get("vector_root") else None,
                    matching_root,
                    vector_root,
                    encoder_root,
                    tower_path,
                )
                for field, value in (
                    ("vector_root", vector_root),
                    ("matching_root", matching_root),
                    ("tower_path", tower_path),
                ):
                    if value:
                        manifest[field] = str(value.resolve())
            if not (root / key).exists():
                folder.rename(root / key)
            activate(root, manifest)
            return manifest
        finally:
            if folder.exists():
                shutil.rmtree(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--changes", type=Path)
    parser.add_argument("--copies", type=int, default=2)
    parser.add_argument("--matching-root", type=Path)
    parser.add_argument("--vector-root", type=Path)
    parser.add_argument("--encoder-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--tower-path", type=Path)
    parser.add_argument("--rollback", action="store_true")
    print(json.dumps(publish(**vars(parser.parse_args()))))


def current(app):
    """Pin each request to one validated snapshot while replicas switch."""
    from aislerank.services.products import ProductService

    settings = app.state.settings
    service = app.state.service
    if not settings.replica_root:
        return service
    try:
        path = pin(settings.replica_root, settings.replica_number)
        if service.settings.index_path == path and service.ready:
            return service
        with app.state.release_lock:
            path = pin(settings.replica_root, settings.replica_number)
            service = app.state.service
            if service.settings.index_path != path or not service.ready:
                candidate = ProductService(
                    settings.model_copy(update={"index_path": path}), feedback=service.feedback
                )
                for name in ("stage_timer", "channel_counts"):
                    if hasattr(service, name):
                        setattr(candidate, name, getattr(service, name))
                candidate._ensure_loaded()
                if candidate._catalog_id != path.parent.name:
                    raise ValueError("Replica mismatch")
                app.state.service = candidate
            return app.state.service
    except Exception:
        if not service.ready:
            raise
        import logging

        logging.getLogger("aislerank").exception("Replica activation failed")
        return service
