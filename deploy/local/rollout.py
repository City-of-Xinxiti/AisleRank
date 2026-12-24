"""Local release operator. Audit decisions and atomically replace gateway policy."""

import argparse
import hashlib
import hmac
import json
import time
from pathlib import Path
from uuid import uuid4

from sqlalchemy import text
from verify import KEY, ROOT, send

from aislerank.data.shared import connect
from aislerank.services.rollout import eligible, evaluate

STATE = ROOT / ".tools/rank-local"


def search(name, q):
    start = time.perf_counter()
    result = (
        send(
            8011 if name == "base" else 8013,
            "sim-release",
            "products/search",
            params={"q": q, "top_k": 10},
            shadow="1",
        )
        .raise_for_status()
        .json()
    )
    return result, (time.perf_counter() - start) * 1000


def decision(args):
    if args.command == "rollback":
        return "rollout.json", dict(percent=0)
    if args.command == "stage":
        report = json.loads(args.report.read_text())
        model = args.report.with_name("weights.json").resolve()
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        if (
            report["origin"] != "live"
            or report["sha256"] != digest
            or not report["pair_accuracy"] > 0.5
        ):
            raise ValueError("Live model gate failed")
        return "candidate.json", dict(model=str(model), sha256=digest, run_id=report["run_id"])
    from aislerank.evaluation.blind import verify

    pool = json.loads(args.labels.read_text(encoding="utf8"))
    report = evaluate(verify(pool) if args.command == "promote" else pool, search)
    if args.command == "evaluate" or not eligible(report):
        return None, report
    snapshot = report["candidate"]["snapshot"]
    signature = hmac.digest(KEY, f"rollout:{args.percent}:{snapshot}".encode(), "sha256").hex()
    return "rollout.json", dict(
        percent=args.percent, snapshot=snapshot, signature=signature, report=report
    )


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("rollback")
    sub.add_parser("stage").add_argument("report", type=Path)
    for action in ["evaluate", "promote"]:
        cmd = sub.add_parser(action)
        cmd.add_argument("labels", type=Path)
        if action == "promote":
            cmd.add_argument("percent", type=int, choices=[1, 5, 10, 25, 50, 100])
    args = parser.parse_args()
    target, payload = decision(args)
    print(json.dumps({k: v for k, v in payload.items() if k != "signature"}, indent=2))
    engine = connect(
        "postgresql://rank:"
        + (STATE / "pg.secret").read_text().strip()
        + "@127.0.0.1:15432/postgres"
    )
    with engine.begin() as db:
        db.execute(text("select pg_advisory_xact_lock(50715)"))
        db.execute(
            text("insert into rank_audit(action,details) values(:action,cast(:data as jsonb))"),
            dict(
                action=args.command if target or args.command == "evaluate" else "rejected",
                data=json.dumps({k: v for k, v in payload.items() if k != "signature"}),
            ),
        )
        if target:
            tmp = STATE / f"{uuid4()}.tmp"
            tmp.write_text(json.dumps(payload))
            tmp.replace(STATE / target)
    if not target and args.command == "promote":
        raise SystemExit("Release gate failed")


if __name__ == "__main__":
    main()
