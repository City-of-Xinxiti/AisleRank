"""Build a point-in-time snapshot from PostgreSQL and track pairwise training."""

import argparse
import json
import time
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from sqlalchemy import text

from aislerank.config import Settings
from aislerank.data.shared import connect
from aislerank.ranking.feedback import train
from aislerank.recommendation.recommender import Feedback


def snapshot(engine, db, catalog, origin, cutoff):
    digest = sha256()
    query = text("""select id, visitor,item,kind,ts,request,position,received,experiment,source,line,vector
    from rank_activity where origin=:origin and catalog=:catalog and vector is not null
    and received<=:cutoff and ts<=:cutoff order by ts,id""")
    with engine.connect() as connection, db:
        rows = connection.execution_options(yield_per=1000).execute(
            query, dict(catalog=catalog, origin=origin, cutoff=cutoff)
        )
        for row in rows:
            digest.update(json.dumps(list(row), separators=(",", ":")).encode())
            db.execute("insert into events values(?,?,?,?,?,?,?)", tuple(row[:7]))
            db.execute(
                "insert into event_context values(?,?,?)", (row.id, row.received, row.experiment)
            )
            db.execute(
                "insert into search_features values(?,?,?,?,?)",
                (row.id, catalog, row.source, row.line, json.dumps(row.vector)),
            )
    return digest.hexdigest()


def run(engine, root, catalog, origin):
    import mlflow

    root = root.resolve()
    folder = root / uuid4().hex
    folder.mkdir(parents=True)
    model = folder / "weights.json"
    cutoff = int(time.time())
    with closing(Feedback(":memory:").connect()) as db:
        digest = snapshot(engine, db, catalog, origin, cutoff)
        report = train(db, catalog, model, cutoff + (1801 if origin == "synthetic" else 0))
    report.update(origin=origin, cutoff=cutoff, dataset_sha256=digest)
    mlflow.set_tracking_uri("sqlite:///" + (root / "runs.db").as_posix())
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name("rank-feedback")
    eid = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(
            "rank-feedback", artifact_location=(root / "artifacts").as_uri()
        )
    )
    with mlflow.start_run(experiment_id=eid, run_name=origin) as active:
        report["run_id"] = active.info.run_id
        mlflow.log_params({k: report[k] for k in ("catalog", "dataset_sha256", "origin", "cutoff")})
        mlflow.log_metrics(
            {
                k: report[k]
                for k in ("requests", "pairs", "pair_accuracy", "validation_pairs")
                if k in report
            }
        )
        if model.exists():
            report["sha256"] = sha256(model.read_bytes()).hexdigest()
            mlflow.log_artifact(str(model), "model")
            name = "rank-feedback-" + origin
            if not client.search_registered_models(filter_string=f"name = '{name}'"):
                client.create_registered_model(name)
            version = client.create_model_version(
                name,
                mlflow.get_artifact_uri("model"),
                run_id=active.info.run_id,
                tags={"sha256": report["sha256"], "catalog": catalog, "origin": origin},
            )
            report["model_version"] = version.version
        path = folder / "report.json"
        path.write_text(json.dumps(report, indent=2))
        mlflow.log_artifact(str(path))
        print(path, report["requests"], report.get("pair_accuracy"))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--origin", choices=("live", "synthetic"), default="live")
    args = parser.parse_args()
    run(connect(Settings().postgres_dsn), **vars(args))
