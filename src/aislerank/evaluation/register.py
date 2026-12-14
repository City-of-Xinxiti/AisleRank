"""Log local reports and register the fitted LambdaMART artifact."""

import hashlib
import json
from pathlib import Path

import mlflow


def flatten(d, prefix=""):
    for key, value in d.items():
        if isinstance(value, dict):
            yield from flatten(value, prefix + key + ".")
        elif isinstance(value, (float, int)):
            yield prefix + key, value


def run():
    root = Path("data/processed").resolve()
    mlflow.set_tracking_uri("sqlite:///" + (root / "runs.db").as_posix())
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name("aislerank")
    eid = (
        exp.experiment_id
        if exp
        else client.create_experiment("aislerank", artifact_location=(root / "artifacts").as_uri())
    )
    with mlflow.start_run(experiment_id=eid, run_name="local-benchmarks") as active:
        for reference in sorted(Path("AisleRank/experiments").glob("*.json")):
            file = root / reference.name
            if reference.stem == "search":
                file = root / "esci/report.json"
            elif reference.stem in {"sampling", "neural", "ablation", "channels"}:
                file = root / "esci" / reference.name
            elif reference.stem == "recommend":
                file = root / "search_sample" / reference.name
            elif reference.stem == "inputs":
                file = reference
            if not file.exists():
                continue
            mlflow.log_artifact(str(file), "reports")
            mlflow.log_metrics(
                dict(flatten(json.loads(file.read_text(encoding="utf8")), reference.stem + "."))
            )
        for report in sorted((root / "v4").glob("*.json")):
            mlflow.log_artifact(str(report), "v4")
        model = root / "esci/ranker.txt"
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        mlflow.log_param("ranker_sha256", digest)
        mlflow.log_artifact(str(model), "ranker")
        name = "aisle-lambdamart"
        if not client.search_registered_models(filter_string=f"name = '{name}'"):
            client.create_registered_model(name)
        version = client.create_model_version(
            name, mlflow.get_artifact_uri("ranker"), run_id=active.info.run_id
        )
        print(name, version.version, digest)


if __name__ == "__main__":
    run()
