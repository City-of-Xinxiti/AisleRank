"""Reproduce seven local stages in dependency order from the workspace root."""

import argparse
import subprocess
import sys
from pathlib import Path


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=range(1, 8))
    parser.add_argument("--gpu-python", default=sys.executable)
    args = parser.parse_args()
    root = Path("data/processed/v4")
    root.mkdir(exist_ok=True, parents=True)

    def run_module(name, *args):
        subprocess.run([sys.executable, "-m", "aislerank.evaluation." + name, *args], check=True)

    def train(name):
        subprocess.run([args.gpu_python, str(Path(__file__).with_name(name + ".py"))], check=True)

    for stage in [args.stage] if args.stage else range(1, 8):
        print(f"Stage {stage}", flush=True)
        if stage == 1:
            run_module("snapshot")
            run_module("chinese")
            subprocess.run([sys.executable, "AisleRank/deploy/rpc_check.py"], check=True)
        elif stage == 2:
            if not Path("data/processed/esci/features.parquet").exists():
                run_module("search")
            run_module("listwise")
            run_module("semantic")
        elif stage == 3:
            train("interests")
        elif stage == 4:
            from aislerank.evaluation import generative, multimodal, multitask

            if not (root / "image_sample/manifest.json").exists():
                subprocess.run(
                    [
                        sys.executable,
                        "scripts/extract-product-images.py",
                        "--per-category",
                        "16",
                        "--output",
                        str(root / "image_sample"),
                    ],
                    check=True,
                )
            multimodal.run(v4=True)
            generative.run(v4=True)
            multitask.run(3.0, "v4/weighted-")
            run_module("decision")
        elif stage == 5:
            import json

            import numpy as np

            from aislerank.evaluation.drills import replay

            (root / "windows.json").write_text(
                json.dumps(replay(np.random.default_rng(42)), indent=2)
            )
        elif stage == 6:
            train("shards")
            run_module("operations")
        elif stage == 7:
            run_module("drills")
            run_module("register")


if __name__ == "__main__":
    run()
