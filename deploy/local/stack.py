"""Windows single-node services. Run with the local Feast environment."""

import argparse
import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import psutil

DEPLOY = Path(__file__).resolve().parents[1]
ROOT = DEPLOY.parents[1]
STATE = ROOT / ".tools/rank-local"
ES = ROOT / ".tools/elasticsearch-8.17.3"
PG = STATE / "pgsql/bin"
KAFKA = STATE / "kafka_2.13-3.9.0"
JAVA = STATE / "feast-env/Lib/site-packages/jdk4py/java-runtime/bin/java.exe"
TRITON = STATE / "tritonserver"
PORTS = dict(
    redis=6379,
    elastic=19200,
    postgres=15432,
    kafka=9092,
    flink=8081,
    feast=6566,
    triton=8100,
    stream=0,
    outbox=0,
    rank=8011,
    replica=8012,
    candidate=8013,
    gateway=8095,
    frontend=5185,
)


def listening(port):
    with socket.socket() as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def start(name):
    env = dict(os.environ, FEAST_USAGE="False", PYTHONUTF8="1")
    if name in {"rank", "replica", "candidate", "gateway", "outbox", "stream"}:
        secret = STATE / "gateway.secret"
        if not secret.exists():
            with secret.open("x") as file:
                file.write(secrets.token_hex(32))
        python = ROOT / ".venv/Scripts/python.exe"
        env.update(
            RANK_POSTGRES_DSN="postgresql://rank:"
            + Path("pg.secret").read_text().strip()
            + "@127.0.0.1:15432/postgres",
            RANK_ENGINE="indexed",
            RANK_INDEX_PATH=str(ROOT / "data/processed/v4/catalog-v2.db"),
            RANK_METRICS_ENABLED="true",
            RANK_PRELOAD_INDEX="true",
            RANK_GATEWAY_SECRET=secret.read_text(),
            RANK_REDIS_URL="redis://127.0.0.1:6379/1",
            KAFKA_BOOTSTRAP_SERVERS="127.0.0.1:9092",
            RANK_RELEASE="v5",
        )
        if name == "stream":
            cmd = [sys.executable, DEPLOY / "local/stream.py"]
        elif name == "outbox":
            subprocess.run([python, "-m", "aislerank.data.worker", "upgrade"], env=env, check=True)
            cmd = [python, "-m", "aislerank.data.worker", "run"]
        elif name == "gateway":
            env.update(
                GATEWAY_RANK_SECRET=secret.read_text(),
                GATEWAY_ADDR="127.0.0.1:8095",
                GATEWAY_RANK_URL="http://127.0.0.1:8011",
                GATEWAY_RANK_CANDIDATE="http://127.0.0.1:8013",
                GATEWAY_SEARCH_CONCURRENCY="32",
                GATEWAY_SEARCH_SHADOW="5",
                GATEWAY_ROLLOUT_FILE=str(STATE / "rollout.json"),
                GATEWAY_UPSTREAM_TIMEOUT="5s",
            )
            cmd = [STATE / "gateway-v5.exe"]
        else:
            if name == "candidate":
                model_hash = hashlib.sha256()
                for name_part in ("rank_query", "rank_cross"):
                    with (STATE / "models" / name_part / "1/model.onnx").open("rb") as model_file:
                        model_hash.update(hashlib.file_digest(model_file, "sha256").digest())
                env["RANK_TRITON_DIGEST"] = model_hash.hexdigest()[:12]
                manifest = STATE / "candidate.json"
                if manifest.is_file():
                    artifact = json.loads(manifest.read_text())
                    model = Path(artifact["model"])
                    if hashlib.sha256(model.read_bytes()).hexdigest() != artifact["sha256"]:
                        raise ValueError("Candidate checksum mismatch")
                    env["RANK_FEEDBACK_MODEL"] = str(model)
                env.update(
                    RANK_TRITON_URL="http://127.0.0.1:8100",
                    RANK_FEAST_URL="http://127.0.0.1:6566",
                    RANK_VECTOR_ROOT=str(ROOT / "data/processed/vectors"),
                    RANK_ENCODER_ROOT=str(ROOT / "data/raw"),
                    RANK_TOWER_PATH=str(ROOT / "data/processed/esci/towers.pt"),
                    RANK_ELASTIC_CANDIDATES="true",
                    RANK_ELASTIC_URL="http://127.0.0.1:19200",
                    RANK_SEMANTIC_TIMEOUT_MS="500",
                )
            cmd = [
                python,
                "-m",
                "uvicorn",
                "aislerank.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(PORTS[name]),
                "--no-access-log",
            ]
    elif name == "frontend":
        env["GATEWAY_PROXY_TARGET"] = "http://127.0.0.1:8095"
        cmd = [
            "node.exe",
            "node_modules/vite/bin/vite.js",
            "preview",
            "--host",
            "127.0.0.1",
            "--port",
            "5185",
            "--strictPort",
        ]
    elif name == "redis":
        cmd = [
            STATE / "Redis-8.12.2-Windows-x64-msys2/redis-server.exe",
            "--bind",
            "127.0.0.1",
            "--port",
            "6379",
            "--save",
            "",
            "--appendonly",
            "no",
        ]
    elif name == "elastic":
        env["ES_JAVA_OPTS"] = "-Xms512m -Xmx512m"
        cmd = [
            ES / "bin/elasticsearch.bat",
            "-Enetwork.host=127.0.0.1",
            "-Ediscovery.type=single-node",
            "-Expack.security.enabled=false",
            "-Ehttp.port=19200",
            "-Etransport.port=19300",
            "-Expack.ml.enabled=false",
        ]
    elif name == "postgres":
        if not Path("pgdata/PG_VERSION").exists():
            if not Path("pg.secret").exists():
                with Path("pg.secret").open("x") as f:
                    f.write(secrets.token_hex(32))
            subprocess.run(
                [
                    PG / "initdb.exe",
                    "-D",
                    "pgdata",
                    "-U",
                    "rank",
                    "-A",
                    "scram-sha-256",
                    "--pwfile=pg.secret",
                    "--locale=C",
                    "-E",
                    "UTF8",
                ],
                check=True,
            )
        cmd = [PG / "postgres.exe", "-D", "pgdata", "-h", "127.0.0.1", "-p", "15432"]
    elif name == "kafka":
        conf = (KAFKA / "config/kraft/server.properties").read_text()
        conf = conf.replace("localhost", "127.0.0.1").replace("://:", "://127.0.0.1:")
        Path("broker.properties").write_text(
            conf.replace("/tmp/kraft-combined-logs", "broker-data")
        )
        java = [
            JAVA,
            "-Xmx512m",
            "-Dkafka.logs.dir=.",
            "-Dlog4j.configuration=" + (KAFKA / "config/log4j.properties").as_uri(),
            "-cp",
            KAFKA / "libs/*",
        ]
        if not Path("broker-data/meta.properties").exists():
            subprocess.run(
                [
                    *java,
                    "kafka.tools.StorageTool",
                    "format",
                    "-t",
                    "A" + secrets.token_urlsafe(16)[1:],
                    "-c",
                    "broker.properties",
                ],
                check=True,
            )
        cmd = [*java, "kafka.Kafka", "broker.properties"]
    elif name == "flink":
        from confluent_kafka.admin import AdminClient, NewTopic

        admin = AdminClient({"bootstrap.servers": "127.0.0.1:9092"})
        existing = admin.list_topics(timeout=15).topics
        topics = [
            NewTopic(t, 1, 1) for t in ("aisle-feedback", "aisle-hourly") if t not in existing
        ]
        if topics:
            for result in admin.create_topics(topics).values():
                result.result(15)
        cp = "apache-flink-libraries-1.20.1/deps/lib/*;flink-kafka.jar;."
        subprocess.run(
            [
                ES / "jdk/bin/javac.exe",
                "--release",
                "17",
                "-cp",
                cp,
                "-d",
                ".",
                DEPLOY / "local/Hourly.java",
            ],
            check=True,
        )
        cmd = [
            JAVA,
            "-Xmx1g",
            "-XX:ActiveProcessorCount=2",
            "--add-opens=java.base/java.util=ALL-UNNAMED",
            "--add-opens=java.base/java.lang=ALL-UNNAMED",
            "-cp",
            cp,
            "Hourly",
            DEPLOY / "flink.sql",
        ]
    elif name == "feast":
        shutil.copyfile(DEPLOY / "local/feature_store.yaml", "feature_store.yaml")
        subprocess.run(
            [sys.executable, DEPLOY / "local/materialize.py", "--init"], check=True, env=env
        )
        cmd = [sys.executable, "-m", "feast.cli.cli", "serve", "-h", "127.0.0.1", "-p", "6566"]
    elif name == "triton":
        import ctypes

        ctypes.windll.kernel32.SetErrorMode(0x8001)
        model = Path("models/click")
        (model / "1").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DEPLOY / "config.pbtxt", model / "config.pbtxt")
        shutil.copyfile(ROOT / "data/processed/v4/click/1/model.onnx", model / "1/model.onnx")
        backend = STATE / "backends/onnxruntime"
        backend.mkdir(parents=True, exist_ok=True)
        shutil.copy(TRITON / "backends/onnxruntime/triton_onnxruntime.dll", backend)
        for dll in Path("ort/onnxruntime/capi").glob("*.dll"):
            shutil.copy(dll, backend)
        env["PATH"] = os.pathsep.join(
            map(
                str,
                [
                    STATE,
                    PG,
                    backend,
                    ROOT / "data/processed/gpu/Lib/site-packages/torch/lib",
                    env["PATH"],
                ],
            )
        )
        cmd = [
            TRITON / "bin/tritonserver.exe",
            "--model-repository=" + str(STATE / "models"),
            "--backend-directory=" + str(backend.parent),
            "--http-address=127.0.0.1",
            "--http-port=8100",
            "--allow-grpc=false",
            "--allow-metrics=false",
        ]
    with open(name + ".log", "ab") as log:
        proc = subprocess.Popen(
            cmd,
            env=env,
            cwd=ROOT / "frontend" if name == "frontend" else STATE,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    Path(name + ".pid").write_text(json.dumps([proc.pid, psutil.Process(proc.pid).create_time()]))
    print(name, proc.pid)


def managed(name):
    file = Path(name + ".pid")
    if file.exists():
        pid, created = json.loads(file.read_text())
        if psutil.pid_exists(pid):
            proc = psutil.Process(pid)
            if proc.create_time() == created:
                return proc


def main():
    os.chdir(STATE)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "stop", "status"))
    parser.add_argument("services", nargs="*")
    args = parser.parse_args()
    names = args.services or list(PORTS)
    for name in reversed(names) if args.action == "stop" else names:
        port = PORTS[name]
        proc = managed(name)
        if args.action == "stop" and proc:
            if name == "postgres":
                subprocess.run(
                    [PG / "pg_ctl.exe", "stop", "-D", "pgdata", "-m", "fast"], check=True
                )
            else:
                tree = [proc, *proc.children(recursive=True)]
                for item in reversed(tree):
                    if item.is_running():
                        item.terminate()
                psutil.wait_procs(tree, timeout=5)
        elif args.action == "start" and not proc:
            if port and listening(port):
                raise RuntimeError(f"{port} in use")
            start(name)
            deadline = time.monotonic() + 45
            while port and not listening(port):
                if not managed(name) or time.monotonic() > deadline:
                    raise RuntimeError(f"Check {STATE / (name + '.log')}")
                time.sleep(0.25)
        else:
            if not port:
                print(name, "running" if proc else "offline")
                continue
            print(name, port, "listening" if listening(port) else "offline", proc and proc.pid)


if __name__ == "__main__":
    main()
