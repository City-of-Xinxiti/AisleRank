"""Prepare the portable Windows runtime in the workspace tools directory."""

import hashlib
import os
import subprocess
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[3] / ".tools"
STATE = TOOLS / "rank-local"
PTHREADS = "pthreads4w-code-07053a521b0a9deb6db2a649cde1f828f2eb1f4f"
ARCHIVES = [
    (
        "redis.zip",
        "https://github.com/redis-windows/redis-windows/releases/download/8.12.2/Redis-8.12.2-Windows-x64-msys2.zip",
        "885bbe7c561448d65b7330a74b173a215a9003ef6299eaf765d6e0f9f775c16a",
        "Redis-8.12.2-Windows-x64-msys2/redis-server.exe",
    ),
    (
        "../es.zip",
        "https://artifacts.elastic.co/downloads/elasticsearch/elasticsearch-8.17.3-windows-x86_64.zip",
        "534a4830e5f3aebf7ba642097be17e2fa196f774a53e4a11de8451d5d53dc5f4",
        "../elasticsearch-8.17.3/bin/elasticsearch.bat",
    ),
    (
        "pg.zip",
        "https://get.enterprisedb.com/postgresql/postgresql-16.8-1-windows-x64-binaries.zip",
        "46903bb56bb0a40a81768703fa7420f0690095685da040bed2c584b900a1124c",
        "pgsql/bin/postgres.exe",
    ),
    (
        "kafka-mirror.tgz",
        "https://mirrors.huaweicloud.com/apache/kafka/3.9.0/kafka_2.13-3.9.0.tgz",
        "abc44402ddf103e38f19b0e4b44e65da9a831ba9e58fd7725041b1aa168ee8d1",
        "kafka_2.13-3.9.0/libs",
    ),
    (
        "flink.tgz",
        "https://files.pythonhosted.org/packages/2e/c6/f48636542629175e677e32c1826abd038140f9987fea7f0322c9cc2e4868/apache-flink-libraries-1.20.1.tar.gz",
        "be28293619b1d7b04c970b947133ae8d0ca86681f23694be063b3659ea69bb79",
        "apache-flink-libraries-1.20.1/deps/lib",
    ),
    (
        "flink-kafka.jar",
        "https://repo.maven.apache.org/maven2/org/apache/flink/flink-sql-connector-kafka/3.3.0-1.20/flink-sql-connector-kafka-3.3.0-1.20.jar",
        "1086f3eee73d727e234860fcd03adafc0d76f2fc70a25d39c36427693fff749d",
        "flink-kafka.jar",
    ),
    (
        "triton.zip",
        "https://github.com/triton-inference-server/server/releases/download/v2.53.0/tritonserver2.53.1-win.zip",
        "bd45b2e439e616a0fa63654297d8cf05751a7d10df3a946ba49c22c1911f6af0",
        "tritonserver/bin/tritonserver.exe",
    ),
    (
        "pthreads.zip",
        "https://downloads.sourceforge.net/project/pthreads4w/pthreads4w-code-v3.0.0.zip",
        "b81136effb7185c77601fe2e0e6ac19bd996912e4814cebdd3010b0fac9e259b",
        PTHREADS,
    ),
    (
        "b64.tgz",
        "https://codeload.github.com/libb64/libb64/tar.gz/refs/tags/v2.0.0.1",
        "ce8e578a953a591bd4a6f157eec310b9a4c2e6f10ade2fdda6ae6bafaf798b98",
        "libb64-2.0.0.1",
    ),
]


def run(*args):
    subprocess.run(args, check=True)


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    os.chdir(STATE)
    for name, url, digest, target in ARCHIVES:
        path = Path(name)
        archive = path if path.exists() else path.with_suffix(".part")
        if archive != path:
            run("curl.exe", "-fsSL", "--retry", "2", "-o", archive, url)
        with archive.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {name}")
        if archive != path:
            archive.rename(path)
        if not Path(target).exists():
            args = ["pgsql/bin", "pgsql/share", "pgsql/lib"] if name == "pg.zip" else []
            run("tar.exe", "-xf", path, "-C", path.parent, *args)
    python = Path("feast-env/Scripts/python.exe")
    if not python.exists():
        run("uv", "venv", "feast-env", "--python", "3.12")
    run(
        "uv",
        "pip",
        "install",
        "--system-certs",
        "--python",
        python,
        "feast[redis]==0.49.0",
        "protobuf==5.29.5",
        "uvicorn[standard]",
        "confluent-kafka",
        "psutil",
        "jdk4py==17.0.9.2",
        "ziglang==0.13.0",
    )
    if not Path("ort/onnxruntime/capi/onnxruntime.dll").exists():
        run(
            "uv",
            "pip",
            "install",
            "--system-certs",
            "--python",
            python,
            "--target",
            "ort",
            "--no-deps",
            "onnxruntime==1.20.1",
        )
    cc = [
        "feast-env/Lib/site-packages/ziglang/zig.exe",
        "cc",
        "-target",
        "x86_64-windows-gnu",
        "-O2",
        "-shared",
    ]
    if not Path("b64.dll").exists():
        run(
            *cc,
            "-DHAVE_SIZE_T",
            "-include",
            "stddef.h",
            "-I",
            "libb64-2.0.0.1/include",
            "libb64-2.0.0.1/src/cdecode.c",
            "-o",
            "b64.dll",
        )
    if not Path("pthreadVC3.dll").exists():
        run(
            *cc,
            "-I",
            PTHREADS,
            "-include",
            "stdint.h",
            "-DPTW32_BUILD_INLINED",
            "-D__CLEANUP_C",
            "-DHAVE_CONFIG_H",
            PTHREADS + "/pthread.c",
            "-o",
            "pthreadVC3.dll",
            "-lws2_32",
        )


if __name__ == "__main__":
    main()
