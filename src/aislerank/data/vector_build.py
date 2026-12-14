"""Stream the two local BERT encoders into resumable, versioned vector shards."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(folder):
    h = hashlib.sha256(b"bert48-cuda-v1")
    for name in ["tokenizer.json", "onnx/model_quantized.onnx"]:
        with (folder / name).open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


class BertCUDA:
    """FP16 BERT inference with dequantized ONNX weights on CUDA."""

    def __init__(self, folder):
        import onnx
        import torch
        from tokenizers import Tokenizer

        self.cls = folder.name.startswith("bge-")
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_truncation(48)
        self.tok.enable_padding()
        m = onnx.load(folder / "onnx/model_quantized.onnx")
        raw = {a.name: onnx.numpy_helper.to_array(a) for a in m.graph.initializer}

        def matrix(key):
            return (
                (
                    torch.tensor(raw[key + "_quantized"], device="cuda", dtype=torch.float32)
                    - torch.tensor(raw[key + "_zero_point"], device="cuda").float()
                )
                * torch.tensor(raw[key + "_scale"], device="cuda")
            ).half()

        self.w = {
            k: torch.tensor(v, device="cuda").half()
            for k, v in raw.items()
            if k.endswith((".bias", ".weight"))
        }
        for name in ("word", "position", "token_type"):
            self.w[name] = matrix(f"embeddings.{name}_embeddings.weight")
        for n in m.graph.node:
            if n.op_type == "MatMulInteger":
                self.w[n.name.strip("/").rsplit("/", 1)[0].replace("/", ".")] = matrix(
                    n.input[1].removesuffix("_quantized")
                )
        self.layers = sum(k.endswith(".attention.self.query") for k in self.w)
        if self.layers != 12 or self.w["word"].shape[1] != 384:
            raise ValueError("Expected 12-layer 384-dimensional BERT")

    def encode(self, texts):
        import torch
        import torch.nn.functional as F

        batch = self.tok.encode_batch(texts)
        ids = torch.tensor([a.ids for a in batch], device="cuda")
        mask = torch.tensor([a.attention_mask for a in batch], device="cuda", dtype=torch.bool)
        b, t = ids.shape
        w = self.w

        def norm(x, key):
            return F.layer_norm(
                x, (384,), w[key + ".LayerNorm.weight"], w[key + ".LayerNorm.bias"], 1e-12
            )

        def linear(x, key):
            return x @ w[key] + w[key + ".bias"]

        x = norm(w["word"][ids] + w["position"][:t] + w["token_type"][0], "embeddings")
        for i in range(self.layers):
            p = f"encoder.layer.{i}."
            q, k, v = [
                linear(x, p + "attention.self." + name).view(b, t, 12, 32).transpose(1, 2)
                for name in ("query", "key", "value")
            ]
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
            x = norm(
                x + linear(att.transpose(1, 2).reshape(b, t, 384), p + "attention.output.dense"),
                p + "attention.output",
            )
            x = norm(
                x + linear(F.gelu(linear(x, p + "intermediate.dense")), p + "output.dense"),
                p + "output",
            )
        out = x[:, 0].float() if self.cls else (x.float() * mask[:, :, None]).sum(1)
        return F.normalize(out).cpu().numpy()


def build(index, folder, out, previous=None):
    encoder = BertCUDA(folder)
    digest = fingerprint(folder)
    with closing(sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        _, catalog, count = db.execute("select * from manifest").fetchone()
        root = out / catalog / folder.name
        root.mkdir(parents=True, exist_ok=True)
        shards = []
        rows = db.execute("select id,title from docs order by id")
        start = 0
        while chunk := rows.fetchmany(8192):
            if any(i != start + j + 1 for j, (i, _) in enumerate(chunk)):
                raise ValueError("Expected dense document IDs")
            titles = [s for _, s in chunk]
            key = hashlib.sha256((digest + json.dumps(titles)).encode()).hexdigest()
            path = root / (key + ".npy")
            if not path.exists():
                if previous and (previous / folder.name / path.name).exists():
                    path.hardlink_to(previous / folder.name / path.name)
                else:
                    arr = np.vstack(
                        [encoder.encode(titles[j : j + 512]) for j in range(0, len(chunk), 512)]
                    )
                    if not np.allclose(np.linalg.norm(arr, axis=1), 1, atol=1e-4):
                        raise ValueError("Invalid embeddings")
                    tmp = path.with_suffix(".tmp.npy")
                    np.save(tmp, arr)
                    tmp.replace(path)
            shards.append(path.name)
            start += len(chunk)
            print(folder.name, start, flush=True)
        if start != count:
            raise ValueError("Incomplete catalog")
        tmp = root / "manifest.tmp"
        tmp.write_text(
            json.dumps(dict(catalog=catalog, count=count, encoder=digest, shards=shards))
        )
        tmp.replace(root / "manifest.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--previous", type=Path)
    args = p.parse_args()
    for folder in args.folders:
        build(args.index, folder, args.out, args.previous)
