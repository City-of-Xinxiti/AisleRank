"""Catalog-only CLIP ablation on verified local views."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from tokenizers import Tokenizer


def run(v4=False):
    root = Path(
        "data/processed/v4/image_sample"
        if v4
        else "data/processed/amazon_reviews_2023/image_sample"
    )
    samples = json.loads((root / "manifest.json").read_text(encoding="utf8"))["records"]
    inputs = []
    for item in samples:
        p = root / item["local_path"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == item["sha256"]
        with Image.open(p) as image:
            inputs.append(
                np.array(
                    ImageOps.fit(image.convert("RGB"), (224, 224), method=Image.Resampling.BICUBIC)
                )
            )
    tokenizer = Tokenizer.from_file("data/raw/clip/tokenizer.json")
    tokenizer.enable_truncation(77)
    tokenizer.enable_padding(pad_id=49407)
    queries = {
        "All_Beauty": "beauty and personal care",
        "Appliances": "home appliances and replacement parts",
        "Musical_Instruments": "musical instruments and audio equipment",
    }
    tokens = tokenizer.encode_batch(list(queries.values()) + [r["title"] for r in samples])
    pixels = (np.stack(inputs) / 255 - [0.48145466, 0.4578275, 0.40821073]) / [
        0.26862954,
        0.26130258,
        0.27577711,
    ]
    model = ort.InferenceSession("data/raw/clip/onnx/model_quantized.onnx")
    text, images = model.run(
        ["text_embeds", "image_embeds"],
        dict(
            input_ids=np.array([t.ids for t in tokens], dtype=np.int64),
            attention_mask=np.array([t.attention_mask for t in tokens], dtype=np.int64),
            pixel_values=pixels.transpose(0, 3, 1, 2).astype("float32"),
        ),
    )
    q, t = text[:3], text[3:]
    result = {
        "pairs": len(samples),
        "paired_image_top1": float(np.mean((t @ images.T).argmax(1) == np.arange(len(t)))),
    }
    for name, docs in [("text", t), ("images", images), ("fusion", images + t)]:
        pred = (docs / np.linalg.norm(docs, axis=1, keepdims=True) @ q.T).argmax(1)
        result[name] = float(
            np.mean([list(queries)[k] == s["category"] for k, s in zip(pred, samples, strict=True)])
        )
    if v4:
        result["held_out"] = {}
        labels = np.array([s["category"] for s in samples])
        for category in queries:
            hold = labels == category
            train = ~hold
            target = np.array([list(queries).index(label) for label in labels])

            def predict(alpha):
                return ((1 - alpha) * t @ q.T + alpha * images @ q.T).argmax(1)

            best = max(
                [0.0, 0.25, 0.5, 0.75, 1.0],
                key=lambda a: (predict(a)[train] == target[train]).mean(),
            )
            result["held_out"][category] = dict(
                alpha=best,
                count=int(hold.sum()),
                accuracy=float((predict(best)[hold] == target[hold]).mean()),
            )
    print(result)
    Path(
        "data/processed/v4/multimodal.json" if v4 else "data/processed/multimodal.json"
    ).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
