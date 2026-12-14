"""Mean-pooled multilingual embeddings for cross-language retrieval."""

import hashlib

import numpy as np

from aislerank.schemas.retrieval import Candidate


class Multilingual:
    def __init__(self, path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.path = path
        self.cls = path.name.startswith("bge-")
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(48)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        model = path / "onnx/model_quantized.onnx"
        if path.name == "bert-base-uncased":
            import onnx

            net = onnx.load(model)
            name = "/bert/encoder/layer.11/output/LayerNorm/Add_1_output_0"
            end = next(i for i, n in enumerate(net.graph.node) if name in n.output)
            del net.graph.node[end + 1 :]
            del net.graph.output[:]
            net.graph.output.append(
                onnx.helper.make_tensor_value_info(
                    name, onnx.TensorProto.FLOAT, ["batch", "seq", 768]
                )
            )
            used = {value for n in net.graph.node for value in n.input}
            keep = [t for t in net.graph.initializer if t.name in used]
            del net.graph.initializer[:]
            net.graph.initializer.extend(keep)
            model = net.SerializeToString()
        self.session = ort.InferenceSession(
            model if isinstance(model, bytes) else str(model), options
        )

    def encode(self, texts):
        tokens = self.tokenizer.encode_batch(texts)
        ids = np.array([t.ids for t in tokens], dtype=np.int64)
        mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
        hidden = self.session.run(
            None, dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
        )[0]
        if hidden.ndim != 3 or hidden.shape[-1] > 4096:
            raise ValueError("Expected token embeddings")
        pooled = (
            hidden[:, 0] if getattr(self, "cls", False) else (hidden * mask[:, :, None]).sum(axis=1)
        )
        return (pooled / np.maximum(1e-8, np.linalg.norm(pooled, axis=1, keepdims=True))).astype(
            "float32"
        )

    def fit(self, products):
        self.products = products
        h = hashlib.sha256(b"pool-v4" if self.cls or self.path.name == "bert-base-uncased" else b"")
        for p in products:
            h.update(p.title.encode() + b"\0")
        for file in ["tokenizer.json", "onnx/model_quantized.onnx"]:
            with (self.path / file).open("rb") as f:
                h.update(hashlib.file_digest(f, "sha256").digest())
        self.cache = self.path / (h.hexdigest() + ".npy")
        if self.cache.is_file():
            self.matrix = np.load(self.cache, allow_pickle=False)
        else:
            self.matrix = np.vstack(
                [
                    self.encode([p.title for p in products[i : i + 32]])
                    for i in range(0, len(products), 32)
                ]
            )

    def search(self, query, top_k=50):
        if self.cls:
            query = "Represent this sentence for searching relevant passages: " + query
        scores = self.matrix @ self.encode([query])[0]
        return [
            Candidate(
                product_id=self.products[i].product_id, row_index=int(i), score=float(scores[i])
            )
            for i in np.argsort(-scores, kind="stable")[:top_k]
            if scores[i] >= 0.35
        ]


if __name__ == "__main__":
    import json
    from pathlib import Path

    from aislerank.data.catalog import load_catalog
    from aislerank.retrieval.hybrid import BM25
    from aislerank.retrieval.query import parse

    products = [
        p
        for f in sorted(Path("data/processed/search_sample").glob("meta_*.jsonl"))
        for p in load_catalog(f)
    ]
    model = Multilingual(Path("data/raw/multilingual"))
    model.fit(products)
    np.save(model.cache, model.matrix)
    bm = BM25()
    bm.fit(products)
    result = {}
    for q in ["吉他", "麦克风支架", "咖啡机", "冰箱滤芯", "化妆刷", "洗面奶"]:
        text = parse(q).query
        groups = [bm.search(text, 10), model.search(q, 10), model.search(text, 10)]
        result[q] = {
            key: [x.product_id for x in group]
            for key, group in zip(
                ["dictionary_bm25", "direct_vector", "dictionary_vector"], groups, strict=True
            )
        }
    Path("data/processed/multilingual.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
    )
