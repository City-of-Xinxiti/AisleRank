"""Export the trained title encoders and compare batched ONNX scores."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from aislerank.ranking.encoders import CrossEncoder, Towers, encode


class QueryTower(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, q):
        mask = (q != 0).unsqueeze(-1)
        pooled = (F.embedding(q, self.model.embedding.weight) * mask).sum(1) / mask.sum(1).clamp(
            min=1
        )
        return F.normalize(self.model.query(pooled), dim=1)


def export(root, models):
    torch.backends.mha.set_fastpath_enabled(False)
    tower = Towers()
    cross = CrossEncoder()
    for model, file in [(tower, "towers.pt"), (cross, "cross.pt")]:
        model.load_state_dict(torch.load(root / file, weights_only=True, map_location="cpu"))
        model.eval()
    q = torch.tensor([encode(t, 8) for t in ("guitar", "microphone", "face wash")])
    d = torch.tensor([encode(t, 20) for t in ("electric guitar", "wireless mic", "cleanser")])
    for name, model, inputs, size in [
        ("rank_query", QueryTower(tower).eval(), {"q": q}, 64),
        ("rank_cross", cross, {"q": q, "d": d}, 1),
    ]:
        folder = models / name / "1"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "model.onnx"
        torch.onnx.export(
            model,
            tuple(inputs.values()),
            path,
            input_names=list(inputs),
            output_names=["scores"],
            dynamic_axes={k: {0: "batch"} for k in [*inputs, "scores"]},
            opset_version=17,
            dynamo=False,
        )
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        for n in (1, 3, 50):
            batch = {k: v.repeat(17, 1)[:n] for k, v in inputs.items()}
            out = session.run(None, {k: v.numpy() for k, v in batch.items()})[0]
            with torch.no_grad():
                expected = (
                    tower.encode(batch["q"], tower.query) if size == 64 else cross(**batch)
                ).numpy()
            np.testing.assert_allclose(out, expected, atol=1e-5, rtol=0)
            print(name, n, np.abs(out - expected).max())
        fields = ",".join(
            f'{{name:"{k}" data_type:TYPE_INT64 dims:[{v.shape[1]}]}}' for k, v in inputs.items()
        )
        reshape = " reshape:{shape:[]}" if size == 1 else ""
        (folder.parent / "config.pbtxt").write_text(f'''name:"{name}"
backend:"onnxruntime"
max_batch_size:128
input [{fields}]
output [{{name:"scores" data_type:TYPE_FP32 dims:[{size}]{reshape}}}]
dynamic_batching {{ max_queue_delay_microseconds:1000 }}
instance_group [{{kind:KIND_CPU count:1}}]
''')


if __name__ == "__main__":
    export(Path("data/processed/esci"), Path(".tools/rank-local/models"))
