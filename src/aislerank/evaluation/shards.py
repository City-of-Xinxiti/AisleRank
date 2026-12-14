"""Local row partitioning with a single-table gradient reference."""

import json
import time
from pathlib import Path

import torch
from torch import nn


def run():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    table = nn.Embedding(65536, 64, device=device)
    parts = nn.ModuleList(
        nn.Embedding.from_pretrained(chunk.clone(), freeze=False)
        for chunk in table.weight.detach().chunk(4)
    )
    ids = torch.randint(65536, (16384,), device=device)
    ids[:4096] %= 512
    opt = torch.optim.SGD(parts.parameters(), lr=0.01)
    baseline = torch.optim.SGD(table.parameters(), lr=0.01)
    start = time.perf_counter()
    counts = []
    for _ in range(5):
        opt.zero_grad()
        baseline.zero_grad()
        values = torch.zeros((len(ids), 64), device=device)
        counts = []
        for i, part in enumerate(parts):
            mask = ids // 16384 == i
            counts.append(int(mask.sum()))
            values[mask] = part(ids[mask] % 16384)
        target = table(ids)
        torch.testing.assert_close(target, values)
        values.square().sum().backward()
        target.square().sum().backward()
        baseline.step()
        opt.step()
    err = (table.weight - torch.cat([p.weight for p in parts])).abs().max().item()
    assert err < 1e-5
    result = dict(
        device=device,
        partitions=4,
        counts=counts,
        max_error=err,
        comparison_seconds=time.perf_counter() - start,
    )
    print(result)
    Path("data/processed/v4/shards.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
