"""Load trained encoders once per catalog snapshot."""

import faiss
import torch

from aislerank.ranking.encoders import CrossEncoder, Towers, encode
from aislerank.schemas.retrieval import Candidate


class Neural:
    @torch.inference_mode()
    def __init__(self, root, products):
        self.products = products
        self.towers = Towers()
        self.cross = CrossEncoder()
        for model, file in [(self.towers, "towers.pt"), (self.cross, "cross.pt")]:
            model.load_state_dict(torch.load(root / file, map_location="cpu", weights_only=True))
            model.eval()
        self.docs = torch.tensor([encode(p.title, 20) for p in products])
        self.index = faiss.IndexHNSWFlat(64, 24, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efSearch = 128
        self.index.add(self.towers.encode(self.docs, self.towers.item).numpy())

    @torch.inference_mode()
    def search(self, query):
        q = torch.tensor([encode(query, 8)])
        v = self.towers.encode(q, self.towers.query)
        distances, ids = self.index.search(v.numpy(), min(100, len(self.products)))
        return [
            Candidate(row_index=int(i), product_id=self.products[i].product_id, score=float(s))
            for i, s in zip(ids[0], distances[0], strict=True)
            if i >= 0 and s > 0
        ]

    @torch.inference_mode()
    def rerank(self, query, candidates):
        docs = self.docs[[c.row_index for c in candidates]]
        scores = self.cross(torch.tensor([encode(query, 8)] * len(candidates)), docs)
        return [candidates[i] for i in scores.argsort(descending=True, stable=True).tolist()]
