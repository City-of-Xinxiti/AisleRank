import torch
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.utils import murmurhash3_32
from torch import nn
from torch.nn import functional as F


class Towers(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.EmbeddingBag(16384, 64, mode="mean", padding_idx=0)
        self.query = nn.Linear(64, 64, bias=False)
        self.item = nn.Linear(64, 64, bias=False)
        nn.init.eye_(self.query.weight)
        nn.init.eye_(self.item.weight)

    def encode(self, x, head):
        return F.normalize(head(self.embedding(x)))

    def forward(self, q, d):
        return self.encode(q, self.query) @ self.encode(d, self.item).T * 12


class CrossEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16384, 32, padding_idx=0)
        self.types = nn.Embedding(2, 32)
        self.block = nn.TransformerEncoderLayer(32, 4, 64, batch_first=True)
        self.output = nn.Linear(32, 1)

    def forward(self, q, d):
        tokens = torch.cat((q, d), 1)
        types = torch.cat((torch.zeros_like(q), torch.ones_like(d)), 1)
        hidden = self.block(
            self.embed(tokens) + self.types(types), src_key_padding_mask=tokens == 0
        )
        return self.output(hidden[:, 0]).flatten()


tokenize = HashingVectorizer().build_analyzer()


def encode(text, n):
    seq = [murmurhash3_32(t) % 16383 + 1 for t in tokenize(text or "")][:n] or [1]
    return seq + [0] * (n - len(seq))
