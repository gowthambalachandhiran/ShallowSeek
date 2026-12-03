## Test_embedding.py

"""Run from the repo root:  python -m tests.test_embedding   (or pytest)"""
import torch
from Model.Embedding import Embedding


def test_shapes_and_lookup():
    emb = Embedding(vocab_size=32000, d_model=384)
    ids = torch.tensor([1, 420, 14836, 2])          # <s> G anga </s>
    x_l = emb(ids)
    assert x_l.shape == (4, 384)
    assert torch.equal(x_l[1], emb.E_l[420])         # lookup = row of the table
    batch = emb(ids.unsqueeze(0).repeat(2, 1))
    assert batch.shape == (2, 4, 384)


def test_tied_head():
    emb = Embedding(vocab_size=32000, d_model=384)
    h = torch.randn(2, 4, 384)
    assert emb.logits(h).shape == (2, 4, 32000)
    assert sum(p.numel() for p in emb.parameters()) == 32000 * 384   # one table only


def test_toy_size():
    emb = Embedding(vocab_size=10, d_model=4)
    assert emb(torch.tensor([0, 1, 2])).shape == (3, 4)


if __name__ == "__main__":
    test_shapes_and_lookup(); test_tied_head(); test_toy_size()
    print("embedding tests passed")