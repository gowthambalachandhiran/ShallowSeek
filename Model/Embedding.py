

"""Token embedding table for ShallowSeek.

x_l = E_l[token_ids]          (S tokens -> S x D)
logits = h @ E_l.T            (tied LM head, S x D -> S x vocab)

E_l is learned (_l). The same matrix is used for the input lookup and the output head.
"""
import torch
import torch.nn as nn


class Embedding(nn.Module):
    def __init__(self, vocab_size: int = 32000, d_model: int = 384, init_std: float = 0.02):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.E_l = nn.Parameter(torch.empty(vocab_size, d_model))
        nn.init.normal_(self.E_l, mean=0.0, std=init_std)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: (B, S) or (S,) integer tensor -> (B, S, D) or (S, D)."""
        return self.E_l[ids]

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """Tied LM head. h: (..., D) -> (..., vocab_size)."""
        return h @ self.E_l.T


