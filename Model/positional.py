## Positional.py

"""RoPE for ShallowSeek.

RoPE is not applied to embeddings. In MLA it rotates only the small rope parts:
qr (one rope query per head) and kr (one rope key shared by all heads).

theta_f = base ** (-2i / rope_dim),  i = 0 .. rope_dim/2 - 1
angle_f = position * theta_f
x0' = x0 * cos_f - x1 * sin_f
x1' = x0 * sin_f + x1 * cos_f        (x0, x1 = even and odd columns)

cos_f and sin_f are fixed (_f): they depend only on position and rope_dim,
are never learned, and are shared by every head and every layer.
"""
import torch
import torch.nn as nn


def build_rope_tables(rope_dim: int, max_len: int, base: float = 10000.0):
    assert rope_dim % 2 == 0, "rope_dim must be even (columns are rotated in pairs)"
    i = torch.arange(rope_dim // 2, dtype=torch.float32)
    theta_f = base ** (-2.0 * i / rope_dim)                      # (rope_dim/2,)
    pos = torch.arange(max_len, dtype=torch.float32)             # (max_len,)
    angle_f = torch.outer(pos, theta_f)                          # (max_len, rope_dim/2)
    return torch.cos(angle_f), torch.sin(angle_f)


def apply_rope(x: torch.Tensor, cos_f: torch.Tensor, sin_f: torch.Tensor) -> torch.Tensor:
    """x: (..., S, rope_dim); cos_f, sin_f: (S, rope_dim/2). Rotates each column pair."""
    x0, x1 = x[..., 0::2], x[..., 1::2]
    r0 = x0 * cos_f - x1 * sin_f
    r1 = x0 * sin_f + x1 * cos_f
    return torch.stack((r0, r1), dim=-1).flatten(-2)            # interleave back to (..., S, rope_dim)


class RoPE(nn.Module):
    def __init__(self, rope_dim: int = 16, max_len: int = 512, base: float = 10000.0):
        super().__init__()
        cos_f, sin_f = build_rope_tables(rope_dim, max_len, base)
        self.register_buffer("cos_f", cos_f, persistent=False)   # fixed, not a parameter
        self.register_buffer("sin_f", sin_f, persistent=False)
        self.rope_dim = rope_dim
        self.max_len = max_len

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """x: (..., S, rope_dim). start_pos is the position of the first token
        (non-zero when generating with a KV cache)."""
        S = x.shape[-2]
        assert start_pos + S <= self.max_len, "sequence longer than max_len"
        cos_f = self.cos_f[start_pos:start_pos + S].to(x.dtype)
        sin_f = self.sin_f[start_pos:start_pos + S].to(x.dtype)
        return apply_rope(x, cos_f, sin_f)

