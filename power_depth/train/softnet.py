"""Trainable copy of `SoftNet` / `Block` from ../lean/PowerDepth/Model.lean.

State tensor X has shape [B, n, n, c] = batch x token x item name x channel. Every matrix acts on channels only and is
shared by all names, so the network commutes with renaming the items, and its size does not depend on n.
Differences from the Lean definition: none in the forward map (no norm, no extra term), only float32 arithmetic.
"""
import torch
from torch import nn

NET_KEYS = ("c", "h", "m", "L", "pos_keys", "init_std")


class SoftNet(nn.Module):
    def __init__(self, c: int, h: int, m: int, L: int, pos_keys: bool, init_std: float, gen: torch.Generator):
        super().__init__()
        self.L, self.pos_keys = L, pos_keys

        def p(*shape, std):
            return nn.Parameter(torch.randn(*shape, generator=gen) * std)

        self.pos, self.tok, self.bias, self.out = (p(c, std=1.0), p(c, std=1.0), p(c, std=0.1), p(c, std=c**-0.5))
        s = init_std * c**-0.5
        self.Q = p(L, h, c, c, std=s)
        self.K = p(L, h, c, c, std=s)
        self.V = p(L, h, c, c, std=s)
        self.W1 = p(L, m, c, std=s)
        self.b1 = nn.Parameter(torch.zeros(L, m))
        self.W2 = p(L, c, m, std=s * (c / m) ** 0.5)

    def embed(self, sigma):
        B, n = sigma.shape
        eye = torch.eye(n)
        pos_emb = eye[None, :, :, None] * self.pos  # [1, n, n, c]
        tok_emb = eye[sigma][..., None] * self.tok  # [B, n, n, c]
        return pos_emb + tok_emb + self.bias, pos_emb.expand(B, n, n, -1)

    def layer(self, l, X, pos_emb, score_scale):
        """One `Block.apply`. score_scale multiplies the attention scores (1.0 = the trained network)."""
        B, n, _, c = X.shape
        key = pos_emb if self.pos_keys else X
        M = torch.einsum("hac,had->hcd", self.Q[l], self.K[l])  # score = sum_s x_s^T (Q^T K) y_s
        q = torch.einsum("binc,hcd->bhind", X, M).flatten(3)  # [B, h, n, n*c]
        att = (score_scale * q @ key.flatten(2)[:, None].transpose(-1, -2)).softmax(-1)  # [B, h, n, n]
        mix = (att @ X.flatten(2)[:, None]).view(B, -1, n, n, c)  # sum_j att_ij X_j
        X = X + torch.einsum("bhinc,hdc->bind", mix, self.V[l])
        return X + (X @ self.W1[l].T + self.b1[l]).relu() @ self.W2[l].T, att

    def forward(self, sigma, score_scale=1.0, states=False):
        """sigma: LongTensor [B, n], sigma[b, i] = image of i. Returns logits [B, n, n] (token, item name)."""
        X, pos_emb = self.embed(sigma)
        all_states = []
        for l in range(self.L):
            X, _ = self.layer(l, X, pos_emb, score_scale)
            all_states.append(X)
        logits = X @ self.out
        return (logits, all_states) if states else logits
