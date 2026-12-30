"""A small weight-tied (looping) transformer that raises a permutation to a power.

Token i carries only its own W-bit address and the address of sigma(i), as +-1 bits.
The exponent k is read one binary digit per loop, least significant first.
One block, applied once per digit, with the same weights every time:

    h  = x + D[digit]                                  digit embedding (input injection)
    y  = h + sum_heads softmax_j(<Q h_i, K h_j>) V h_j O    ordinary softmax attention over all tokens
    z  = y + W2 relu(W1 y + c1) + c2                   ordinary ReLU MLP
    x' = clamp(z, -1, 1)                               takes the place of a norm layer

Input  x0 = clamp(E [addr(i); addr(sigma(i))] + e0).   Output bits = sign(U x_T + u0).
There is no positional parameter that depends on the number of tokens n.
"""
import torch, torch.nn as nn, torch.nn.functional as F


class InwardClamp(torch.autograd.Function):
    """clamp(-1,1); outside the box the gradient is kept only if it pulls the value back in."""
    @staticmethod
    def forward(ctx, z):
        ctx.save_for_backward(z)
        return z.clamp(-1, 1)

    @staticmethod
    def backward(ctx, g):
        z, = ctx.saved_tensors
        keep = (z.abs() <= 1) | ((z > 1) & (g > 0)) | ((z < -1) & (g < 0))
        return g * keep


clampi = InwardClamp.apply


class LoopedTransformer(nn.Module):
    def __init__(self, W=20, d=96, heads=2, dk=32, dff=128, init=1.0):
        super().__init__()
        self.cfg = dict(W=W, d=d, heads=heads, dk=dk, dff=dff)
        def P(*s, scale): return nn.Parameter(torch.randn(*s) * scale * init)
        self.E = P(d, 2 * W, scale=(2 * W) ** -.5); self.e0 = nn.Parameter(torch.zeros(d))
        self.D = P(2, d, scale=.5)
        self.Q = P(heads, dk, d, scale=d ** -.5); self.K = P(heads, dk, d, scale=d ** -.5)
        self.V = P(heads, dk, d, scale=d ** -.5); self.O = P(heads, d, dk, scale=dk ** -.5)
        self.W1 = P(dff, d, scale=d ** -.5); self.c1 = nn.Parameter(torch.zeros(dff))
        self.W2 = P(d, dff, scale=dff ** -.5); self.c2 = nn.Parameter(torch.zeros(d))
        self.U = P(W, d, scale=d ** -.5); self.u0 = nn.Parameter(torch.zeros(W))

    def embed(self, a, s):
        return clampi(torch.cat([a, s], -1) @ self.E.T + self.e0)

    def block(self, x, bit, noise=0.):
        """x: B,n,d;  bit: B (0/1)"""
        h = x + self.D[bit][:, None]
        q = torch.einsum('hkd,bnd->bhnk', self.Q, h)
        k = torch.einsum('hkd,bnd->bhnk', self.K, h)
        v = torch.einsum('hkd,bnd->bhnk', self.V, h)
        A = torch.softmax(q @ k.transpose(-1, -2), -1)
        y = h + torch.einsum('hdk,bhnk->bnd', self.O, A @ v)
        z = y + F.relu(y @ self.W1.T + self.c1) @ self.W2.T + self.c2
        if noise: z = z + noise * torch.randn_like(z)
        return clampi(z)

    def logits(self, x): return x @ self.U.T + self.u0

    def forward(self, a, s, bits, noise=0., trace=False):
        x = self.embed(a, s); xs = [x]
        for t in range(bits.shape[1]):
            x = self.block(x, bits[:, t], noise); xs.append(x)
        return (self.logits(x), xs) if trace else self.logits(x)
