"""A small weight-tied (looping) transformer that raises a permutation to a power.

Tied twice: the same block is used at every loop, and inside the block the same small matrices are used
for every address bit. So one set of weights runs at any address width W, i.e. any number of items <= 2^W.

Token i is given its own address and the address of sigma(i), as +-1 bits: input a, s of shape (n, W).
Its state x_i is a W x c array (c channels per address bit), an ordinary token vector of size W*c.
The exponent k is read one binary digit per loop, least significant first.

    x0   = clamp(E [a_ib, s_ib] + e0)                         for every bit b
    h    = x + D[digit]
    S_ij = sum_b <Q h_ib, K h_jb>                             = <query_i, key_j> over all W*dk key dims
    y_ib = h_ib + sum_heads O sum_j softmax_j(S_ij) V h_jb    ordinary softmax attention over all tokens
    x'   = clamp(y + W2 relu(W1 y + c1) + c2, -1, 1)          ReLU MLP; the clamp replaces a norm layer
    output bit b of token i = sign(U x_ib + u0)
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
        return g * ((z.abs() <= 1) | ((z > 1) & (g > 0)) | ((z < -1) & (g < 0)))


clampi = InwardClamp.apply


class LoopedTransformer(nn.Module):
    def __init__(self, c=8, heads=2, dk=4, dv=4, dff=16):
        super().__init__()
        self.cfg = dict(c=c, heads=heads, dk=dk, dv=dv, dff=dff)
        def P(*s, scale): return nn.Parameter(torch.randn(*s) * scale)
        self.E = P(c, 2, scale=.7); self.e0 = nn.Parameter(torch.zeros(c))
        self.D = P(2, c, scale=.5)
        self.Q = P(heads, dk, c, scale=c ** -.5); self.K = P(heads, dk, c, scale=c ** -.5)
        self.V = P(heads, dv, c, scale=c ** -.5); self.O = P(heads, c, dv, scale=dv ** -.5)
        self.W1 = P(dff, c, scale=c ** -.5); self.c1 = nn.Parameter(torch.zeros(dff))
        self.W2 = P(c, dff, scale=dff ** -.5); self.c2 = nn.Parameter(torch.zeros(c))
        self.U = P(1, c, scale=c ** -.5); self.u0 = nn.Parameter(torch.zeros(1))

    def embed(self, a, s):
        return clampi(torch.stack([a, s], -1) @ self.E.T + self.e0)          # B,n,W,c

    def block(self, x, bit, noise=0.):
        h = x + self.D[bit][:, None, None]
        q = torch.einsum('hkc,bnwc->bhnwk', self.Q, h).flatten(-2)
        k = torch.einsum('hkc,bnwc->bhnwk', self.K, h).flatten(-2)
        A = torch.softmax(q @ k.transpose(-1, -2), -1)                       # B,heads,n,n
        v = torch.einsum('hvc,bnwc->bhnwv', self.V, h)
        o = (A @ v.flatten(-2)).view_as(v)
        y = h + torch.einsum('hcv,bhnwv->bnwc', self.O, o)
        z = y + F.relu(y @ self.W1.T + self.c1) @ self.W2.T + self.c2
        self.pre = z                                     # pre-clamp state, read by the training regulariser
        if noise: z = z + noise * torch.randn_like(z)
        return clampi(z)

    def logits(self, x): return (x @ self.U.T + self.u0)[..., 0]

    def forward(self, a, s, bits, noise=0., trace=False):
        x = self.embed(a, s); xs = [x]
        for t in range(bits.shape[1]):
            x = self.block(x, bits[:, t], noise); xs.append(x)
        return (self.logits(x), xs) if trace else self.logits(x)
