"""One weight-tied transformer block, looped, that maps (sigma, k) -> sigma^k.

Token i (one per item) starts as a D-dimensional vector laid out as

    [ code(id_i) | code(id_sigma(i)) | code(id_i) | bits of k | zeros ]
      own name     pointer             answer       K dims      scratch

code() is the plain binary code in {-1,+1}^B; no part of the input is learned.
The loop is x <- x + Attn(x); x <- x + MLP(x), the same weights every time:

    Attn: H heads, softmax over all items, no mask, no positional bias, no norm
    MLP : W_out * hardtanh(W_in x + b_in) + b_out

After T loops the answer logit of item i for item j is <W_U x_i, code(id_j)>.
Every matrix below is a free parameter with a dense random start.
"""
import torch, torch.nn as nn, torch.nn.functional as F


def codes(ids, B):
    return (((ids[..., None] >> torch.arange(B)) & 1) * 2 - 1).float()


class Block(nn.Module):
    def __init__(s, B=20, K=64, scratch=40, heads=2, dh=20, hidden=400, init=0.02):
        super().__init__()
        s.cfg = dict(B=B, K=K, scratch=scratch, heads=heads, dh=dh, hidden=hidden)
        D = 3 * B + K + scratch
        s.B, s.K, s.D, s.H, s.dh = B, K, D, heads, dh
        p = lambda *z: nn.Parameter(torch.randn(*z) * init)
        s.WQ, s.WK, s.WV = p(heads, dh, D), p(heads, dh, D), p(heads, dh, D)
        s.WO = p(heads, D, dh)
        s.Win, s.bin = p(hidden, D), nn.Parameter(torch.zeros(hidden))
        s.Wout, s.bout = p(D, hidden), nn.Parameter(torch.zeros(D))
        s.WU = p(B, D)
        s.WP = p(B, D)  # training only (not published): reads the pointer for the step loss
        s.WR = p(K, D)  # training only (not published): reads the bits of k still to come

    def embed(s, ids, sigma, kbits, start=None):
        """ids: (b,n) item names; sigma: (b,n) indices; kbits: (b,K) in {-1,1}, lowest first;
        start: (b,n) indices, the item each token's answer slot starts at (default: itself)."""
        own = codes(ids, s.B)
        ptr = codes(ids.gather(1, sigma), s.B)
        b, n = ids.shape
        k = kbits[:, None, :].expand(b, n, s.K)
        ans = own if start is None else codes(ids.gather(1, start), s.B)
        return torch.cat([own, ptr, ans, k, torch.zeros(b, n, s.D - 3 * s.B - s.K)], -1)

    def step(s, x, soft=1., jit=0.):
        """One loop. Training may multiply the attention scores by `soft` <= 1 and add `jit` before the MLP."""
        q = torch.einsum('hed,bnd->bhne', s.WQ, x)
        k = torch.einsum('hed,bnd->bhne', s.WK, x)
        v = torch.einsum('hed,bnd->bhne', s.WV, x)
        a = (soft * (q @ k.transpose(-1, -2))).softmax(-1)
        x = x + torch.einsum('hde,bhne->bnd', s.WO, a @ v) + jit
        return x + F.hardtanh(x @ s.Win.T + s.bin) @ s.Wout.T + s.bout

    def logits(s, x, ids):
        return (x @ s.WU.T) @ codes(ids, s.B).transpose(-1, -2)

    def forward(s, ids, sigma, kbits, T, noise=0., start=None, ptr=False):
        """Logits after 1, 2, ..., T loops: (T, b, n, n)."""
        x, out = s.embed(ids, sigma, kbits, start), []
        out2, out3 = [], []
        for _ in range(T):
            x = s.step(x)
            if noise: x = x + noise * torch.randn_like(x)
            out.append(s.logits(x, ids))
            if ptr: out2.append((x @ s.WP.T) @ codes(ids, s.B).transpose(-1, -2)); out3.append(x @ s.WR.T)
        return (torch.stack(out), torch.stack(out2), torch.stack(out3)) if ptr else torch.stack(out)


def power(sigma, kbits, T, start=None):
    """Exact sigma^(k mod 2^t) for t = 1..T as indices, by composing integer arrays: (T, b, n),
    applied to `start` (default: every item itself)."""
    n = sigma.shape[1]
    r = torch.arange(n).expand_as(sigma).clone() if start is None else start; p = sigma; out = []
    for t in range(T):
        r = torch.where(kbits[:, t:t + 1] > 0, p.gather(1, r), r)
        p = p.gather(1, p); out.append(r)
    return torch.stack(out)


def names(b, n, B, near, g=None):
    """n distinct names out of 2^B per row. A share `near` of rows draws them from a small random
    subcube (all bits fixed at random except a few), so that single-bit differences are common."""
    if B <= 10 and n * 4 > 1 << B: return torch.rand(b, 1 << B, generator=g).topk(n, 1).indices
    lo = max(1, (n - 1).bit_length())
    top = min(B, lo + 3)
    far = torch.rand(b, generator=g) >= near
    # subcube rows: n distinct ranks below 2^free, spread over randomly chosen bit positions
    free = torch.randint(lo, top + 1, (b, 1), generator=g)
    key = torch.rand(b, 1 << top, generator=g)
    key[torch.arange(1 << top)[None] >= (1 << free)] = 2.
    rank = key.topk(n, dim=1, largest=False).indices
    pos = torch.rand(b, B, generator=g).argsort(1)
    ids = torch.zeros(b, n, dtype=torch.long)
    for t in range(top): ids |= ((rank >> t) & 1) << pos[:, t:t + 1]
    mask = ((1 << pos) * (torch.arange(B)[None] < free)).sum(1, keepdim=True)
    ids |= torch.randint(0, 1 << B, (b, 1), generator=g) & ~mask
    ids[far] = torch.randint(0, 1 << B, (int(far.sum()), n), generator=g)
    while True:
        srt = ids.sort(1).values
        bad = (srt[:, 1:] == srt[:, :-1]).any(1)
        if not bad.any(): return ids
        ids[bad] = torch.randint(0, 1 << B, (int(bad.sum()), n), generator=g)


def batch(b, n, B, K, near=0.5, ones=0., g=None):
    """Names, a uniformly random permutation of them, random bits of k: fair coins, except that a
    share `ones` of rows uses 90% ones (small powers can be faked by repeated plain lookups)."""
    sigma = torch.rand(b, n, generator=g).argsort(1)
    pr = torch.where(torch.rand(b, 1, generator=g) < ones, 0.9, 0.5)
    kbits = (torch.rand(b, K, generator=g) < pr).float() * 2 - 1
    return names(b, n, B, near, g), sigma, kbits


def squares(sigma, T):
    """sigma^(2^t) for t = 1..T: (T, b, n)."""
    out = []
    for _ in range(T): sigma = sigma.gather(1, sigma); out.append(sigma)
    return torch.stack(out)


def step_loss(m, ids, sigma, kbits, T, noise=0., start=None, wp=1., wr=1.):
    """Loss of all T loops: the answer sigma^(k mod 2^t), and (step supervision, weights wp and wr) the
    pointer sigma^(2^t) and the shifted power k >> t. Returns loss, answer accuracy, pointer accuracy, bit accuracy."""
    lg, lp, lr = m(ids, sigma, kbits, T, noise, start, True)
    y, q = power(sigma, kbits, T, start), squares(sigma, T)
    pad = torch.cat([kbits, -torch.ones(len(kbits), T)], 1)
    z = torch.stack([pad[:, t:t + m.K] for t in range(1, T + 1)])[:, :, None]
    ce = F.cross_entropy(lg.flatten(0, 2), y.flatten())
    loss = ce + wp * F.cross_entropy(lp.flatten(0, 2), q.flatten()) + wr * F.softplus(-2 * z * lr).mean()
    acc = lambda a, b: (a == b).float().mean().item()
    return loss, ce.item(), acc(lg.argmax(-1), y), acc(lp.argmax(-1), q), acc(lr * z > 0, True)
