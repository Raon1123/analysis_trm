"""Training batches: small permutations whose items carry random distinct W-bit addresses."""
import torch


def codes(ids, W):
    return ((ids[..., None] >> torch.arange(W)) & 1).float() * 2 - 1


def addresses(B, n, W, g=None):
    """n distinct W-bit addresses per row. Half the rows fill a random subcube with just enough room
    for n items (many one-bit neighbours, the hard case for attention); half are uniform."""
    m = max(1, (n - 1).bit_length()); H = B // 2
    dims = torch.rand(H, W, generator=g).argsort(-1)[:, :m]                  # which bits vary
    loc = torch.rand(H, 2 ** m, generator=g).argsort(-1)[:, :n]              # distinct corners
    mask = (1 << dims).sum(-1, keepdim=True)
    base = torch.randint(2 ** W, (H, 1), generator=g) & ~mask
    cube = base + ((((loc[..., None] >> torch.arange(m)) & 1) << dims[:, None]).sum(-1))
    if W <= 10:
        unif = torch.rand(B - H, 2 ** W, generator=g).argsort(-1)[:, :n]
    else:
        unif = torch.randint(2 ** W, (B - H, n), generator=g)
        while True:
            s = unif.sort(-1).values
            bad = (s[:, 1:] == s[:, :-1]).any(-1)
            if not bad.any(): break
            unif[bad] = torch.randint(2 ** W, (int(bad.sum()), n), generator=g)
    return torch.cat([cube, unif])


def batch(B, n, T, W, g=None, dense=0.):
    ids = addresses(B, n, W, g)
    p = torch.argsort(torch.rand(B, n, generator=g), -1)
    bits = torch.randint(0, 2, (B, T), generator=g)
    if dense:  # a fraction of rows gets mostly-one digits (exponents that need many products)
        rows = torch.rand(B, 1, generator=g) < dense
        bits = torch.where(rows & (torch.rand(B, T, generator=g) < .8), 1, bits)
    r = torch.arange(n).expand(B, n).clone(); q = p.clone()
    rs, ps = [r], [q]
    for t in range(T):
        r = torch.where(bits[:, t:t + 1] == 1, torch.gather(q, 1, r), r)
        q = torch.gather(q, 1, q); rs.append(r); ps.append(q)
    take = lambda idx: codes(torch.gather(ids, 1, idx), W)
    return dict(a=codes(ids, W), s=take(p), bits=bits, y=take(r), ids=ids, p=p, r=r)
