"""Permutation batches, powers, and accuracy. Convention: perm[b, i] = image of item i."""
import torch


def random_perms(B, n, gen):
    return torch.rand(B, n, generator=gen).argsort(-1)


def random_cycles(B, n, gen):
    """Uniform single n-cycles: order[t] -> order[t + 1]."""
    order = random_perms(B, n, gen)
    return torch.empty_like(order).scatter_(1, order, order.roll(-1, 1))


def power(sigma, k):
    out = torch.arange(sigma.shape[1]).expand_as(sigma)
    for _ in range(k):
        out = sigma.gather(1, out)
    return out


def from_cycle_type(parts):
    """The permutation with cycles (0..p1-1)(p1..p1+p2-1)..."""
    out, start = [], 0
    for p in parts:
        out += [start + (t + 1) % p for t in range(p)]
        start += p
    return torch.tensor(out)


def _selftest():
    g = torch.Generator().manual_seed(0)
    s = random_cycles(50, 12, g)
    ident = torch.arange(12)
    assert (power(s, 12) == ident).all()
    for k in range(1, 12):
        assert (power(s, k) != ident).all()
    r = random_perms(50, 9, g)
    assert (r.sort(-1).values == torch.arange(9)).all()
    assert (power(r, 3) == r.gather(1, r.gather(1, r))).all()
    assert (power(from_cycle_type([3, 2])[None], 6) == torch.arange(5)).all()


_selftest()
