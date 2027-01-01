# Exact meaning of the published network

This file is the only thing the trainer, the Lean proof and the independent checker share.

## Weight file `weights/net.txt`
Plain ASCII, one record per line, single spaces, `\n` line ends, no comments.

    perm-power-net 1
    B 20
    K 64
    D 164
    H 2
    E 20
    M 320
    T 64
    den 64
    WQ h e c v
    WK h e c v
    WV h e c v
    WO h c e v
    Win m c v
    bin m v
    Wout c m v
    bout c v
    WU b c v

The first nine lines are the header, in that order, once each (values above are examples).
Every later line gives one non-zero integer `v`; the real weight is `v / den`. Entries not listed are 0.
Lines are sorted: by matrix in the order shown, then by indices numerically. No duplicates.
Index ranges: `h<H` head, `e<E` head coordinate, `c<D` state coordinate, `m<M` hidden unit, `b<B` code bit.

## Codes
`code(j)` for a natural number `j < 2^B` is the vector in {-1,+1}^B with `code(j)_b = +1` iff bit `b` of `j` is 1 (b = 0 is the lowest bit).

## Input
`n` items `0..n-1` with `n <= 2^B`, a permutation `sigma`, a power `k < 2^K`. Item `i` starts as `x_i` in R^D:

    x_i[0   .. B-1]      = code(i)
    x_i[B   .. 2B-1]     = code(sigma(i))
    x_i[2B  .. 3B-1]     = code(i)
    x_i[3B  .. 3B+K-1]   = +1 / -1 for bit 0, 1, ... of k (lowest first)
    x_i[3B+K .. D-1]     = 0

## One loop (the same weights each time), over the reals
    q[h,i,e] = sum_c WQ[h,e,c] x_i[c]     (k, v likewise from WK, WV)
    s[h,i,j] = sum_e q[h,i,e] k[h,j,e]                      (no 1/sqrt(E) factor)
    a[h,i,j] = exp(s[h,i,j]) / sum_{j'<n} exp(s[h,i,j'])
    y_i[c]   = x_i[c] + sum_h sum_e WO[h,c,e] sum_j a[h,i,j] v[h,j,e]
    u_i[m]   = clamp(bin[m] + sum_c Win[m,c] y_i[c], -1, 1)
    x_i'[c]  = y_i[c] + bout[c] + sum_m Wout[c,m] u_i[m]

## Output
After exactly `T` loops: `logit(i,j) = sum_b code(j)_b * sum_c WU[b,c] x_i[c]` for `j < n`.
The network is right on `(n, sigma, k)` when for every `i` and every `j != sigma^k(i)`,
`logit(i,j) < logit(i, sigma^k(i))` strictly. (`sigma^k(i)`: apply `sigma` to `i`, `k` times.)
