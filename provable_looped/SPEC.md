# The network, exactly

`weights/weights.json` holds integers; every real weight is `integer / S` with `S = 4`. Shapes: `c = 5` channels, one head, `dk = 1`, `dv = 2`, 12 hidden ReLU units.

Input: `n` items with distinct addresses `addr(i)` in `[0, 2^W)`, a permutation `sigma`, an exponent `k`, a loop count `T` with `k < 2^T`.
`bit(m, b)` is `+1` if bit `b` of `m` is set, else `-1`; `b = 0` is the least significant bit.

    state       x[i][b] in R^c              for token i and address bit b = 0..W-1
    embed       x[i][b] = clamp(E [bit(addr(i), b), bit(addr(sigma(i)), b)] + e0)
    loop t = 0..T-1, digit g = bit t of k (0 or 1), least significant first:
        h[i][b]  = x[i][b] + D[g]
        s[i][j]  = sum over b of < Q h[i][b] , K h[j][b] >
        A[i][j]  = exp(s[i][j]) / sum_l exp(s[i][l])             softmax over all n tokens, itself included
        y[i][b]  = h[i][b] + O ( sum_j A[i][j] V h[j][b] )
        x[i][b]  = clamp( y[i][b] + W2 relu(W1 y[i][b] + c1) + c2 )
    output      bit b of the answer at token i is the sign of  U x[i][b] + u0

`clamp(z) = max(-1, min(1, z))`. The right answer at token i is `addr(sigma^k(i))`; an output of exactly 0 counts as wrong.
Matrices are lists of rows; `V` and `O` are `dv x c` and `c x dv`; heads are summed (there is one).
