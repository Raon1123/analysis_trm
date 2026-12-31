# Proof design

Goal: `check N w = true -> forall n <= 2^B, forall sigma : Perm (Fin n), forall k < 2^K, N.Correct sigma k`
for `N.T = N.K`, with `check` a plain Bool function on integers that the kernel evaluates
(`by decide +kernel` or `rfl`; `native_decide` and any axiom beyond propext, Quot.sound,
Classical.choice are forbidden). The theorem is generic in the weights; the trained numbers enter
only through `check`. `PermPower/Model.lean` is the trusted statement and must not be changed.

## Discrete invariant
After `t` loops write `pi = sigma^(2^t)`, `rho = sigma^(k mod 2^t)`. For token `i` define +-1 literals
`X b = code(i)_b`, `P b = code(pi i)_b`, `R b = code(rho i)_b`, `K j = bit (t+j) of k` (only for `t+j < K`).
State certificate: each coordinate `c` has a literal `l_c`, a centre `a_c` and a radius `r_c` with
`|x_i[c] - a_c * l_c| <= r_c` (scratch: `a_c = 0`). A register coordinate whose literal is `K j` with
`t+j >= K` only satisfies `|x_i[c]| <= |a_c| + r_c`. The witness is a chain S_0, S_1, ..., S_m: S_0 is the exact input, each step maps
S_s into S_{s+1}, and S_m into itself (or m = T). First loops differ in amplitude from later ones, hence the chain.

## Attention
Head `h` has a role: `p` (its query follows `P`) or `r` (follows `R`). With target `j* = pi i` or `rho i`:
`score(i,j*) - score(i,j) >= g * hamming(j, j*) - N0`, from interval bounds on `x_i^T WQ^T WK` per key
coordinate: own-name coordinates differ only where the codes differ, all other key coordinates are noise in N0.
Then the weight off the target is at most `delta = exp(N0) * ((1+exp(-g))^B - 1)`: the n <= 2^B names are
distinct, so the sum over all codes factorises. So each head output is `WO WV x_{j*}` up to
`delta * spread`. For the `p` head the target's literals are X -> P, P -> P2 := code(pi (pi i)); for the
`r` head X -> R, P -> C := code(pi (rho i)); the target's own answer slot R is noise. K is shared by all tokens.
Note the trained heads really do read -X from the target: that is how they erase the old pointer.

## MLP
After attention each coordinate is an affine form in the literals X,P,R,P2,C,K plus a radius. For each output coordinate
collect the literals that touch the hidden units feeding it; enumerate their signs (small literals may
be moved into the radius), propagate intervals through hardtanh, and check containment in S_{s+1}, where
X'=X, P'=P2, R' = if K 0 then C else R, K' j = K (j+1).
Correctness of the discrete step: pi' = pi*pi, rho' = pi^(bit t of k) * rho, all powers of one sigma, so they commute.

## Readout
After T = K loops `rho = sigma^k`. Row b of WU gives a value whose sign is R b with positive margin, so the logit gap
to any j is a sum of positive margins over differing bits, and at least one bit differs.
