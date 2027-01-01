# Proof design

`check_sound` (`PermPower/Sound.lean`): `check N w = true -> forall n <= 2^B, forall sigma : Perm (Fin n),
forall k < 2^K, N.Correct sigma k`. `check` is a plain Bool function on integers that the kernel evaluates
(no `native_decide`; axioms propext, Quot.sound, Classical.choice). The theorem is generic in the weights; the
trained numbers enter only through `check`. `PermPower/Model.lean` is the trusted statement and must not be changed.

## Files
- `Model.lean` the network over the reals (trusted). `Load.lean` weight file -> `Net` literal.
- `Check.lean` witness and check. `CertLoad.lean` certificate file -> `Witness` literal.
- `Softmax.lean`, `SoundForm.lean` (linear forms, clamp), `SoundMlp.lean`, `SoundAttn.lean`, `Sound.lean`: the proof.
- `Parts.lean` `prove_check ok net cert`: evaluates the check in blocks, one kernel theorem each.
- `mkcert.py` searches for the witness; without `--out` it only reports what stands in the way.

    import PermPower.Load
    import PermPower.Parts
    load_net net "../../weights/net.txt"
    load_cert cert "../../weights/cert.txt"
    prove_check ok net cert
    seal Net.Correct in    -- keeps the elaborator from unfolding the whole network
    theorem final : forall n <= 2 ^ net.B, forall (sigma : Equiv.Perm (Fin n)) (k : Nat),
        k < 2 ^ net.K -> net.Correct sigma k := ok.correct

## Invariant
After `t` loops write `pi = sigma^(2^t)`, `rho = sigma^(k mod 2^t)`. Item `i` has +-1 literals `X b`, `P b`, `R b`: bit b
of the names of `i`, `pi i`, `rho i`; and `K j`: bit `t+j` of `k`, which is -1 past the top because `k < 2^K`.
A state table gives every coordinate a linear form in these literals and a radius. The witness is a chain
S_0, ..., S_m: S_0 contains the input, step s maps S_s into S_{s+1}, and `loop` maps S_m into itself
(or there is no `loop` and m = T). Everything is an integer linear form in variables with values in [-1, 1]
(errors are variables too), so the bound for a form is the sum of its absolute coefficients.

## Attention
A head's role is p (target `j* = pi i`), r (`j* = rho i`) or junk (only bounded). For p and r,
`score(i,j*) - score(i,j) >= g * hamming(j, j*) - N0`; literals shared by all items (1, K) cancel. The n <= 2^B names are
distinct, so the weight off the target is at most `exp(N0) * ((1+exp(-g))^B - 1)`. The head's output is its value
form at the target, whose literals are again literals of `i`: p maps X, P, R to P, P2, C and r maps them to
R, C, S, with P2, C, S the names of `pi pi i`, `pi rho i = rho pi i`, `rho rho i`. The errors of the target's
coordinates become separate variables per head.

## MLP
Inputs of the hidden units are linear forms again. For every output coordinate the witness names a few literals; all
their signs are enumerated. Units that hardly move count as noise, units that stay in the linear part are added as
linear forms once and for all, the rest get a linear lower and upper bound of the clamp per sign pattern.
The result must lie in the next table, whose literals are X' = X, P' = P2, R' = (if K 0 then C else R),
K' j = K (j+1), K' (K-1) = -1.

## Readout
Row b of WU gives a value whose sign is R b, so every wrong candidate loses a positive amount per differing bit.
