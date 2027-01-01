# Sealed test data

Drawn: 2026-12-31 12:20:22 UTC (seed: 256 bits of fresh OS entropy, kept sealed).

Rule: scored once per candidate network, by an agent that did not train it.

The files are held outside this repository, in the custodian's directory `/root/sealed_perm_power`. Nobody opens them before scoring.

Record format of `.bin`: little-endian `uint32 n; uint64 k; uint32 sigma[n]`, repeated.
Record format of `.ans`: `uint32 (sigma^k)[n]`, same record order.

| file | records | bytes | sha256 |
|---|---|---|---|
| `n100.bin` | 200 | 82400 | `1fa1b3946cf278dfa9e65d7c85d2b0f552916033913e230c62b00c9bd1da4162` |
| `n100.ans` | 200 | 80000 | `1a3c041c516abc5f8c0931b6bc21bf3dccab5f4d5afa0c23fb2c5dcca6aad0c2` |
| `n10000.bin` | 20 | 800240 | `edbbf467958800aff58b880d7dbbfb5b1ad88295e8f99444cc38c496142330c0` |
| `n10000.ans` | 20 | 800000 | `c6a2fe0e20abd0864f7e550c475b7c9d6f7dd369e4f7998a65a4570a4a49f99a` |
| `n1000000.bin` | 3 | 12000036 | `f34c1cb2f8a4d29962df65fd1b1e0a65ab11e459ebdca0eb43566511a15f9b53` |
| `n1000000.ans` | 3 | 12000000 | `a6bed8f253c07241f8885de417f82a490984d4207c9f46aaeadfa7f4640c567b` |
| `structured.bin` | 3 | 12194340 | `16907ad6f471da94de5763afc5bb7609d9ef282cd33a870b8e5145b495b8e866` |
| `structured.ans` | 3 | 12194304 | `27e613d212d5eb02ab5f4b1ddad0e28d42166b1886bb7a8824d92e6cb14c1797` |
| `seed.txt` | - | 78 | `980ec038861c721953f34149541ef32a94e119f07002f3004f11d07cdd094c30` |
| `generate.py` | - | 3552 | `c9a49c57fabde69d78dcf19c23cff36f5985292e80d2f3780c883ebcdb9c1971` |

Before sealing, every `sigma` was checked to be a bijection, and the answers from cycle decomposition (Python integers) and from repeated squaring on arrays agreed on every record.

## Scoring

### Candidate `weights/full/net.txt`

Scored once, 2026-12-31 14:52:41 to 15:04:12 UTC, by the custodian, who did not train the network. No file was rerun.

- network sha256: `18e5485187cf924295d03f86b924a02a3778dded4e7e8f3b86a2f4a34f5661ab`
- checker binary sha256: `9dac1f1d3c1a9c2127c26ec7f13c858b6adf402da5176937a91e04f73d699a22` (`checkfile`, 2 threads, default engine choice)
- The sha256 of all four `.bin` and all four `.ans` files matched the table above, before and after the run.

| file | records | items | wrong | undecided | match with `.ans` |
|---|---|---|---|---|---|
| `n100.bin` | 200 | 20000 | 0 | 0 | 20000 / 20000 |
| `n10000.bin` | 20 | 200000 | 0 | 0 | 200000 / 200000 |
| `n1000000.bin` | 3 | 3000000 | 0 | 0 | 3000000 / 3000000 |
| `structured.bin` | 3 | 3048576 | 0 | 0 | 3048576 / 3048576 |
| total | 226 | 6268576 | 0 | 0 | 6268576 / 6268576 |

"Wrong" and "undecided" are the checker's own counts, against the expected answers it computes itself. The last column is a separate comparison: the custodian's script read the output bounds that the checker wrote in the same run, decoded each item's answer from the signs of its 20 output numbers (all strictly decided), and compared it with the sealed `.ans`. The bounds themselves come from the checker, so this comparison tests the expected answers and the final decision, not the checker's interval arithmetic.
