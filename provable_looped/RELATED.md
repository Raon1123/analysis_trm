# Closest prior work (search of 30 Dec 2026)

**Bottom line.** The broad claim ("first trained transformer proved right on every input, at every size, far beyond
training") is **not new**. `LeeMarshall1113/weight-space-lab` (public v0.4, 21 Nov 2026) has Lean theorems that
gradient-trained softmax transformers are correct at every input length. The narrow claim (a trained *looped*
transformer, on a task needing *long-range* lookups, with the loop count set by the input) was not found in this search.

Everything below was opened: papers as arXiv PDFs (relevant sections, not cover to cover), repositories as clones. No Lean or Coq
project was rebuilt here; theorem statements and shipped logs were read. "Every size" is the authors' scope.

## The three papers we were given (all ids match their descriptions)

| Work | Weights | What is proved, and for which sizes | Proof |
|---|---|---|---|
| [2608.31067](https://arxiv.org/abs/2608.31067) Ito et al., *Universal Transformers for Circuit Computations* (280 parameters, looped) | Theorems 1-2: **hand-set**. Trained copies also exist | The hand-set model evaluates every valid, fully parenthesised Boolean expression of any depth. Trained models (depth 1-2 data; 10/10 arithmetic, 9/10 Boolean, 9/10 ListOps seeds) are only **tested**: 100% on 100 problems per depth, to depth 30, up to about 41k tokens. The authors say learned attention weights often differ from the construction, so the theorem does not cover them | Paper. Masked hard/linear attention, no softmax |
| [2610.25341](https://arxiv.org/abs/2610.25341) Viswanathan et al., *Formally Verified Autoresearch...Multi-Head Attention* | **None** (existence/expressivity) | How many heads a one-layer attention-only model needs for a Boolean function; exactly n for n-bit parity, every n. No trained or published weights | Lean 4 |
| [2410.18077](https://arxiv.org/abs/2410.18077) Shaw et al., *ALTA* (TMLR 2025) | **Compiled** from programs, including to looped transformers; trained copies compared by experiment | Length-invariant constructions for parity and addition. Its Theorems 1-2 concern whether a training set pins down the compiled MLP weights, not correctness of trained weights. Parity tests: train to length 20, test 21-40 | Paper / by construction |

## Closest other work, most threatening first

| Work | Trained? | Input sizes covered | Proof | How ours differs |
|---|---|---|---|---|
| **[weight-space-lab](https://github.com/LeeMarshall1113/weight-space-lab)** (rung 8 in v0.4, 21 Nov 2026; LayerNorm rungs v0.5-v0.6; DOI 10.5281/zenodo.24461265) | **Yes**, Adam, lengths 2-40; 19 of 20 fresh seeds proved | **Every length** in exact arithmetic with real softmax; to 65,535 tokens in a binary32 model | **Lean 4**, standard axioms. `trained_exact_all_lengths` covers the float32 weights exactly as trained; another theorem covers every change up to 2^-14 around the rounded weights | One block, **not looped**, width 8, 5 tokens. **Local** task: sum of the last two tokens mod 5 (later: max of the last two digits). The authors say "every length" means ignoring a long prefix, not long-range computation. Ours is looped, each token must find an arbitrary other token, and the answer depends on k. Theirs is stronger in having no size cap, a float model and a weight ball |
| **[verified-loopedwsp](https://github.com/MKTDAN/verified-loopedwsp)** (27-28 Nov 2026), on [LoopedWSP, 2612.41432](https://arxiv.org/abs/2612.41432) | **No**, written by an LLM | Every n x n maze, n <= 128 (16,384 tokens), 2n^2 loops; block lemma to 2^90 cells. The LoopedWSP paper has a paper proof below 10^40 cells | **Lean 4**, real softmax; float64 under 3 stated assumptions | Same shape of theorem (looped, softmax, global task, large sizes) but untrained weights. LoopedWSP reports gradient descent on its architecture solves 0% |
| **[lean-checked-network](https://github.com/teal-sea/lean-checked-network)**, RNN part (16 Oct 2026) | **Yes**, then integer weights | **Every length** (binary addition; trained on lengths 8-16) | **Lean 4**, finite state check plus induction | A threshold RNN, no attention. It predates all of the above for "trained network, every length, Lean" |
| Same repo, transformer part (22 Oct 2026) | **Yes**, then integer weights | Fixed size: all 12,769 pairs mod 113 | **Lean 4**, exact real softmax | One finite input size, not looped. Already has "trained, rounded, softmax, Lean, every input" |
| **[2402.11628](https://arxiv.org/abs/2402.11628)** Rodionov & Prokhorenkova, *Discrete Neural Algorithmic Reasoning* (ICML 2025) | **Yes**, with step-by-step hints | **Any graph size** (BFS, DFS, Prim, Dijkstra, MIS, eccentricity); CLRS test graphs of 64 nodes | Paper argument plus enumeration of finite states and attention scores; worked example is BFS | Already "trained, recurrent attention model, global algorithm, any size", but not proof-assistant checked, hard attention at inference, discrete state bottleneck |
| [1704.06611](https://arxiv.org/abs/1704.06611) Cai, Shin, Song (ICLR 2017) | **Yes** (recursive NPI, LSTM core) | Arbitrary size for addition, sorting, topological sort, under stated input assumptions | Paper argument plus running a finite verification set | Origin of "check finitely many cases, conclude all sizes" for trained nets. No transformer, no proof assistant |
| [2111.00600](https://arxiv.org/abs/2111.00600) Lan et al., *MDL RNNs* | Genetic algorithm, not gradients | Any length (a^n b^n, addition, ...) | Paper | RNN, no gradient training |
| [2406.11779](https://arxiv.org/abs/2406.11779) Gross et al., *Compact Proofs* (NeurIPS 2024) | **Yes**, 151 seeds | Fixed K (main K=4; 5, 10, 20 in the appendix) | Computer-evaluated accuracy lower bounds | Bounds, not zero errors; fixed length |
| [neural-net-coq-interp](https://github.com/JasonGross/neural-net-coq-interp) (2023) | **Yes** | Max of two numbers, all inputs | **Coq**, brute force in floats with a tolerance | Fixed length 2. Early proof-assistant check of a trained transformer |
| [verified-circuits](https://github.com/brian-naughton/verified-circuits), [certified-grokking](https://github.com/brian-naughton/certified-grokking) | **Yes** | 65,536 strings (Dyck, n=16); 12,769 pairs | Trained model: interval certificate in Python. Lean covers only the extracted circuit against the spec (all lengths) | The all-length theorem is about the circuit, not the trained weights |
| [Verified by Construction](https://github.com/lemonadesaltbagel/verified-by-construction) (Huang 2026) | **No**, hand-written | Fixed finite tasks, up to about 5x10^12 prompts | **Lean 4** | Untrained, no growth in size |
| [Spec2Weights, 2611.34711](https://arxiv.org/abs/2611.34711) | **No**, LLM-written MLP/CNN/RNN/GNN | Up to 10^16 inputs, or graphs up to a size bound | SMT, enumeration, induction; float32 | Not transformers, not trained, no proof assistant |
| [2502.16763](https://arxiv.org/abs/2502.16763) Back de Luca et al. (NeurIPS 2025) | Theorem about training (infinite-width NTK, ensembles) | Exact with high probability: binary permutations, addition, multiplication, SBN | Paper | Not about specific published weights or a transformer. Its "permutations" act on bit strings |
| [2511.07378](https://arxiv.org/abs/2511.07378) Huang et al.; [2505.23683](https://arxiv.org/abs/2505.23683) Wang et al. | Theorems about gradient descent | Length generalisation for state tracking with chain of thought; k-fold composition of permutations by O(log k)-depth transformers | Paper | About training procedures, not a published weight file. The second is the closest *task* theory |
| [2612.39772](https://arxiv.org/abs/2612.39772) Sun | **No**, hand-set | Unbounded (Turing completeness, linear attention) | **Lean 4** | Existence of weights |
| [2612.15632](https://arxiv.org/abs/2612.15632), [2610.24135](https://arxiv.org/abs/2610.24135) | **Yes**, looped | Multi-hop lookup (99.92% at 2,048 hops after 2-hop training); permutation traversal | Experiments only | Closest *empirical* neighbours: trained looped transformers following a permutation. Must be cited |

Limits from theory: [2603.02238](https://arxiv.org/abs/2603.02238) shows no computable length-generalisation bound exists for C-RASP
with two layers, so there is no general recipe; a proof for one weight file is not in conflict with that.
[2602.16473](https://arxiv.org/abs/2602.16473) verifies C-RASP programs with model checkers, not weights.

## Which wording is safe

**Not safe.**
- "First trained transformer proved right on every input", with or without "in Lean", "at every size" or "far beyond its
  training sizes": weight-space-lab did this at every length, after training on lengths 2-40.
- "First trained network proved at all lengths": teal-sea's RNN (Lean) and Cai et al. 2017 (paper argument).
- "First looped transformer with a machine-checked proof": verified-loopedwsp.
- "First trained model proved to run a global algorithm at any size": Discrete Neural Algorithmic Reasoning claims this
  without a proof assistant.
- "Every size" without the cap. With 64 loops our network is right for all items with distinct W-bit addresses if and only
  if W <= 1,442,094,760 (`LIMITS.md`). Two of the works above have no cap.

**Safe, if the final theorem says it, and worded as a search result:**
> "In a search on 30 December 2026 we found no earlier machine-checked proof that a gradient-trained *looped* (weight-tied)
> softmax transformer computes a *long-range* algorithm correctly on every input: here the k-th power of any permutation of up
> to N items, for every k < 2^64. Machine-checked every-length proofs exist for a trained one-block transformer on a
> last-two-tokens task (weight-space-lab) and for a trained RNN adder (teal-sea), and for a looped maze transformer whose
> weights were written rather than trained (verified-loopedwsp)."

The qualifiers carry the claim. Without "trained", verified-loopedwsp covers it; without "looped" and "long-range",
weight-space-lab does; without "transformer", teal-sea does; without "machine-checked" and "softmax", Discrete Neural
Algorithmic Reasoning does. The margin is thin: the nearest three works are repositories that appeared within the eleven
weeks before this search, so search again before publishing. State openly: exact real arithmetic or floats, any rounding or snapping after training, any supervision of
intermediate steps, and the assumption that item addresses are distinct.

## Searches

Web: Lean 4 verified trained transformer weights all inputs; machine-checked trained transformer exact weights all lengths;
compact proofs max-of-K; discrete neural algorithmic reasoning; Huang 2026 LLM-written transformers Lean; Spec2Weights;
certified-grokking 12769; gradient-trained transformer Lean every length rounded weights induction; permutation composition
pointer doubling looped transformer; neural programming via recursion verification set; NTK exact learning permutations;
trained transformer all lengths Coq/Isabelle/Lean; trained RNN automaton extraction Lean; trained looped/recurrent transformer
Lean permutation/addition/parity Dec 2026; trained transformer certificate finite state induction; GitHub Lean trained weights
"every length"; weight-space-lab; trained looped transformer Lean pointer jumping/reachability; "every input length" softmax
Lean long-range; verified trained addition any digits; permutation power by squaring transformer.
Reference lookup (`search_works`): two queries, nothing relevant (one returned unrelated titles, the other nothing).

Judged from search summaries only, not opened (clone and README fetch failed): `exlithos/lean-recurrent-looped-transformer`
formalises an architecture in Lean over the rationals; `Sed21/learning-in-cycles` studies which loop depths read out well.
Neither appears to prove trained weights correct.
The exact threshold in `LIMITS.md` had one dedicated search, which found bounds and general arguments
([2410.01104](https://arxiv.org/abs/2410.01104) on softmax dispersion, [2603.02238](https://arxiv.org/abs/2603.02238)) but no exact threshold.
That is too little to call it new.
Neural GPU and Tracr papers were not opened separately. Repository-only work is poorly indexed, so "not found" is weak evidence.
