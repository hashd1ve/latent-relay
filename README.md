# A larger model can compose over a smaller model's reading, a check on back-patching, and three things that don't work

*hashd1ve*

**TL;DR.** On a synthetic multi-hop task with Qwen3 base models, no training anywhere:

1. **Qwen3-8B composes over Qwen3-1.7B's prefill states.** On the two-hop questions the 1.7B gets wrong (and
   the 8B gets right), the 8B answers 98 % of them from the 1.7B's states for the four relevant lines (95 % from
   the whole document), delivered through a closed-form linear map, never seeing the document's tokens.
   Random-map and shuffled-example controls sit at 11–15 % (chance 17 %). In a follow-up it still works from the
   1.7B's layer 24 of 28 with a ridge map (98 %; a pure rotation drops to 85 %). The small model holds the
   evidence; it fails at composing it. This saves no compute, and without an oracle to pick the lines it does
   not work (11–25 %).
2. **At full read, what limits latent composition is per-hop reliability, not depth** (shown for the 1.7B and
   8B), and reliability mostly rises with size: the chance-corrected 2-hop/1-hop ratio goes 0.29, 0.40, 0.60,
   0.72 from 0.6B to 8B, then 0.67 at 14B. The number of layers a hop costs is *not* constant across sizes
   (1.0–5.4).
3. **The back-patching metric of *Hopping Too Late* does not survive a noise control.** In their own setting
   (their dataset, filter, decoding and scoring, on Qwen3-8B-Base), random pushes of the same size "fix" 69 % of
   the failures under their any-pair rule, real back-patches 60 %. Most of the filtered "failures" turn out to
   be non-answers, not wrong answers. One setting, chosen on a dev split, does beat its matched noise on test.
4. **Three things that do not work as methods**, each with its criterion written before the numbers:
   compressing a document into one vector per fact; "lending depth" by writing a model's deep states back into
   its shallow layers; and delaying the question's attention to the document (its primary test passed, but it
   does not replicate on the 4B, it hurts three hops and other prompt formats, and blocking a different region
   helps almost as much).

None of this is a breakthrough. I am posting it because (1) contrasts with a recent negative result in a different
setup, (3) is a caution about a metric people cite, and the negatives may save someone a week.

## Setup

Documents of 18 invented facts in random order: six people, six companies, six cities, all names made up so
that nothing can come from the weights.

    Drelo Kaith works for Vounix Labs.
    Vounix Labs is headquartered in Tharsel.
    Drelo Kaith was born in Plimon.        <- the lure: a city tied to the person directly

Two-hop question: *In which city is the company that Drelo Kaith works for headquartered?* The question comes
before the facts and again after them; the answer is the argmax over the six cities' first tokens after the
cue. One forward pass, no chain of thought. Qwen3-1.7B-Base gets 44 % on the 300-example evaluation set (in a
100-example pilot, 41 %, picking the lure 43 % of the time); Qwen3-8B-Base gets 97 %.

**The relay.** The 8B runs `prefix + question + [slots] + question + cue` with the original position ids. Below
an injection layer the slots hold a placeholder token; at that layer they are overwritten with the 1.7B's
residual states for the document (or for a subset of lines), mapped by orthogonal Procrustes + scale or by
ridge regression, both closed form, fitted on separate calibration documents. Instrument checks: injecting the
true states reproduces the full forward exactly (|Δlogit| = 0).

**The evaluation set** is D\* = the examples the 1.7B gets wrong on *both* fact orders and the 8B gets right on
both (102 of 300), so "beats the small model" is not the bar; the controls are.

## 1. The larger model composes over the smaller model's states

Accuracy on D\* (chance 16.7 %; the 1.7B is 0 % here by construction). `plus` = the four relevant lines,
including the lure's; `all` = the whole document.

| sender → receiver layer | Procrustes, `plus` | ridge, `plus` | Procrustes, `all` | random map | other example's states |
|---|---|---|---|---|---|
| 5 → 6 | **98.0** | 99.0 | 95.1 | 11.8 | 12.7 |
| 9 → 12 | 94.1 | 98.0 | 89.2 | 12.7 | 11.8 |

Pre-registered reading at the pair chosen on 1-hop: +84 points over no injection [+78, +91], +86 over the random
map.

Early sender layers are close to lexical, so the obvious objection is that this is just text crossing a
rotation. Fixing the receiver at layer 9 and moving the sender deeper (a follow-up, not pre-registered):

| 1.7B layer (of 28) | 5 | 9 | 14 | 19 | **24** |
|---|---|---|---|---|---|
| ridge, `plus` | 98.0 | 99.0 | 97.1 | 98.0 | **98.0** |
| Procrustes, `plus` | 97.1 | 98.0 | 97.1 | 98.0 | 85.3 |

At layer 24 the 1.7B has done nearly all of its processing on a question it is about to get wrong, and a
logit lens on its answer position (blind before layer ~20) shows it holding the lure, never the right city, from layer ~21 on. Its
*document* states still let the 8B answer 98 %, with no trace of the lure (2 %). A pure rotation starts to lose
there; a general linear map does not.

**How this relates to prior work.** Patchscopes (Ghandeharioun et al., ICML 2024) patched Vicuna-7B states
into Vicuna-13B to *inspect* entity representations. Ramesh & Li (ICML 2025) send activations from LLaMA-3.2-3B
to LLaMA-3.1-8B through a map trained on C4. A recent preprint (arXiv 2606.03280) found that a learned linear map
from Pythia-160M into Pythia-410M fits well but does not help the receiver's multi-hop reasoning. The setups
differ (much smaller models, a learned map, a different task), so this is a contrast, not a refutation: with a
larger capability gap, the same family and tokenizer, a closed-form map, and evaluation restricted to the
sender's failures, the transfer does help.

**What it is not.** It is not a compute saving: the relay needs the relevant lines' states, and the sender cannot
pick them. Its own attention covers 23–33 % of the evidence tokens on two-hop questions, and that arm scores
11–25 % depending on the layer pair. Finding the second hop requires resolving the first, which is exactly what the small model fails at.
What the result gives is a diagnostic: for a small model's failure, it tells you whether the evidence was read
(here: yes, intact to the last layers) and the failure is at the readout.

## 2. Per-hop reliability scales; the layer cost of a hop does not stay constant

A depth meter: let the final question and cue first attend to the document at layer *L* (the document's own
states are untouched), sweep *L*, and take the breakpoint L50 where accuracy falls halfway to chance. The cost
of a hop is L50(h) − L50(h+1). A four-relation version of the task makes every answer a country, so 1, 2 and 3
hops are asked on the same 300 documents.

| model | layers | width | full read 1/2/3-hop | cost of a hop (layers) | a′2/a′1 |
|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 1024 | 93.7 / 39.3 / 18.3 | 1.0 | 0.29 |
| Qwen3-1.7B | 28 | 2048 | 90.3 / 46.0 / 22.7 | 4.5 | 0.40 |
| Qwen3-4B | 36 | 2560 | 95.3 / 63.7 / 36.0 | 1.2, 4.3 | 0.60 |
| Qwen3-8B | 36 | 4096 | 93.0 / 71.7 / 49.0 | 4.1, 5.4 | 0.72 |
| Qwen3-14B | 40 | 5120 | 94.3 / 69.0 / 50.3 | 2.3, 3.7 | 0.67 |

(a′ = chance-corrected accuracy.) Two readings; the second was a pre-registered test, the first is what the
curves show:

- **At full read neither the 1.7B nor the 8B is short of depth.** Their accuracy curves are flat for a long
  stretch: the 1.7B's two-hop score is the same whether the question sees the document from layer 0 or 9, the
  8B's from 0 to 18. What drops with each hop is how often a hop comes out right, and across the five sizes that
  improves in three of four steps (the 14B dips), so my pre-registered "reliability scales" only mostly holds.
- **The cost of a hop is not size-invariant.** With two models (1.7B and 8B) it looked like a constant 4–5
  layers; with five it ranges 1.0–5.4, and models of equal depth differ by about 3 layers with non-overlapping
  CIs. I had written the five-size test to catch exactly this coincidence, and it did.

This probably also explains why the "lend depth" intervention below fails: the 1.7B has ~15 layers of slack
on two-hop questions and still gets 46 %.

## 3. The back-patching metric of *Hopping Too Late*

Biran et al. (EMNLP 2024) introduced back-patching: write a hidden state from a later layer into an earlier
layer at the same position and rerun. They report that "in up to 66% of previously incorrect cases there
exists a back-patch that results in the correct generation of the answer", counting a case as fixed if **any** (source, target) layer pair produces the right answer, chosen per
case after the fact. There is no control patch.

I tested it twice. First in context, on the six-candidate task above: under the any-pair rule, a random push
of the same size as the real one (the target-layer state plus a random vector of norm ‖h_s − h_t‖) "fixes" 79 %
of the failures, real back-patches 18 %. Chance is high there (1/6), so I then reran **their own setting**:
their dataset (Wikidata two-hop queries like "the capital of the country of citizenship of Stephen Harper is")
and filter (both hops right in isolation, the composition wrong, both shortcut prompts wrong), their decoding
(10 greedy tokens) and scoring (an alias of the answer as a substring), their two positions, source layer above
target on a 12-point grid (66 settings per position). Qwen3-8B-Base, 111 filtered failures.

| position | real back-patch | same-size random push | another case's state |
|---|---|---|---|
| last token | 60.4 | **69.4** | 47.7 |
| last token of the first entity | 37.8 | 44.1 | 29.7 |

Real − noise at the last token: −9.0 points [−16.2, −1.8]. The real rate falls in the range they report for
LLaMA (32–66 %), and random pushes do better.

Reading the 111 unpatched outputs by hand explains it. Only about 14 are wrong answers ("the euro", "the
yuan"). Nearly all the rest are **not answers**: the model repeats the prompt ("The capital of the country of
citizenship of Bill…"), says "the same as the …", or turns it into a question ("in which country? The answer to
this question is"). The filter guarantees it knows both hops, so anything that knocks it out of echo mode lets
it say what it knows, and the metric counts that as a repair.

That does not make back-patching empty. With the setting chosen on a dev half and read on the test half
(pre-registered), writing the last token's layer-32 state back at layer 14 gives 25.0 % against 6.2 % for noise
at the same setting (+18.8 [+4.2, +33.3]). But a noise setting chosen the same way on dev reaches 20.8 % on test
(exploratory). The lesson is narrow: a best-of-N over layer pairs, per example, needs a matched perturbation
control, and in this prompt format a filter for "knows both hops, fails the composition" mostly selects
formatting failures. One model, not their LLaMAs: a model that echoes less would leave the metric less room.

## 4. What did not work

- **One vector per fact.** The state of the last token of each fact's object (18 vectors instead of 252 tokens):
  chance, for both models, at every layer, with or without the question in front. (One exception: with the
  question read first, all of the object's tokens at layer 18 give 61.7 % on one-hop questions, a relevance
  mark that vanishes when the document is read blind.) An exploratory two-vectors-per-fact variant (subject's and
  object's last tokens) was at chance in the easiest condition, so I stopped it there. What a receiver can read
  is the text, token by token. A plausible reason is that in-context
  binding runs through context-relative identifiers (Feng & Steinhardt, 2023): delete the subject's tokens and
  there is nothing in view for the question to match.
- **Lending a model depth by re-entering its own layers.** On the 1.7B's failures, the best back-patch chosen on
  a dev split is *worse* than a random push of the same size on the test split (−8 points [−15, −1]), and it
  drives the model to the lure; the setting chosen for overall accuracy gains +2.7 [0, +5.7], short of the 5 I
  required. My reading, untested: the deep state it writes back is already committed to the shortcut, and more
  depth repeats it.
- **Delaying the question's access to the document.** It looked like a +17-point win on the 14B in the sweep.
  On fresh data with the layer fixed in advance the primary test passes (+8.7 [+4.3, +13.0] on 14B, two hops)
  and the 8B replicates (+5.3), but the 4B does not (+2.7 [−1.0, +6.7]). It hurts three hops, falls apart when
  the question is not also written before the document (−10 to −34), and blocking a different region of the
  prompt helps almost as much (+6.7). A format interaction, not a method.

## Limitations

One model family with one tokenizer (the small Qwen3 models are distilled from the large ones), one synthetic
task with six entities per kind, base models, single forward pass, 300 examples per condition and one seed per
dataset. The relay result in particular may not transfer across families or tokenizers. The back-patching
check uses one model and 111 cases.

## Method and code

Every headline criterion was written in the lab notes before its numbers; follow-ups and exploratory checks are
marked as such, and where I changed an arm after seeing data (one oracle arm turned out to need no composition), the notes say so. Paired bootstrap CIs throughout.
The full lab notes, phase by phase with every criterion, are in [NOTES.md](NOTES.md); every result file they cite
is in [res/](res/).

## Reproducing

One container per phase on a single GPU (an NVIDIA DGX Spark here, about 3 h in total). `run.sh` runs
`relay.py PHASE` in a container image with torch 2.13 and transformers 5.19 (set `IMAGE`), with the Hugging
Face cache mounted and `HF_HUB_OFFLINE=1`, so download the Qwen3 Base models (0.6B to 14B) first.

    ./run.sh check                                   # instrument checks
    ./run.sh cross                                   # phases: pilot self cross lens facts backpatch depth dca hopping
    ./run.sh depth MODELS=Qwen/Qwen3-14B-Base TAG=depth_14B    # extra arguments become environment variables

    python3 analyze.py res/cross.json                # and analyze_bp, analyze_depth, analyze_sizes, boot_sizes,
    python3 analyze_hopping.py --show 5              # analyze_dca, analyze_hopping

Phase H needs the *Hopping Too Late* dataset (MIT licence) in this folder:

    curl -LO https://raw.githubusercontent.com/edenbiran/HoppingTooLate/main/datasets/two_hop.csv
