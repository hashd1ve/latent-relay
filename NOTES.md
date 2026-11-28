# Latent evidence relay: can a big model answer from a few residual states of a small model's prefill?

Opened 2026-11-28. The question (from a research proposal):

> When a small LM fails a multi-hop question that a larger LM answers, do the small model's **prefill-only**
> residual states contain enough evidence for the larger, frozen model to answer, after a **closed-form**
> map (orthogonal Procrustes + scale), **without the large model reading the document**?

Closest prior work and what it leaves open:

- Plato's Key (Hazy Research, 2026-11-25): one residual state, Procrustes + scale, factual recall that the
  recipient already knows (the fact lives in the recipient's weights). Median 41 % vs 55 % self-swap.
- Ramesh & Li, *Communicating Activations Between LM Agents* (ICML 2025): LLaMA-3.2-3B → 3.1-8B, sender does a
  single forward pass (no generation), last-token activation at layer 26 replaces the receiver's. Map trained
  by MSE on C4. No multi-hop, no analysis of cases the sender gets wrong.
- Cross-Model KV Cache Transfer (NVIDIA, arXiv 2608.03893): whole KV cache, per-head ridge, small → large.
- StateBridge (COLM 2026): Procrustes, but the sender's states come from a message it already generated.
- Added at write-up time: Patchscopes (Ghandeharioun et al., ICML 2024) patches Vicuna-7B states into
  Vicuna-13B to inspect entity representations, not to compose; and *A Negative Result on Cross-Model
  Activation Transfer* (arXiv 2606.03280): a learned linear map Pythia-160M → Pythia-410M fits well but does
  not help the receiver's multi-hop QA (one pair, one task, one depth, one map, as its authors note).

What is left: in-context multi-hop, a sender that only reads, a handful of positions, a closed-form map, and the
evaluation restricted to D* = {small wrong, large right}.

## The task

Synthetic, counterfactual, nothing the models can know. Each document has 6 people, 6 companies, 6 cities, all
invented, and 18 facts in random order:

    Drelo Kaith works for Vounix Labs.
    Vounix Labs is headquartered in Tharsel.
    Drelo Kaith was born in Plimon.        <- distractor: a city tied to the person directly
    ...

- 2-hop: *In which city is the company that Drelo Kaith works for headquartered?*
- 1-hop (same document, same target company): *In which city is Vounix Labs headquartered?*

The question appears before the facts (so the document is read query-conditioned) and again after them. The
answer is scored as the argmax over the six cities' first tokens after the cue `... is headquartered in`.
Chance is 1/6. No chain of thought anywhere: every arm answers in one forward pass.

Models: Qwen3-1.7B-Base (sender) and Qwen3-8B-Base (receiver), same tokenizer, so token *i* of one is
token *i* of the other.

## The relay

The receiver processes `prefix + question + [k slots] + question + cue`, with the **original position ids**.
The slots hold a fixed placeholder token for layers below the injection layer *l*; at the input of layer *l*
they are overwritten with the transferred residual states. The receiver never sees the document's tokens.

Position selections: `all_doc` (every document token), `oracle` (the tokens of the gold fact lines),
`oracle_last` (the last token of each gold line), `random_k` (as many random document tokens as `oracle`),
`attn` (top-k document tokens by the sender's own attention from the last position: no oracle).

## Phase A, the gate: self-relay 8B → 8B

Before asking whether the *small* model's states carry the evidence, ask whether the *large* model can use its
**own** states delivered this way. If it cannot, the design cannot answer the question for any sender: a
failure would be the cost of losing the early layers over the document (the relay's depth problem), not
the sender.

**Pre-registered criterion (written before any number):**

1. Instrument checks must pass first: a batched forward equals a single-sequence forward (relative error,
   because of Qwen's massive activations); injecting the true residuals into an unmodified sequence
   reproduces the full forward's answers exactly; `all_doc` at *l* = 0 reproduces the full forward.
2. **Gate passes** if `oracle` self-relay recovers ≥ 70 % of (L_full − L_noinject) on 2-hop at some injection
   layer ≥ 9 (a quarter of the depth). `shuffled` (another example's states) must sit at the floor, or
   the gate is void.
3. If the gate fails at every layer ≥ 9 with `all_doc` too, stop: the relay loses multi-hop by
   construction for this model, whoever the sender is.

## Phase B: 1.7B → 8B

Maps fitted on separate calibration documents (different entities, same templates), all positions but the
first 4 and massive-activation outliers. Arms: Procrustes + scale (`proc`), ridge (`ridge`, also closed form),
random semi-orthogonal with the same scale (`rand`), Procrustes with another example's states (`shuf`).

D* = 2-hop examples where the 1.7B is wrong **on both fact orders** and the 8B is right on both (the second
order guards against regression to the mean).

**Pre-registered criterion:**

- The layer pair is chosen on **1-hop** `proc_oracle` accuracy (not on D*), and D* is read at that layer.
- **Positive** if on D* the best of `proc_oracle` / `proc_attn` beats `noinject`, `shuf` and `rand`
  with paired 95 % CIs excluding 0, **and** reaches ≥ 50 % (chance is 16.7 %; the 1.7B is 0 % there by
  construction, so "better than the small model" is not the bar).
- **Strong** if it reaches ≥ 80 % on D* with `attn` (no oracle).
- Anything at the floor is a negative: the small model's prefill does not carry composable evidence in a form a
  rotation can deliver.

## Results

### Instrument checks (res/check.json)

- Batched vs single-sequence forward: relative L2 2.1e-3 at layer 18, argmax identical 16/16.
- Identity injection (the true layer-18 states written over the unmodified prompt's document): |Δlogit| = 0.
- `all_doc` relay at layer 0 (embeddings into the slots): |Δlogit| = 0, so slots, position ids and masks are
  right.

### Pilot (100 examples, 6 entities of each kind)

| | 1-hop | 2-hop | 2-hop: picks the birth-city lure |
|---|---|---|---|
| Qwen3-1.7B-Base | 97 | **41** | **43** |
| Qwen3-8B-Base | 99 | **99** | 1 |

The small model reads single facts perfectly and fails composition by taking the shortcut: the city tied to the
person directly. That is the regime the question needs.

### Phase A: self-relay 8B → 8B (200 examples, res/self.json)

Floor (`noinject`, `shuffled`, `random_k`, `oracle_last`): 13-19 % at every layer, chance is 16.7 %.

| injection layer | 1-hop `all_doc` | 2-hop `all_doc` | 2-hop `oracle` |
|---|---|---|---|
| 0 | 99.0 | 98.0 | 100 |
| 6 | 99.5 | 97.0 | 100 |
| 9 | 100 | 96.5 | 100 |
| 12 | 100 | 95.5 | 100 |
| 18 | 99.5 | **60.0** | 100 |
| 24 | 61.5 | **20.5** | 97.5 |
| 30 | 29.5 | 15.5 | 71.5 |

**A flaw in my own arm, found reading this table.** `oracle` holds the two gold lines and nothing else, so
exactly one city is in view and "name the city you can see" answers the 2-hop question without composing
anything. That is why it stays at 100 % at layer 18, where the whole document drops to 60 %. The gate as I
wrote it ("`oracle` ≥ 70 % at a layer ≥ 9") passes for a reason that says nothing about composition, so I do
not count it. Read with `all_doc`, which does need composition, the gate still passes at layers 9 and 12
(96.5 and 95.5 against a 98 ceiling and a 15.5 floor). For phase B I replaced `oracle` as the main arm by
`gold_plus`: the two gold lines **plus** the target's birth line (the lure city Y) and the line of the company
headquartered in Y. Two cities in view, and the shortcut points at the wrong one. This change was made after
reading phase A and before any phase B number.

**What phase A says on its own.** The second hop costs about six layers. If the receiver's question tokens
first see the document at layer 18, they can still retrieve one fact (99.5 %) but no longer chain two (60 %); at
24 one fact is going too. The document was read *knowing the question* (it comes first), and still its
positions did not pre-resolve the chain: the composition happens at the answer position, and it needs depth.
For the cross-model question this means only receiver layers ≤ 12 have headroom.

`gold_plus` self-relay (res/self_plus.json), the ceiling for phase B's main arm:

| injection layer | 0 | 6 | 9 | 12 | 18 | 24 | 30 |
|---|---|---|---|---|---|---|---|
| 1-hop | 100 | 100 | 100 | 99.5 | 100 | 72.5 | 45.5 |
| 2-hop | 100 | 100 | 99.5 | 98.0 | **80.0** | **40.0** | 27.0 |
| 2-hop, picks the lure | 0 | 0 | 0.5 | 2.0 | 20.0 | **59.5** | 66.0 |

When the 8B runs out of depth it does not fail at random: it takes **the same shortcut the 1.7B takes**
(the person's own city). Short on layers, the large model behaves like the small one.

### Phase B: 1.7B → 8B (300 examples, D* = 102, res/cross.json)

Whole set: 1.7B 44.3 % on 2-hop, 8B 97.0 %, `noinject` 17.0 %. Held-out fit of the maps (R²): Procrustes
0.54 / 0.67 / 0.67 / 0.69 for the four pairs, ridge 0.64 / 0.77 / 0.79 / 0.79, random rotation ≈ −0.7.

Accuracy on **D\*** (the 1.7B wrong on both fact orders, the 8B right on both). In brackets, how often it picks
the lure:

| sender:receiver layer | `proc_plus` | `proc_all` | `ridge_plus` | `proc_attn` | `proc_oracle` | `rand_plus` | `shuf_plus` |
|---|---|---|---|---|---|---|---|
| 5:6 | **98.0** [2] | 95.1 [3] | 99.0 | 25.5 | 100 | 11.8 | 12.7 |
| 9:12 | **94.1** [6] | 89.2 [4] | 98.0 | 10.8 | 100 | 12.7 | 11.8 |
| 14:18 | 49.0 [51] | 23.5 [40] | 57.8 | 12.7 | 97.1 | 13.7 | 12.7 |
| 19:24 | 30.4 [70] | 11.8 [39] | 36.3 | 11.8 | 87.3 | 13.7 | 12.7 |

Pre-registered reading: the pair chosen on 1-hop `proc_plus` is 5:6. On D*, `proc_plus` − `noinject` =
**+84.3 points [+77.5, +91.2]**, − `shuf_plus` = +85.3 [+77.5, +92.2], − `rand_plus` = +86.3 [+79.4, +92.2], at
98 %. **Positive.** The strong version (≥ 80 % with `attn`, no oracle) **fails**: 25.5 %.

What it means, and what it does not:

1. **The 8B composes from the 1.7B's reading.** On the 102 questions the 1.7B gets wrong, the 8B, given the
   1.7B's layer-5 or layer-9 states for the relevant lines through one rotation, answers 94-98 %. The
   rotation is doing real work: a random rotation with the same scale and another example's states both sit at
   the floor.
2. **But at layer 5 or 9 the small model has barely started.** Those states are close to lexical. That the
   lexical content of a text crosses a rotation between two Qwen3 sizes is the cheap part (the earlier
   unpublished experiment of mine found the same with a trained bridge). The 8B then does the reading-and-composing
   with 30 of its own 36 layers. This shows that the small model's *first third* is a sufficient reader, not
   that it "represents what it cannot reason about".
3. **The cross-model loss grows with depth, and it grows towards the lure.** Against the self-relay ceiling at
   the same receiver layer (different sample, so only approximate): 100 → 98, 98 → 94, 80 → 49, 40 → 30. At the
   deep pairs the transferred states push the 8B to the person's own city 51-70 % of the time on D*. That is
   confounded with the receiver's own lack of depth (it does the same with its own states, 20-60 %), which is
   what phase B2 separates.
4. **Single facts cross at every depth; composition does not.** `proc_oracle` (one city in view) stays at
   87-100 % even at 19:24. This is the Plato's Key regime, and it holds. What breaks is the chain.
5. **The sender cannot pick its own evidence.** Its last-position attention covers 23-33 % of the `gold_plus`
   tokens on 2-hop, at every depth (on 1-hop it reaches 61 % of the gold line by layer 19). This is the
   circularity predicted in the critique: finding the second-hop line requires resolving the bridge entity,
   which is exactly what the small model fails at. Without an oracle, the relay has no way to cut the number of
   positions.
6. Ridge beats Procrustes slightly everywhere (R² and accuracy). Both are closed form.

### Phase B2: receiver fixed at layer 9, sender deeper and deeper (res/cross_b2.json)

Point 3 mixes two things: how far the *sender* has processed and how many layers the *receiver* has left.
Fixing the receiver at layer 9 (self-relay ceiling there: 99.5 % for `gold_plus`, 96.5 % for `all_doc`)
separates them. Same 300 examples, same D* (102).

| sender layer (of 28) | `ridge_plus` D* [lure] | `proc_plus` D* [lure] | `ridge_all` D* | `proc_all` D* | `shuf_plus` D* |
|---|---|---|---|---|---|
| 5 | 98.0 [2] | 97.1 [3] | 95.1 | 94.1 | 11.8 |
| 9 | 99.0 [1] | 98.0 [2] | 96.1 | 96.1 | 12.7 |
| 14 | 97.1 [3] | 97.1 [3] | 94.1 | 95.1 | 13.7 |
| 19 | 98.0 [2] | 98.0 [2] | 91.2 | 94.1 | 14.7 |
| **24** | **98.0 [2]** | 85.3 [15] | **93.1** | 58.8 | 10.8 |

Held-out R²: ridge 0.63-0.65 at every sender depth; Procrustes falls from 0.54 to 0.39 at layer 24.

**The decline in phase B was the receiver's depth, not the sender's states.** The 1.7B's document states at
layer 24 of 28, after it has done nearly all of its processing on a question it is about to get wrong, still
let the 8B answer **98 %** of D* with a ridge map (+87.3 points over `shuf_plus`, CI [+80.4, +93.1]), and 93 %
from the whole document. They carry no trace of the lure (2 %). A pure rotation starts losing at that depth
(85 %, 59 % on the whole document); a general linear map does not.

### The probe: does the 1.7B know the answer and not say it? (res/lens.json)

Logit lens of the 1.7B on its own last position (final norm + unembedding, restricted to the six cities), the
same 300 examples:

| layer | 0-19 | 20 | 21 | 22 | 25 | 27 | output |
|---|---|---|---|---|---|---|---|
| D*: right city | 12-22 | 23 | 15 | 18 | 15 | 11 | 2 |
| D*: lure | 13-21 | 23 | 30 | 45 | 53 | 60 | 70 |
| 1.7B right (n=133): right city | 16-23 | 44 | 46 | 64 | 71 | 68 | 95 |

The lens is blind before layer ~20 (chance in both groups), so this says nothing about the early layers. From
layer 20 on, where it reads well when the model is right, the answer position on D* holds **the lure, never the
right city**. (This run used SDPA instead of eager attention; the 1.7B's 2-hop accuracy reads 43.0 here and
44.3 in phase B, near-ties flipping.)

## Verdict

| question | answer |
|---|---|
| Can a frozen 8B answer 2-hop questions the 1.7B gets wrong, from the 1.7B's prefill states alone, through a closed-form map, without reading the document? | **Yes.** 94-99 % on D* (chance 17 %, controls 11-15 %), with the tokens of 4 oracle-selected lines or with the whole document. |
| Does it hold for the sender's *late* states, after it has made up its mind? | **Yes, with ridge**: layer 24 of 28, 98 %. Procrustes degrades there. |
| Does the 1.7B "know" the answer it does not give? | **No**, as far as the lens can see: its answer position holds the lure from layer ~21. What it holds is the **evidence**, at the document positions, intact and legible to a larger model. |
| Can the relay cut the receiver's positions without an oracle? | **No.** The sender's own attention finds 23-33 % of the evidence tokens on 2-hop, and that arm sits at 11-25 %. Finding the second hop requires resolving the first. |
| Is it better than giving the 8B the selected lines as text? | **No.** Layer-0 self-relay *is* the text, and it scores 100 %. With an oracle, text is as good and needs no sender; without one, there is nothing to select with. |
| Where does the 8B's own limit sit? | Composition needs depth at the answer position: about six layers per hop. Starting at layer 18 it keeps single facts but loses chains, and it then takes **the same shortcut as the 1.7B**. |

So, to the question the review ended on ("can a model represent what it cannot reason about?"): here, yes,
in the narrow and literal sense. The small model's document representation is complete, survives to its
last layers without being bent towards its wrong answer, and a bigger model can compose over it. Its failure
is localised to the readout: composing two hops at the answer position, which it does not have the depth or
the circuitry for. No trace of a hidden right answer it fails to say.

What this does **not** support is the engineering story. The part that would save compute (send a few
vectors instead of the document) needs a selector, and the small model cannot select the evidence for a
question it cannot answer. And the part that works is not much more than the text: what crosses is the
document's content, which the 8B could have read itself.

Limits: one family (Qwen3, same tokenizer, the small ones are distilled from the large), one synthetic task
with 6 entities per kind, 2 hops, base models, single forward pass with no chain of thought, one seed per
dataset. The self-relay table and phase B use different samples, so their comparison is approximate.

## Phase C: one vector per fact?

The only route from here to something useful. Every line ends with its object (`... works for Vounix Labs.`,
`... is headquartered in Tharsel.`, `... was born in Plimon.`). If the state of the object's **last token**
carries its binding (which company *this* city is the headquarters of), a document compresses to one vector per
fact: 18 vectors instead of ~200 tokens, no training.

Selections: `obj_last` (the last token of each line's object: 18 vectors) and `obj_all` (all the object's
tokens). The text control is free: injection at layer 0 *is* the text, and the bare object tokens cannot carry
the binding ("Tharsel" alone does not say whose headquarters it is), so layer 0 must sit near chance. Phase A's
`oracle_last` (the period token) already sat at the floor, so the period is not where a sentence is summarised.

A second condition, needed for this to be a compression and not a query-specific handoff: the sender reads the
document **blind**, without the question in front (`blind`), as well as conditioned on it (`cond`, as in A and
B). Same 300 examples as phase B, so D* is the same 102.

**Pre-registered criterion (before any number):**

- Layer 0 `obj_last` must be ≤ 30 % on 1-hop, or the control is broken.
- **Bindings are in the vector** if self-relay `obj_last`, `blind`, reaches ≥ 80 % on 1-hop at some layer.
- **A document compresses to its facts** if, in addition, 2-hop `blind` `obj_last` reaches ≥ 70 %, and
  1.7B → 8B (ridge, receiver at layer 9) reaches ≥ 70 % on D*.
- 1-hop working with 2-hop failing would mean the bindings are stored but the receiver cannot chain over them.

### Result: no. The object's state does not carry whose object it is (res/facts.json)

18 vectors (`obj_last`) or ~74 (`obj_all`) out of 252 document tokens. Self-relay over injection layers
0 / 6 / 9 / 12 / 18; 1.7B → 8B with ridge from sender layers 9 / 14 / 19 / 24 into receiver layer 9. Chance is
16.7 %.

| | 8B reading the text | self `obj_last` | self `obj_all` | 1.7B→8B `obj_last` | 1.7B→8B `obj_all` |
|---|---|---|---|---|---|
| cond, 1-hop | 100 | 14-17 | 12-16, **61.7 at layer 18** | 16-17 | 15-17 |
| cond, 2-hop | 97.0 | 17-18 | 15-21 | 17-18 | 16-18 |
| blind, 1-hop | 100 | 16-17 | 17-18 | 17-18 | 16-18 |
| blind, 2-hop | 81.7 | 14-18 | 12-17 | 15-16 | 15-18 |

The layer-0 control behaves (≤ 17.3 %), and so does every other cell: **at chance**, with both models, at
every layer, with the question in front or not. By the pre-registered criterion: **the bindings are not in the
vector.**

The single exception confirms it rather than contradicts it. With the question read first, at layer 18, the
object tokens let the 8B answer 61.7 % of 1-hop questions. Read blind, the same cell is 18.3 %. What the
conditioned reader had put there was not "Tharsel is Vounix Labs' headquarters" but "Tharsel is the answer
to the question I was asked": a relevance mark, written by a reader that already knew the question. It does
not happen on 2-hop (21 %), where marking the answer would require having composed the chain.

A likely reason (not tested here): in-context binding is reported to work through identifiers relative to the
context (Feng & Steinhardt 2023), not through content. To match "Vounix Labs" in the question with its city,
the receiver would need the company's own tokens in view, carrying the matching identifier. Delete them and,
whatever the city's state carries, there is nothing in view to match it against.

Two side results:

- **Reading with the question first matters to the 8B too**: 97.0 % on 2-hop conditioned, 81.7 % blind (the
  1.7B: 43.0 against 33.0). The conditioned reading is doing part of the work.
- The 61.7 % above is the only case in this whole study where a document state carried something about the
  question. It is query-specific, so it is no use for a reusable compression. It also needs the city's
  *first* token, which `obj_all` includes and `obj_last` does not: that first token is the one the answer is
  scored on, so the mark sits on the very token the receiver has to copy.

### Exploratory follow-up: two vectors per fact (res/facts_so_partial.log)

Not pre-registered. If the receiver finds the company by matching names, the last token of the *subject*
(which in an LM tends to gather a multi-token name) plus the last token of the object might be enough: 36
vectors instead of 252 tokens. Run in the easiest condition first (question in front, 1-hop, the 8B's own
states), which is the ceiling for everything else:

| injection layer | 0 | 6 | 9 | 12 | 18 |
|---|---|---|---|---|---|
| `subj_obj_last`, cond, 1-hop, self | 18.0 | 16.7 | 17.7 | 16.7 | 18.0 |

Chance everywhere (1.7B → 8B at 9:9: 18.7). I stopped the run there: the remaining conditions cannot beat
their own ceiling. With the four whole lines (`gold_plus`) the same question is at 100 %; with their two
edge tokens, at chance. **What the receiver reads is the text, token by token**: the facts are legible to
it only as long as the tokens that spell them out are present.

## Phase D: lending the small model depth at the answer, without tokens (`backpatch.py`)

Phases A-B say the 1.7B reads the document fine and fails at composing two hops at the answer, and that the
8B, short of depth, fails the same way. So: give the 1.7B's answer more depth by re-entering its own layers.
Record the state of a position at a deeper layer *j* and write it back into the same position at a shallower
layer *i* (< *j*); the rest of the pass is normal, so that position gets *j − i* extra layers.

Prior work and what it leaves open:

- *Hopping Too Late* (Biran et al., EMNLP 2024) does this ("back-patching") on **parametric** two-hop queries
  (no context), at the first-hop entity token and the last token. Its "up to 66 % of failures fixed" counts an
  example as fixed if **any** of the layer pairs gives the right answer, chosen per example after the fact;
  no control patches, no harm measured, and the authors say it is not a practical method.
- *Cross-Loop Query Handoff* (2026, Ouro looped models) includes a dense control on **Qwen3-1.7B-Base** itself:
  patching attention queries from deeper layers rescues at most 8.9 points [3.9, 15.1]. That is the prior
  to beat, and it is low.
- DiscoLoop (2026): a training-free fix at the bridge position, but in looped models trained from scratch.

What is new here: in-context two-hop with a lure, the whole residual, three positions, layer pairs chosen on a
**dev split** and read on a **test split**, perturbation-matched controls, and harm on the cases already right.

Design. Same task and prompts (question first). Dev: seed 5, 300 examples. Test: seed 3, the phase B set
(D* = 102). Positions: `t2` (last token), `t1` (last token of the question's entity inside the answer cue, the
analogue of Biran's first-hop token), `cue` (every token of the answer line). Layer pairs: *j* ∈ {6, 9, 12, 15,
18, 21, 24} of 28, *i* ∈ {0, 3, …} below *j* (35 pairs). Controls at every (position, *i*, *j*): `noise` (the
layer-*i* state plus a random vector of norm ‖h_j − h_i‖, the same size of push in a random direction) and
`shuf` (another example's layer-*j* state).

On D* the unpatched model is 0 % by construction, and *any* push off the lure lands on a random city ~17 % of
the time, so the bar is the controls, not zero.

**Pre-registered criterion:**

- **Mechanism**: the (position, *i*, *j*) that is best on dev D-failures, read on test D*, beats `noise` and
  `shuf` at the same setting by ≥ 15 points, paired 95 % CI excluding 0.
- **Practical**: the setting that is best on dev **overall accuracy** raises test 2-hop overall accuracy by
  ≥ 5 points over unpatched (paired CI excluding 0) without costing more than 2 points on 1-hop.
- Also reported, not a criterion: Biran's any-pair metric for `real` and for `noise`, to see how much of it is
  selection.

### Result: no. Re-entering its own layers does not lend the small model depth (res/backpatch.json)

Instrument: the answer line rerun on the cached prefix reproduces the full forward on 294-300 of 300 per
split (the misses are near-ties flipping in bf16; max |Δlogit| 0.36-0.47). Unpatched: dev 2-hop 35.7 %, test
2-hop 43.0 %, test 1-hop 99.3 %. Test D* here: 100 examples (phase B's 102 minus two that flip to right under
SDPA).

| | setting chosen on dev | test D*: real | noise | shuf | real − noise |
|---|---|---|---|---|---|
| **Mechanism** (best on dev failures) | `cue`, 21 → 0 | **5.0** (lure 70) | 13.0 | 6.0 | **−8.0 [−15.0, −1.0]** |

| | setting chosen on dev | test 2-hop overall | vs unpatched | test 1-hop |
|---|---|---|---|---|
| **Practical** (best on dev overall) | `t1`, 21 → 12 | 45.7 | **+2.7 [+0.0, +5.7]** | 99.3 (±0) |

Both criteria fail. The mechanism setting is *worse than a random push of the same size*, and it drives the
model to the lure (70 %). The practical one is the only hint of anything: re-entering the deep state of the
question's entity token (`t1`, Biran's first-hop position) earns 2.7 points, short of the 5 required, with
the CI touching zero; on the grid, `t1` is also the only position where real beats noise on D* (by 2-6
points). That fits *Hopping Too Late*'s story (the bridge resolves late at the first-hop token), but the
effect is small, as the Ouro paper's dense control on this same model found (≤ 8.9 points).

**The any-pair metric is mostly selection.** Counting an example as fixed if *any* of the 35 layer pairs gives
the right city (Biran's metric):

| position | real | noise | shuf |
|---|---|---|---|
| `t2` (last token) | 18.0 | **79.0** | 18.0 |
| `t1` | 7.0 | 8.0 | 5.0 |
| `cue` | 22.0 | **74.0** | 29.0 |

With six candidates, random pushes off the lure find the right city in 79 % of the failures, four times as
often as the real back-patch. Biran et al. generate open-ended text, where a random push is far less likely
to land on the right entity, so their numbers are not inflated by this much; but with no control the metric
cannot tell repair from perturbation, and here it would have told the opposite story. (Phase H tested the
"not by this much" in their own setting: wrong, noise beats real there too.)

**Why it fails, and what that says.** The lens (phase B) showed the 1.7B's answer position committing to the
lure from layer ~21. Writing that deep state back lower down gives the model more depth to do **the same
thing again**: it amplifies the shortcut instead of composing. So the asymmetry is real: the 8B with its depth
cut behaves like the 1.7B, but the 1.7B given extra depth from its own layers does not behave like the 8B.
What the 1.7B lacks is circuitry, not just layers.

## Phase E: a depth meter (`depth.py`)

Documents now have four relations, 24 facts: works for (person → company), headquartered in (company →
city), located in (city → country), born in (person → city, the lure path). Every answer is a country, so 1, 2
and 3 hops are asked on the same documents with the same six candidates:

- 1-hop: *In which country is Tharsel?*
- 2-hop: *In which country is the headquarters of Vounix Labs?*
- 3-hop: *In which country is the headquarters of the company that Drelo Kaith works for?* (lure: the country
  of the city Drelo Kaith was born in)

Meter: the `all_doc` relay of phase A (the model's own states for the whole document, the question tokens
first see the document at layer *L*), swept over *L*, for both Qwen3-8B-Base and Qwen3-1.7B-Base, 300
documents (seed 7).

**Pre-registered readings:**

- Breakpoint *L50(h)*: the first injection layer where *h*-hop accuracy falls below the midpoint between the
  model's full-read accuracy and chance. The cost of a hop is *L50(h) − L50(h+1)*. "Constant per hop" if the
  two differences (1→2, 2→3) agree within one grid step (3 layers).
- **Small = truncated large**: take the 8B at the injection layer where its 2-hop (and 3-hop) accuracy is
  closest to the 1.7B's full read. The hypothesis holds if their per-example errors agree well beyond chance
  (Cohen's κ ≥ 0.3) **and** they depend the same way on the order of the facts in the document (same sign of
  the effect of the chain being written in forward order). κ near 0 means different failures that happen to
  have the same rate.

### Result (res/depth.json, `analyze_depth.py`)

Accuracy by injection layer *L* (the question first sees the document at *L*). Chance 16.7 %.

| | full read | L50 | curve (layer: accuracy) |
|---|---|---|---|
| 8B, 1-hop | 93.0 | **26.4** | 0:93 · 12:95 · 18:94 · 21:82 · 24:72 · 27:50 |
| 8B, 2-hop | 71.7 | **22.3** | 0:72 · 12:75 · 15:78 · 18:75 · 21:52 · 24:34 |
| 8B, 3-hop | 49.0 | **16.9** | 0:49 · 9:47 · 12:44 · 15:39 · 18:30 · 21:21 |
| 1.7B, 1-hop | 90.3 | **19.5** | 0:90 · 9:87 · 12:83 · 14:78 · 16:68 · 19:56 · 21:47 |
| 1.7B, 2-hop | 46.0 | **15.0** | 0:46 · 9:45 · 12:42 · 14:36 · 16:26 · 19:23 |
| 1.7B, 3-hop | 22.7 | n/a | at chance at every layer (lure 29 %) |

**1. A hop costs about 4-5 layers, in both models.** 8B: 26.4 → 22.3 → 16.9, so 4.1 and 5.4 layers per hop
(constant within the pre-registered grid step). 1.7B: 19.5 → 15.0, 4.5 layers. The cost is about the same
in absolute layers although the models have 28 and 36. (Phase A's chain, person → company → city, cost about
6 in the 8B, so the number depends on the relations, but not visibly on the model.)

**2. At full read neither model is short of depth.** Both curves are flat for a long stretch: the 1.7B's
2-hop accuracy is the same whether the question sees the document from layer 0 or from layer 9 (46 → 45), and
the 8B's from 0 to 18 (it even rises, 72 → 78). If depth were what limited them, taking early layers away would
hurt at once. It does not. What falls with each hop at full read is **reliability per hop**: 8B 93 → 72 → 49
(× 0.77, × 0.68); 1.7B 90 → 46 → 23 (× 0.51, × 0.49, the last one being chance).

**3. This is why phase D could not work.** The 1.7B has 15 layers of slack on 2-hop and still gets 46 %;
lending it more of its own layers adds slack it already has. The gap between the sizes is not in how many
layers a hop takes, but in how often a hop comes out right.

**Small = truncated large? Half.** (8B at the injection layer whose accuracy is closest to the 1.7B's full
read: layer 21 for both 2- and 3-hop.)

| | κ (correct/wrong) | same wrong country when both wrong | forward-order effect, 1.7B | 8B truncated | 8B full |
|---|---|---|---|---|---|
| 2-hop | **0.30** [0.20, 0.41] | 41 % (chance 20 %) | +30.4 | +35.6 | +25.1 |
| 3-hop | 0.28 [0.15, 0.41] | 41 % | **+0.7** | +18.5 | +18.8 |

On 2-hop it passes the pre-registered bar, barely: κ = 0.30, against 0.40 for the 8B compared with its own
truncation, and the same strong preference for chains written in forward order. But that preference is shared
by the full 8B too, so it marks the task's difficulty rather than a shared failure mode. On 3-hop it fails:
κ just under the bar, and the 1.7B has no order effect at all. It is not composing a degraded chain; it is
guessing.

Taken together: the 8B truncated fails for **lack of depth**; the 1.7B fails for **lack of reliability** at
each hop, with depth to spare. They overlap on which examples are hard because the same examples are hard for
everyone (chains written backwards), not because they fail the same way.

## Phase F: the meter across five sizes

Same documents (seed 7), same prompts, same meter, for Qwen3-0.6B, 1.7B, 4B, 8B and 14B (Base). Qwen3 gives a
natural experiment on depth vs width: 0.6B and 1.7B both have 28 layers (width 1024 vs 2048), 4B and 8B both
have 36 (2560 vs 4096), 14B has 40 (5120).

Literature check (2026-11-28): latent multi-hop is known to be depth-bound in principle, and with parametric
facts the first hop improves with scale while the second stays flat (Yang et al. 2024); the bridge becomes
decodable later the deeper the hop (Layer-Order Inversion, 2026). I found no measurement of the **layer cost
of a hop across model sizes with the evidence in context**.

**Pre-registered readings:**

- **Hop cost is size-invariant** if every measurable cost (L50(h) − L50(h+1)) lies within ±1.5 layers of the
  five-model mean, and the two same-depth pairs differ by ≤ 1.5 layers.
- **Reliability scales** if the chance-corrected ratio a′(2-hop)/a′(1-hop) at full read (a′ = (a − 1/6)/(5/6))
  increases with parameter count in at least four of the five ranks.
- If the cost tracks depth or width instead, or reliability does not rise with size, the phase-E story is a
  coincidence of two models.

### Result (res/depth_*.json, `analyze_sizes.py`, `boot_sizes.py`)

| model | layers | width | full 1/2/3-hop | L50 1/2/3 | cost 1→2 [95 % CI] | cost 2→3 | a′2/a′1 |
|---|---|---|---|---|---|---|---|
| 0.6B | 28 | 1024 | 93.7 / 39.3 / 18.3 | 17.9 / 16.9 / – | 1.0 [−0.6, 2.3] | – | 0.29 |
| 1.7B | 28 | 2048 | 90.3 / 46.0 / 22.7 | 19.5 / 15.0 / – | 4.5 [3.3, 5.7] | – | 0.40 |
| 4B | 36 | 2560 | 95.3 / 63.7 / 36.0 | 23.3 / 22.1 / 17.8 | 1.2 [0.2, 2.4] | 4.3 [2.6, 6.5] | 0.60 |
| 8B | 36 | 4096 | 93.0 / 71.7 / 49.0 | 26.4 / 22.3 / 16.9 | 4.1 [3.3, 4.9] | 5.4 [3.8, 6.6] | 0.72 |
| 14B | 40 | 5120 | 94.3 / 69.0 / 50.3 | 26.2 / 23.9 / 20.2 | 2.3 [1.8, 2.8] | 3.7 [2.7, 4.7] | 0.67 |

- **Hop cost is size-invariant: no.** Costs range 1.0-5.4 (max deviation 2.26 against ±1.5), and the
  same-depth pairs differ by 3.5 and 2.9 layers with non-overlapping CIs. Phase E's "4-5 layers in both" was the
  coincidence the criterion warned about. What the curves show instead: at equal depth, the narrower model's
  **1-hop** breaks earlier (it needs more layers for a single lookup), while the 2-hop breakpoint sits at about
  the same layer (28-layer models: 15-17; 36-layer: 22).
- **Reliability scales: mostly.** a′2/a′1 rises 0.29 → 0.40 → 0.60 → 0.72 and dips to 0.67 at 14B: three of four
  steps. But see the next point, which is why the 14B's full read undersells it.

**The surprise: delaying the question's access to the document helps, more with size.** Best late-entry
accuracy against the normal full read (paired bootstrap; the best layer is chosen after the fact, so this is
optimistic and needs a fresh test):

| | 2-hop full | best late entry | gain | 3-hop gain |
|---|---|---|---|---|
| 0.6B | 39.3 | 44.0 (L = 12) | +4.7 [+0.3, +9.0] | +2.0 |
| 1.7B | 46.0 | 46.3 | +0.3 | −1.3 |
| 4B | 63.7 | 71.0 (L = 15) | +7.3 [+3.3, +11.3] | +1.7 |
| 8B | 71.7 | 77.7 (L = 15) | +6.0 [+2.0, +10.3] | +1.0 |
| **14B** | **69.0** | **86.3** (L = 15; 86.0 at 18) | **+17.3 [+12.7, +22.3]** | **+6.3 [+2.3, +10.7]** |

In the relay, the document's own states are untouched from layer *L* up; the only change is that the final
question and answer cue do not attend to the document below *L*. So for the larger models, **early-layer
attention from the question to the document hurts composition**.

## Phase G: delayed context access, as a clean intervention (`dca.py`)

No relay, no placeholders: an attention mask, per layer, that blocks the final question and answer cue from
attending to the document's tokens in layers < *L*; everything else is the normal forward pass. Prefix cached
once per example; the question region rerun for every arm.

Fresh documents (seed 11, 300), the four-relation task. *L* fixed in advance from phase F: **15** for 4B, 8B
and 14B. Two formats: `cond` (question before and after the facts, as so far) and `blind` (question only after).

Arms: `full`; `mask@L` for L ∈ {3, 6, 9, 12, 15, 18, 21, 24} (dose); `maskpre@15`, blocking the **prefix**
(instruction and first question) instead of the document, same layers (is it about blocking anything?).

**Pre-registered criterion:**

1. **Primary**: 14B, `cond`, 2-hop: `mask@15` − `full` ≥ +8 points, paired 95 % CI excluding 0.
2. **Replication**: 8B and 4B, `cond`, 2-hop: `mask@15` − `full` > 0, CI excluding 0.
3. **Specificity**: `maskpre@15` gives at most half of the `mask@15` gain on the 14B.
4. **No harm**: 1-hop `mask@15` − `full` ≥ −2 points on all three.
5. **Secondary**: 14B, `blind`, 2-hop: `mask@15` − `full` > 0, CI excluding 0.

### Result: real but narrow, and not what it looked like (res/dca_*.json, `analyze_dca.py`)

Instrument: the cached `full` arm reproduces the plain forward on 16/16 for every model.

`mask@15` − `full`, paired 95 % CI (fresh documents, seed 11):

| | 14B | 8B | 4B |
|---|---|---|---|
| cond, 1-hop | −2.0 [−4.0, 0.0] | −0.3 | +2.0 |
| **cond, 2-hop** | **+8.7 [+4.3, +13.0]** | **+5.3 [+1.7, +9.0]** | +2.7 [−1.0, +6.7] |
| cond, 3-hop | −5.0 [−9.3, −0.7] | −12.0 | −3.0 |
| blind, 2-hop | **−10.3** [−16.3, −4.3] | −28.3 | −26.3 |
| blind, 3-hop | −34.0 | −28.0 | −18.0 |
| `maskpre@15`, cond, 2-hop | +6.7 [+2.3, +11.0] | +3.7 | +4.0 |

Criterion: 1 (primary) **pass**; 2 (replication) pass for the 8B, **fail** for the 4B; 3 (specificity)
**fail**: blocking the prefix instead of the document gives +6.7, more than half of +8.7; 4 (no harm on
1-hop) pass; 5 (blind format) **fail**, and badly.

So the phase F effect replicates on fresh documents for 2 hops in the conditioned format, and only there. With
3 hops it hurts. Without the question in front of the facts it is a disaster: the final question has to do
all the retrieval itself, and taking its early layers away costs 10-34 points. And blocking a different
region (the instruction and the first copy of the question, which includes the first token, the attention
sink) helps about as much, which rules out the reading "early attention to the document interferes".

The most likely reading, which I have not tested: in the conditioned format, the document has already been
read with the question in mind (phase C showed that reader leaving relevance marks on the answer's tokens),
and the second copy of the question mostly has to *pick up* that work. Perturbing how the second copy
spends its early layers changes how it picks it up, and for 2 hops that happens to help. It is an
interaction with this prompt format, not an inference trick.

A side curiosity, not pre-registered: `maskpre@15` helps 1-hop in all three models (+3.7, +6.7, +4.7, CIs
excluding 0) and hurts 3-hop. Not pursued.

## Phase H: the back-patching metric in its own setting (`hopping.py`)

Phase D's caution (random pushes "fix" 79 % under the any-pair metric) came from a six-candidate forced
choice, where chance is 17 %. *Hopping Too Late* scores open generation: 10 greedy tokens, right if any
alias of the answer appears. Chance there is far lower, so before saying anything about their number, run
their setting.

Design, copied from their code (github.com/edenbiran/HoppingTooLate, `patch_activations.py`,
`classify_results.py`): their dataset (`datasets/two_hop.csv`, 82 k Wikidata two-hop queries such as "the
capital of the country of citizenship of Stephen Harper is"); their filter (the first hop and the second
hop answered right in isolation, the two-hop query wrong, both shortcut prompts wrong; up to 50 cases per
bridge type); their decoding (greedy, 10 new tokens) and scoring (an alias of *e3*, longer than one
character, as a lower-case substring); their positions (`t1`, last token of *e1*; `t2`, last token);
back-patching only (source layer above target). Model: Qwen3-8B-Base (36 layers), from a random screen of
6,000 queries. Layer grid: the residual entering layers 2, 5, …, 35 (12 points, 66 pairs per position; they
used every layer, so selection here is if anything milder). Controls at every (position, source, target):
`noise` (target-layer state plus a random vector of norm ‖h_s − h_t‖) and `shuf` (another case's
source-layer state at the same position).

**Pre-registered criterion** (decides what the write-up says about the metric):

- Their headline number is the any-pair rate. Compare it for `real` and `noise` at `t2` (their best position
  in LLaMA) and over both positions.
- **Inflated in their setting** if the `noise` any-pair rate is ≥ ½ of the `real` one: the metric is then
  mostly selection, and the caution stands as a general one.
- **Fine in their setting** if `noise` is ≤ ¼ of `real`: the 79 % was an artefact of our forced choice, and
  the write-up says so and drops the general claim.
- In between: partly inflated; report the ratio.
- Separately, the mechanism: the (position, source, target) best on a dev half, read on the test half, beats
  `noise` at the same setting with a paired 95 % CI excluding 0.

### Result: the metric is inflated in their setting too; one setting does carry something (res/hopping.json, `analyze_hopping.py`)

Screen: of 6,000 queries, the 8B answers 9.6 % of the two-hop queries, 19.6 % of first hops and 32.2 % of second
hops in isolation; 272 pass the filter, 111 after the cap of 50 per bridge type (11 types; most are countries).
Instrument: the identity patch reproduces the unpatched generation on 109/111, and the unpatched rerun inside the
big batch is right on 2/111 (bf16 near-ties between batch shapes; excluding them changes nothing below by more
than a point).

Any-pair rate (their metric: fixed if any of the 66 settings per position gives the answer):

| position | real | noise | shuf | real − noise |
|---|---|---|---|---|
| `t1` (last token of *e1*) | 37.8 | 44.1 | 29.7 | −6.3 [−14.4, +1.8] |
| `t2` (last token) | 60.4 | **69.4** | 47.7 | **−9.0 [−16.2, −1.8]** |
| both | 63.1 | **71.2** | 55.9 | −8.1 [−14.4, −1.8] |

**Criterion: inflated** (noise/real = 1.15 at `t2`, 1.13 over both). Random pushes of the same size "fix" more of
the failures than the real back-patches do. The real rate (60 %) is in the range they report for LLaMA (32-66 %).
So phase D's caution was not an artefact of the forced choice; my guess in phase D that open generation would
protect the metric was wrong.

**Why, read by hand.** I read all 111 unpatched generations. By my count about 14 are a wrong answer ("the euro",
"the yuan", "in Madrid, Spain"). Nearly all the rest are **not an answer at all**: the model repeats the
prompt ("The capital of the country of citizenship of Bill…", ~27), says "the same as the …" (~20), turns it
into a question ("in which country? The answer to this question is", ~18), or wanders off or runs out of its 10
tokens first. The filter guarantees it knows both hops. So most "two-hop failures" in this format are failures
to *answer*, and any push that knocks the model out of echo mode lets it say what it knows. The metric counts
that as repair.

**Mechanism: pass, pre-registered.** Best on dev (63 cases): `t2`, source 32 → target 14. On test (48 cases):
real 25.0 %, noise at the same setting 6.2 %, shuf 10.4 %; real − noise **+18.8 [+4.2, +33.3]**. Writing the
last token's layer-32 state back at layer 14 does something a random push of that size does not. About half of
its test fixes are direct answers ("Prague.", "Berlin", "the US dollar."), the rest question-then-answer
("? The answer to this question is: Washington,"). By source layer, real pushes beat noise only from the
deepest sources (29-32: 10-14 % per setting against 5 %); from the middle (14-26) they are *worse* than noise
(3-6 % against 12-14 %).

**Exploratory, not pre-registered:** a noise setting chosen the same way on dev (`t2`, 23 → 11) reads 20.8 %
on test; the dev-best real setting against the dev-best noise setting is +4.2 [−10.4, +18.8]. So the specific
effect is real against its own matched control, but picking the best of 66 random pushes on a dev set gets you
most of the way to the same test accuracy.

Limits: one model (Qwen3-8B-Base, not their LLaMAs; a model that echoes less would give the metric less room),
111 cases, a grid every three layers, their prompts as written (lower case, no question format).

## Where this leaves the search for something general

Eight phases, every criterion written before its numbers. What held:

- **A frozen larger model can compose over a smaller model's prefill states** through a closed-form linear
  map (98 % on the questions the small one gets wrong), even from the small one's last layers. The small
  model holds the evidence, not a hidden answer.
- **Compression into a few vectors does not work** without training: what is legible is the text, token by
  token.
- **Re-entering its own layers does not lend a model depth**; and Biran et al.'s any-pair metric is mostly
  selection (random pushes "fix" 79 % with six candidates; in their own open-generation setting, 69 % against
  60 % for real back-patches, because most filtered "failures" are non-answers). One setting, chosen on dev,
  does beat its matched noise on test (+18.8).
- **Per-hop reliability, not depth, is what limits latent composition at full read**, and it rises with size
  (a′2/a′1 0.29 → 0.72); the layer cost of a hop is *not* size-invariant.
- Delayed context access is a format-specific interaction, not a method.

None of these is a breakthrough. The first and the fourth are clean, small results; the metric critique is a
useful caution.

## What it is good for, after phase C

The compression route is closed for this setup: no subset of positions smaller than the relevant lines'
own tokens works, from either model, at any layer, with or without the question. What remains:

1. **Activations are not anonymisation.** From the 1.7B's layer 24 of 28, a closed-form map lets another
   model pick out an invented city name among six with 87-100 % accuracy (`proc_oracle`). Anything that
   ships internal states instead of text ships the text.
2. **A reading-vs-reasoning diagnostic.** For a small model's failure, relaying its states to a larger
   one says whether the evidence was read (here: yes, intact to the last layers) and the failure is in
   composing at the answer (here: yes, with no hidden right answer). That tells you what to fix.
3. **A depth meter.** Injection-layer sweeps measure how many layers a model needs after it first sees
   the evidence: about six per hop for Qwen3-8B on this task.

## Cost

One NVIDIA DGX Spark, 2026-11-28, about 3 h of GPU in total: check 1 min, pilot 2, phase A 11,
`gold_plus` 5, phase B 10, B2 10, lens 2, phase C 22, follow-up 6, D 12, E 17, F 55, G 25, H 11. Qwen3 Base
models 0.6B-14B, 58 GB on disk.
