# TuRBO-m overlap project — roadmap

Captures everything from update #1, Checkpoint #2, and the coverage/seed field discussion.
Written in plain English. Pending decisions marked **[DECIDE]**, open questions marked **[MEASURE]**.

---

## The problem in one paragraph

Running TuRBO-m on Branin, the trust regions pile into the same basins instead of spreading out. Allocation is winner-take-all: one box got 65% of the budget in the 4-box run, 47% in the 6-box run. Going from 4 boxes to 6 boxes covered **zero additional basins** — the third Branin basin at (-pi, 12.275) was never claimed by anything. Overlapping boxes are sometimes smart (separate valleys sitting close together) and sometimes wasteful (two boxes doing the same job), and from the outside the two cases look identical. The project is: tell them apart, stop the waste, and stop throwing away expensive simulation points along the way.

---

## Chronology table

| Phase | What you build | Why it's here / what it depends on | Pending decisions |
|---|---|---|---|
| **0. Baseline & instrumentation** | Confirm how Digital Twin currently picks training points. Add logging: which box used which points, budget spent per basin, box trajectories. | You can't measure any improvement without knowing the starting point. Several later phases are gated on numbers you don't have yet. | Batch size `q` and confirming Branin bounds. Whether Digital Twin already pools points by location (if so, phase 1 is partly done). |
| **1. Location-based fitting** ("update #1") | Each box trains its model on **every real point inside its box**, whoever collected it. Box scoring (its best point, its success/failure counters) stays on **own-collected points only**. | **Load-bearing for everything else.** Delivers three wins at once: weak boxes stop being starved, old initialization points get absorbed when a box drifts over them, old restart points too. Also the gate that makes the single field in phase 6 mathematically safe. | How to cap point count at scale (nearest-k inside box, k around 500?). Duplicate-point handling to avoid numerical crashes. |
| **2. Referee scaffold** | A thin coordinator that sees all boxes at once. Holds a shared point-store queryable by location. No model of its own. | Cross-box decisions (phases 3 and 5) need something with the global view. You'll write this logic anyway; better it lives in one place. | Nothing major — keep it deliberately dumb about the objective, smart about geography. |
| **3. Barrier test + merge** ("update #2") | Walk the straight line between two nearby box centers, check if the objective humps up in the middle. Hump = different valleys, leave both alone. No hump = same valley, kill the weaker box. Run on the surrogate, so it costs zero simulations. | This is the mechanism that tells smart overlap from wasteful overlap. Depends on phase 1 so the models are trustworthy enough to judge. | **[DECIDE]** Which model predicts the corridor — see "Barrier test seam" below. Also: threshold for "the hump is real, not model noise", and whether to make it probabilistic. |
| **4. Coverage field** ("Checkpoint #2") | Every time a box recenters or resizes, drop one stretched Gaussian bump into a shared field. Preserves the full path each box walked, not just where it ended up. ~200 bumps for 10 boxes — trivial to store. | Replaces the global GP for relocation. Models **attention** (where have we looked) rather than objective values. Catches the case where a big box swept a region fast without collecting many points — point-density measures call that unexplored, this correctly calls it seen. | **[DECIDE]** Accumulation rule: sum, max, or sum-with-decay. **[DECIDE]** Bump width vs box corners — see "Soft bumps vs hard boxes" below. |
| **5. Relocation off the field** ("update #3") | A killed box respawns wherever the field says is least covered, not somewhere random. | Stops relocated boxes wandering back into valleys someone already owns. Depends on phase 4. | **[DECIDE]** How the box physically lands there — see "Placement mechanism" below. **[DECIDE]** How to optimize the field — see "Optimizing the field". |
| **6. Seed channel** | Historical real points that no live box covers become **positive** bumps in the same field. They attract relocation instead of repelling it, because landing on an orphaned real point gives the new box a free head start. | Mild fix for the wasteland problem in phase 4. **Build last and gate on a measurement** — its value is exactly the set of points phase 1 does *not* absorb, which you can't size until phase 1 runs. | **[DECIDE]** One combined field vs two separate channels — see "Single field vs two channels". **[MEASURE]** How many orphans actually remain after phase 1. |
| **7. Benchmarks & ablation** | Runs alongside everything from phase 1 onward, formalized here. | Branin alone cannot validate the merge rule — it has no dense-valley case, so it only exercises the wasteful branch. | Nothing pending, but the design is non-negotiable — see "Benchmark plan". |
| **8. Parked** | Budget-allocating manager (value-of-information), minimum-barrier curved path instead of a straight line, additive global-plus-local model. | Each is a separate contribution with its own failure modes. Keep clearly separated so they don't smuggle scope into this project. | Not now. |

---

## Checklist

### Phase 0 — Baseline & instrumentation
#- [ ] Find where Digital Twin hands training points to the GP. Confirm whether it keys on **who collected them** (TuRBO default) or **where they are**.
#- [ ] Note the batch size `q` you're running, and confirm Branin bounds are the standard [-5, 10] x [0, 15].
#- [ ] Log per-box: which points its model used, its best point, its success/failure counters.
#- [ ] Log box trajectories — every recenter and resize, not just restarts. You need this for phase 4 and it's free to start collecting now.
- [ ] Add a metric: fraction of budget spent in basins already covered by another box. This is the number that will show your improvement most clearly, more than best-value curves. Can't do thill phase 3
#- [ ] Note that at d=2, the failure tolerance is tiny, so boxes die and restart very fast. Some of the collapsed boxes at the plot edges are this, not the overlap problem. Don't attribute them to the wrong cause.

### Phase 1 — Location-based fitting
#- [ ] Split the change into two independent flags so you can tell them apart:
 #- [ ] **Whose data:** own-collected vs all-collected
 #- [ ] **Which points:** the box's full history vs only points currently inside the box
#- [ ] Run the second flag alone first. Filtering to the box is *free* (it uses fewer points than baseline) and removes stale points from regions the box has already left
- [ ] **Keep scoring separate.** The box's best point and its success/failure counters must stay on own-collected data. If a weak box inherits a strong box's best point, it gets dragged onto it — which accelerates exactly the collapse you're fixing.
- [ ] Handle near-duplicate points (overlapping boxes query nearly identical inputs, which crashes the model fit). Minimum-separation filter or extra numerical jitter.
- [ ] Run this alone as its own measured result before adding anything else. It will improve things on its own and partially mask the overlap problem — if you turn it on at the same time as the merge rule you can't attribute the gain to either.

### Phase 2 — Referee scaffold
- [ ] Build a shared point-store the boxes query by location.
- [ ] Note: the point-store is a database, not a coordinator. Don't route "may I use this point" through the referee — that's a bottleneck for something that should be a lookup.
- [ ] Give the referee no model of the objective. Its job is geography.

### Phase 3 — Barrier test + merge
- [ ] Only test pairs of boxes that are actually near each other. This keeps the corridor short, which is what makes the test local.
- [ ] Sample points along the straight line between the two centers, predict the objective at each.
- [ ] Compare against the better of the two centers. A test point above both means a barrier.
- [ ] Make it probabilistic rather than yes/no: draw several posterior samples along the path and ask how often a barrier appears. Merge only when a barrier is confidently absent.
- [ ] Require the barrier to be meaningfully large, not just barely positive, or a flat ridge will trigger false splits.
- [ ] On a merge: kill the box with the worse best-point. Its data stays in the shared store — nothing is discarded.
- [ ] Do **not** build a "transfer the loser's points to the winner" mechanism. Phase 1 already gives the winner those points by location. There is nothing to transfer.
- [ ] Add redundancy as a third trigger to the existing box state machine (alongside success and failure) rather than rewriting the rule. Minimally invasive and easy to ablate.

### Phase 4 — Coverage field
- [ ] On every recenter and resize, add one stretched Gaussian bump: centered on the box, widths matched to the box's per-dimension side lengths.
- [ ] Stretched (not round) is the honest shape — a round bump would overclaim coverage in the box's narrow directions and underclaim in its wide ones.
- [ ] Record at every state change, not just restarts. This is what preserves the box's whole march across space instead of collapsing it to a final resting point.
- [ ] Pick the accumulation rule (see pending decisions).
- [ ] Remember what this field does and does not tell you: it says where you **haven't looked**, not where it's **worth looking**. The emptiest corner of the domain is often empty because it's boring.

### Phase 5 — Relocation off the field
- [ ] Find the least-covered spot in the field.
- [ ] Optimize the field with scatter-then-climb, not climb alone (see pending decisions).
- [ ] Add an objective-aware tiebreak over the handful of finalist regions only — not a standing global model everywhere. Options: extrapolate from the nearest local models, spend a couple of real evaluations, or query a very coarse global model at just those few points.
- [ ] This demotes the global GP from "always-maintained map of everything" to "occasionally consulted tiebreaker over a short list." Worth saying explicitly in any writeup.

### Phase 6 — Seed channel
- [ ] **First, measure:** after phase 1 is running, count how many historical real points sit in regions no box has ever claimed. That set is what the seed channel surfaces. If it's small, skip this phase entirely.
- [ ] Include old restart points, not just initialization points. A real, paid-for measurement is a real measurement regardless of which restart dropped it.
- [ ] Give seeds **width**, not spikes. A literal spike is nearly zero everywhere and the referee would never see it. Width should reflect how far away having that point still helps a new local fit — roughly a lengthscale.
- [ ] Seeds are positive (attract), coverage bumps are negative (repel).
- [ ] Decide single field vs two channels (see pending decisions).

### Phase 7 — Benchmarks & ablation
#- [ ] **Keep Branin** as the wasteful-overlap case. Success = one box per basin, all three basins covered including (-pi, 12.275).
#- [ ] **Add a dense-valley function** — Rastrigin, Ackley, Shubert, or six-hump camel in 2D. Success = the merge rule does **not** fire. This is the falsification test and it matters more than Branin. A merge rule that helps on Branin and wrecks Rastrigin is worthless.
- [ ] Run at d = 2, 10, and 50. The 2D case is where you can see it; higher dimensions are where TuRBO-m is actually used, and where a distance-based rule and a barrier-based rule should diverge most.
- [ ] Report the wasted-budget metric alongside regret. It will separate more cleanly.
- [ ] Ablation arms: 4 combinations of the two phase-1 flags, times merge rule on/off, times relocation policy (random vs field-driven).

---

## Pending decisions

| # | Decision | The options | What tips it |
|---|---|---|---|
| **D1** | **Barrier test seam** — which model predicts the corridor between two boxes? | (a) Whichever box is closer to each test point. (b) A small throwaway model fit to just the two boxes' pooled points. (c) Piggyback a standing global model. | (a) puts a model-disagreement step right at the midpoint — exactly where you're looking for a hump. Bad. (c) is off the table now that the coverage field replaces the global GP. **Default to (b).** **[MEASURE]** how many points sit inside a typical pair of overlapping boxes late in a run — a few hundred makes (b) trivial; a few thousand across many pairs per round makes the cost add up. |
| **D2** | **Accumulation rule** for coverage bumps | Sum / max / sum-with-decay | Sum is unbounded — a box that lingered racks up a huge pile, so "unexplored" needs a moving threshold. Max saturates at "seen once" and loses the lingering information. Sum-with-decay is probably right (a region explored early and never revisited is arguably fair game again) but adds a decay knob. |
| **D3** | **Decay rate** (only if D2 = decay) | How fast old coverage fades | This knob sits at the intersection of phases 4 and 6: it controls how fast a swept region becomes equivalent to blank space, which controls whether relocation revisits stale ground. Not a minor parameter. |
| **D4** | **Soft bumps vs hard boxes** | Accept the mismatch / widen bumps / use a flatter-topped shape | A box swept a rectangle with edges; a Gaussian fades gradually. Matching widths to side lengths makes the box's own **corners** read as less covered than its center, even though attention there was equal. Symptom to watch: relocation sending boxes into the corners of already-swept regions. |
| **D5** | **Single field vs two channels** | One field (seeds positive, coverage negative, maximize) / two channels read separately | Single field **is safe**, but only because of phase 1: a region can't be both covered and hold an orphan, since being covered is what absorbs the orphan. Positive and negative supports are disjoint, so nothing cancels destructively. The one real cost: you can't **schedule** the seed-vs-coverage weight over a run (lean on seeds early for free anchors, lean on pure coverage late). If you don't foresee wanting that, collapse to one field. |
| **D6** | **Optimizing the field** | Dense sampling / gradient climbing alone / scatter-then-climb | The field is analytic and its gradient is closed-form and cheap — but the field is bumpy, with a local peak in every gap. Climbing alone finds the peak of whichever gap you started in, so it just relocates the problem to "where do I start." **Scatter-then-climb** is the answer. Two wrinkles: (i) the negative bumps make genuinely empty regions nearly **flat**, so the gradient stalls exactly where your best answers are — though any point in a big empty region is probably fine; (ii) the gradient is strong and useful near **seeds**, where precision actually matters. So gradient = polish, especially for seed-seeking. |
| **D7** | **Dimensionality dependence** of D6 | — | At d=2 a moderately dense scatter hits every gap and you barely need the gradient at all. At d=50 dense scatter dies and few-start gradient climbing becomes clearly right. So the more the coverage field matters (high dimensions), the more the gradient earns its keep — but always as the refinement half, never alone. **Decide per-dimension rather than once.** |
| **D8** | **Placement mechanism** | Field picks *where* a normal restart happens / something more | Simplest read: the field chooses the location, then the existing restart machinery drops its usual space-filling batch there. Clean, reuses what exists. Confirm this is what you meant before building. |

---

## Research / reading

| Item | Why |
|---|---|
| **MORBO** (Daulton, Eriksson, Balandat, Bakshy — UAI 2022) | Already does data sharing across trust regions plus coordinated center selection. Their framing of the problem — TuRBO passes no information between regions, and multiple regions haven't shown much benefit — is exactly your 4-vs-6 result. Borrow the motivation, cite the precedent for phase 1. |
| **ROBOT** (Maus, Wu, Eriksson, Gardner — AISTATS 2023) | **Your closest relative and your natural baseline.** Enforces diversity between trust regions using a fixed distance threshold. The gap: a distance threshold cannot tell your two overlap cases apart; a barrier test can. ROBOT asks "are these far apart?", you ask "is there a hill between them?" **This is your wedge — state it explicitly.** |
| **Hill-Valley clustering** (arXiv 1810.07085, 2010.14998) and **Avoiding Redundant Restarts** (arXiv 2405.01226) | Where the barrier test comes from. They run it on real evaluations, which is why nobody uses it on expensive functions. Running it on a surrogate is your contribution. The redundant-restarts paper also has the wasted-budget metric worth borrowing. |
| **Newton-BO** (arXiv 2508.18423) | Argues local models cost sample efficiency versus a global model. Useful counterweight — and a caution that phase 1 pushed far enough turns TuRBO-m into one global model with several boxes. |
| **MG-TuRBO** | Partitions collected data into basins for memory-guided restarts. Adjacent prior art for phases 4-5. |
| **Local Penalization** (Gonzalez et al. 2016) | The soft-repulsion alternative to hard merging. Worth knowing as a comparison point. |

**Nothing exists coupling TuRBO's trust regions through a multi-task GP** — that niche is open, but for a reason (see below). The coupling niche generally is well occupied; the **basin-identity test** niche looks genuinely open.

### Closed question: the multi-task GP idea

Recorded so you don't revisit it. It doesn't work as originally framed:

- All boxes query the **same** function. Multi-task models exist to relate genuinely *different* functions. The correct task correlation here is 1 across the board, which is algebraically just one global model.
- If you fit a free-form task correlation and it comes out below 1, that number is absorbing model misspecification (varying local smoothness, varying noise), not telling you about basins. You can't separate the causes.
- The specific "distance between centers inside the task kernel" version degenerates: a point in the overlap of two boxes would get **two different predictions for the same input**, which is false for a single-valued function.
- Task correlation is only estimable where the boxes' inputs overlap — meaning it's identifiable exactly and only in the regions you're trying to diagnose, and unidentifiable everywhere else.
- Bonilla and Williams considered parametric task-descriptor kernels and moved away from them as too constrained.

**Salvageable alternative if you ever want the modeling flavor:** a coarse global component plus per-region residual components sharing a prior. Legitimate construction, and the residual scale is a real "how unusual is this region" measure. But it's for modeling, not basin identification.

---

## Two structural points worth not forgetting

**Phase 1 is load-bearing twice over.** It's the data-sharing win on its own, *and* it's the precondition that makes the seed channel well-defined and the single-field collapse safe. Build it first, alone, measured.

**The dependency chain is real, not bureaucratic.** Phases 3 and 5 both need trustworthy models to make good judgments, and the models only become trustworthy once phase 1 feeds them the data already sitting there. Build out of order and you'll be judging basins with starved models — which looks exactly like "my merge rule doesn't work" when the real culprit is upstream.

---

## Unanswered questions to bring back

1. Batch size `q`, and confirmation of the Branin bounds.
2. Point count inside a typical pair of overlapping boxes late in a run (decides D1).
3. Number of genuinely orphaned real points after phase 1 runs (decides whether phase 6 happens at all).
4. Whether you want the seed-vs-coverage weight to change over a run (decides D5).
5. Confirmation that relocation = "the field picks where the normal restart batch lands" (decides D8).
