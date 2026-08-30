# Project status — 2026-08-24

Training-free single-image patch diffusion (Efficient-SID) on EMPS.

**Terminology:** EMPS mixes SEM and TEM and records no per-image modality, so
everything here says **"electron microscopy"**. The word *SEM* is earned only on
the RODARE arm (L7). Enforced in code by `assert_no_sem_claim`.

## Run it

```
python run_pipeline.py              # full pipeline end to end, ~1 min for 8 images
python run_failure_gallery.py       # where the method breaks, across the ranking
python run_random_source.py 5       # what happens with NO source selection
python run_optimize.py              # settings sweep driven by the failing gates
python run_nist_verify.py           # L4 correctness gate on the NIST fixture
python run_furniture_audit.py v6 v7 # L1 furniture policy support audit
python run_shape_scale.py 12        # why elongated particles come out curved
python run_step_count.py 6          # how many diffusion steps are needed
python run_scale_ablation.py 4      # L5 scale ablation, both arms
python run_factor_compare.py 10 3   # paired factor comparison, 10 sources
python run_tests.py                 # 110 tests
```

Data lives once, shared, at `AMAT_DATA_ROOT` (`C:\AMAT_data`). Nothing is copied
into this repo. EMPS is in `emps/` (cloned from github.com/by256/emps).

Read `WALKTHROUGH.md` first — it explains each layer, in Hebrew.
`CODE_GUIDE.md` walks the code function by function, also in Hebrew.
**`NEXT_STEPS.md` says where to pick up and what has already been ruled out.**

## THE headline result — source selection is not optional

**Corrected.** An earlier version of this section claimed "5 of 5 copied, median
0.88" from a single draw of five. That claim was written from one draw
(`run_random_source.py 5 20260824`) while the figure it cited had been overwritten
by a different draw (seed 777) showing **1 of 5** copying, median 0.003 — and the
draw seed was recorded in neither. Two draws of five gave opposite answers, which
is what n=5 is worth here. The 40-source study below is the claim that survives.

**`run_copying_study.py` — 40 sources drawn uniformly, seed 20260825:**

| | copy_fraction |
|---|---|
| ranked source `f32c7bd62b` | **0.0000** — generating |
| 40 random sources, quartiles | **0.024 / 0.351 / 0.690** |

**Only 13 of 40 (32.5%) generate rather than copy.** Roughly two in three random
sources collapse into retrieval, and the copies *look better* than the ranked
result — crisp particles, convincing texture — because copying always wins on
similarity metrics.

**Why:** the method assumes the source is statistically stationary. A frame with
two particles on empty background gives the bank nothing but "background" and
"one edge", so it degenerates into retrieval. The same collapse `topk=1`
demonstrates in the L3 toy test.

**Which source properties predict it** (Spearman over the 40):

| predictor | rho | p |
|---|---|---|
| **noise** | **−0.56** | **0.0002** |
| **structure** | **−0.47** | **0.0024** |
| score | −0.16 | 0.33 |
| contrast | +0.06 | 0.71 |
| **uniformity** | **+0.04** | **0.80** |

**`uniformity` does not predict copying.** That refutes the reading this section
previously gave — it had generalised from one draw in which the good source
happened to have the lowest uniformity. What actually predicts a generating
source is **noise and fine structure**: a source with texture everywhere gives the
bank enough distinct patches that no single one dominates the weighted average.

**Consequences:**
1. Source selection is a **precondition of the method**, not a polish step.
2. The ranking formula in `sid/source.py` penalises noise (`1 + 40·noise`) —
   which is *backwards* for this purpose. Ranking optimises visual quality; the
   two strongest predictors of generating rather than copying point the other
   way. The ranking is not wrong, but it is not selecting for the property that
   matters most here, and that is untested.
3. `copy_fraction` is the only metric that catches this. Without it, 27 of the 40
   would have been reported as successes.

Figures: `outputs/random/random_sources_seed777.png` (5 sources, policy v7),
`outputs/copying_study/copying_study.png` (40 sources),
`outputs/failures/failure_gallery.png`.

## The copying threshold is not a stable ranking (`run_baseline_bench.py`)

`copy_fraction` counts synthetic patches whose nearest source patch sits closer
than `tau = 0.02`. That threshold was argued, never calibrated, and STATUS has
listed it as a weakness. Measured on the four eligible sources the team nominated
for the baseline comparison, it is worse than uncalibrated -- **the ranking it
produces depends on the threshold**:

| source | t=0.005 | t=0.01 | **t=0.02** | t=0.03 | t=0.05 | median nn |
|---|---|---|---|---|---|---|
| 586dc6cc59 | 0.000 | 0.000 | **0.095** | 0.339 | 0.746 | 0.0358 |
| 802e607c7c | 0.000 | 0.000 | **0.000** | 0.000 | 0.779 | **0.0447** |
| 2807b90ea9 | 0.000 | 0.015 | **0.172** | 0.487 | 0.801 | 0.0305 |
| 434e287439 | 0.000 | 0.000 | **0.020** | **0.721** | 0.998 | 0.0259 |

`434e287439` goes from 0.020 to 0.721 when the threshold moves by 0.01, and the
"which source copies least" ordering changes three times across the sweep.

**Why:** the nearest-neighbour distances are narrowly spread and centred
differently per source. `802e607c7c` scores 0.000 at tau=0.02 only because none
of its distances fall below 0.037 -- not because it copies less in kind.
`434e287439` sits almost entirely between 0.019 and 0.038, so any threshold in
that range cuts it near the middle of its own distribution.

| source | p1 | median | p95 |
|---|---|---|---|
| 802e607c7c | 0.037 | 0.045 | 0.079 |
| 586dc6cc59 | 0.013 | 0.036 | 0.074 |
| 2807b90ea9 | 0.009 | 0.031 | 0.074 |
| 434e287439 | 0.019 | 0.026 | 0.038 |

**Consequence for cross-pipeline comparison:** a single `copy_fraction` is not
comparable between pipelines unless every pipeline uses the same tau *and*
publishes the sweep. **`median_nn_dist` needs no threshold** and is already
computed in `evaluate_set`; it is the number to compare. It is now reported by
`run_baseline_bench.py` alongside the full sweep.

This does not retract the copying findings. The 40-source study and the furniture
case used copy_fraction to separate 0.0000 from 0.9+, which no threshold in this
range would reverse. What it does retract is any use of copy_fraction to rank
sources or configurations that score close together.

## Full pipeline result (source `f32c7bd62b`, 192x192, 8 samples)

| gate | value | verdict |
|---|---|---|
| copying | 0.0000 | **PASS** — not copying the source |
| diversity | 0.262 | **PASS** — seeds genuinely differ |
| fine contrast | 0.61 | **FAIL** — target 1.0 |
| coarse structure | 0.59 | **FAIL** — target 1.0 |

Runtime **7.3 s/sample on CPU**, no GPU, no training. 110 tests passing.

> Generated under furniture policy v6. The v7 fix below changes the mask on this
> source (support 0.701 → 0.677); the panel has not been regenerated since.

**What the images show:** local texture is convincing, global shape is not. The
source has straight rigid rods; the samples produce curved worms.

**The two failing gates are reported, not tuned away.** A configuration with
`fine_headroom=25` makes all four gates pass — fine contrast 0.61 → 1.00 with
copying still 0.0000 — and produces visibly worse images: the rods shatter into
fragments. The extra budget lets the finest level erase the layout it receives
rather than correct it.

**That is a finding about the gates.** None of them asks whether a particle is a
whole object, so a configuration can satisfy every one while destroying shape.
The shipped configuration is the one that looks right with two gates failing.
A shape/component metric is the clear next addition to the evaluator.

### Optimisation sweep results (`run_optimize.py`)

| k | T | fine | coarse | N_eff |
|---|---|---|---|---|
| **7** | 8 | **0.61** | 0.64 | 3.82 |
| 7 | 16 | 0.62 | 0.66 | 3.82 |
| 11 | 8 | 0.47 | 0.70 | 2.87 |
| 15 | 8 | 0.37 | 0.48 | 2.50 |

Two hypotheses tested and **both refuted**:

* **Bigger patches** (the team lead's A3 uses k=15) made it *worse*, not better —
  0.61 → 0.37. A larger patch means fewer possible positions, a thinner bank, and
  a lower N_eff.
* **More steps** did nothing (0.61 → 0.62) at double the runtime, on either patch
  size. Their strongest causal evidence was step count (A2 vs A3); it does not
  transfer here. The guess recorded here was that our 7 pyramid scales against
  their 2 explained it — see the scale ablation below, which does not support it.

### Scale count — the L5 ablation the document asks for (`run_scale_ablation.py`)

Declared missing until now, and it decides a standing guess: this pipeline uses 7
levels and the team lead's configuration uses 2.

`factor` is the knob a user turns, but it confounds level count with the spacing
between levels, so the two are separated. Over 4 top-ranked sources, 2 seeds:

**Arm A — vary `factor`** (count and spacing move together):

| factor | levels | s/sample | fine | coarse | copy |
|---|---|---|---|---|---|
| 0.50 | 3 | **4.6** | **0.72** | 0.64 | 0.013 |
| 0.60 | 4 | 5.3 | 0.70 | 0.66 | 0.021 |
| **0.75 (shipped)** | 7 | 8.6 | 0.69 | **0.69** | 0.021 |

**Arm B — `factor` fixed at 0.75, keep only the finest N levels** (only the count
moves):

| levels | fine | coarse |
|---|---|---|
| 2 | 0.69 | **0.28** |
| 3 | 0.69 | 0.36 |
| 5 | 0.66 | 0.52 |
| **7** | 0.69 | **0.69** |

**Level count is the wrong variable.** Sorting every configuration by the
coarsest level it reaches makes `coarse` contrast monotone, and level count drops
out entirely:

| configuration | coarsest level | coarse |
|---|---|---|
| 0.75, 2 levels | 144x144 | 0.28 |
| 0.75, 3 levels | 108x108 | 0.36 |
| 0.75, 5 levels | 61x61 | 0.52 |
| **0.50, 3 levels** | **48x48** | **0.64** |
| 0.60, 4 levels | 41x41 | 0.66 |
| 0.75, 7 levels | 34x34 | 0.69 |

Three levels gives coarse 0.36 or 0.64 depending only on where those three levels
land. Three halvings from 192 reach 48; three quarter-steps reach only 108. What
matters is **how coarse the coarsest level is**, which is what decides whether a
7x7 patch spans a meaningful share of the frame -- 20.6% at 34x34 against 4.9% at
144x144.

**`factor=0.5` looked like a real candidate on 4 sources. It is not.**
`run_factor_compare.py` re-ran it properly -- 10 sources, 3 seeds each, every
factor on the same sources and seeds so the comparison is paired:

| factor | fine | coarse | copy | length error | s/sample |
|---|---|---|---|---|---|
| 0.50 | 0.67 | 0.61 | 0.196 | 40.9% | **3.9** |
| 0.60 | 0.66 | 0.63 | 0.222 | 41.8% | 4.8 |
| **0.75 (shipped)** | 0.65 | **0.64** | 0.247 | **33.1%** | 6.4 |

Paired win counts against 0.75, per source:

| factor | fine | coarse | copy | faster |
|---|---|---|---|---|
| 0.50 | 6/10 | **4/10** | 8/10 | 9/10 |
| 0.60 | 6/10 | 6/10 | 6/10 | 8/10 |

**6/10 and 4/10 are coin flips.** On 4 sources at one seed this looked like a
clear win on three metrics; with paired counts over 10 sources the quality
difference disappears. What survives is that 0.50 is genuinely faster (9/10) --
and that **0.75 is consistently best on particle length error** (33% against 41%),
which is the shape measure the failing gate is about.

The earlier write-up in this section called 0.5 "a real candidate, not a trade to
dismiss". That was based on 4 sources and was wrong.

**But none of it touches the failure that matters.** Particle geometry in the
samples, measured with `run_shape_scale.py`'s detector against the source:

| | particles | length | aspect |
|---|---|---|---|
| **source** | 146 | **15.5** | **3.9** |
| factor 0.50 | 140 | 8.0 | 1.8 |
| factor 0.60 | 139 | 8.5 | 2.1 |
| factor 0.75 | 164 | 8.5 | 2.1 |

All three produce particles **half the source's length and half its aspect ratio**
-- blobs of aspect ~2 where the source has rods of aspect 3.9, off by 45-48%
regardless of factor. The pyramid is not what limits shape; patch size is, exactly
as the scissors gap predicts.

**Consequences:**

1. **7 levels is defensible but no longer obviously right.** The spec's stated
   reason was "smoother transitions"; what the levels actually buy is reaching a
   coarse enough scale, which `factor=0.5` also does in three levels at half the
   cost.
2. **The 2-scale guess is not supported.** Two levels at factor 0.75 stops at
   144x144, where coarse contrast is worst. But the comparison to make with the
   team lead is **the coarsest level reached**, not the level count -- two levels
   at a different base resolution could reach much coarser than 144x144, and that
   is worth asking him.
3. **Nothing changed in the shipped configuration.** `factor` stays 0.75, now on
   a paired 10-source comparison rather than on the default it started as. It is
   also the best of the three on particle length error, which is the only measure
   here that speaks to the failing gate.
4. Had only `fine` been measured, 2 levels would have looked equivalent to 7 and
   30% cheaper. `scale_contrast` is the metric that prevents that mistake, and it
   exists because an earlier calibration made exactly it.

**`factor` was never in any sweep.** The spec planned to scan 0.7 / 0.75 / 0.8 --
a neighbourhood around the chosen value, not including the alternative anyone
would actually compare against -- and even that scan never ran. The same shape
appears in `steps_per_level` (chosen 8, swept 8 and 16) and `patch_size` (chosen 7,
swept 7, 11, 15): the value was picked at design time and then probed in one
direction only.

### Step count — 8 was chosen, not justified (`run_step_count.py`)

The shipped value is 8, the dataclass default is 12, and neither is explained.
The sweep above only ever compared 8 against 16, so the direction where an
interesting answer could live -- fewer than 8 -- was never tested. The document
asks for it directly in L4 ("How many sampling steps are actually needed? What
happens with too few steps?").

Swept over 6 top-ranked sources, 2 seeds each:

| steps | s/sample | fine | coarse | copy | diversity |
|---|---|---|---|---|---|
| 1 | **0.7** | 0.69 | 0.72 | **0.029** | 0.238 |
| 2 | 1.4 | 0.74 | 0.77 | 0.078 | 0.256 |
| **4** | **2.9** | **0.76** | 0.78 | 0.084 | 0.264 |
| 8 (shipped) | 5.7 | 0.76 | 0.77 | 0.084 | 0.263 |
| 16 | 11.2 | 0.77 | 0.80 | 0.087 | 0.266 |

**Fine contrast saturates at 4 steps** -- 0.762 at T=4 against 0.761 at T=8 and
0.768 at T=16. Half the shipped compute is doing nothing measurable, and the
16-vs-8 result above understated it by only looking upward.

**One step is genuinely worse** (0.691), so this is a real saturation point rather
than "steps do nothing". A first pass on one source suggested T=1 matched T=8
exactly; it did not survive five more sources. Recorded because the single-source
version was wrong in a way that would have been reported as a 6x speed-up.

**Copying rises with step count**: 0.029 at T=1 against 0.084 from T=2 on. The
jump is concentrated in one source (`0289bd97e6`, 0.13 -> 0.39) rather than spread
across all six, so it is a tendency in an already-copying source rather than a
general effect. It does mean fewer steps is not purely a cost saving -- T=1 trades
0.07 of fine contrast for less copying, which is a trade, not a free win.

**Classification the document asks for in L6.** Reducing steps is neither purely a
runtime change nor purely a distribution change, and saying either alone would be
wrong: the measured statistics are unchanged from T=4 up, while the individual
image is not (RMSE 0.138 between the T=16 and T=8 images at matched seed). Same
distribution as far as four metrics can see, different sample.

**Not changed in the shipped config.** The gates that fail are shape gates, and no
step count touches them; dropping to 4 would halve runtime without improving what
is actually broken. Recorded as a measured saving available on request.

Measured orientation coherence by scale, which explains why:

| level | coherence |
|---|---|
| 61×61 | 0.28 — the **source itself** has no orientation at this scale |
| 192×192 | 0.60 |

Rod alignment is a fine-scale property, so no coarse level can decide it. That
rules out the obvious fixes and makes shape recovery an open problem rather than
a parameter to turn.

### Why shape fails — the scissors gap (`run_shape_scale.py`)

Measured, rather than the earlier hand-waving that the coarse levels "lack the
information". They do not: at 81x81 a 7x7 patch spans **120% of a particle**, so
it sees the whole object. The problem is that the object is not yet shaped.

Two conditions must hold **at the same level** for a patch bank to encode "this
is a straight rod": the object must have enough pixels to be elongated, and a
patch must cover the whole object. On `f32c7bd62b` no level satisfies both:

| level | particle | aspect | a 7x7 patch spans | |
|---|---|---|---|---|
| 34x34 | 5.0 x 2.8 | 1.8 | 140% | whole object, but it is a blob |
| 81x81 | 5.8 x 3.0 | 1.9 | 120% | whole object, still a blob |
| **108x108** | 8.0 x 2.1 | **3.8** | **88%** | shaped — and now clipped |
| 192x192 | 15.5 x 4.0 | 3.9 | **45%** | shaped, patch sees under half |

The crossover from blob to rod (aspect 1.9 → 3.8) happens in the same step where
patch coverage falls through 100%. The scissors close between 81x81 and 108x108.

**Consequence:** at every level the fine bank can only supply *fragments* of a
rod — a short edge at some angle. Nothing constrains successive fragments to hold
one angle over 15 pixels, so chaining locally-plausible fragments is a random
walk, and a random walk looks like a curved worm. That is the failure the panel
shows.

Over the 12 top-ranked sources: **8 have elongated particles at some level, and 5
of those 8 have no level where an object is both elongated and patch-sized.** The
other 4 sources have round particles, where the question does not arise — counted
separately rather than folded in, since a round particle has no elongation to lose.

**This makes the k=15 refutation less conclusive than it reads above.** The sweep
applied k=15 at *every* level, including 34x34 where a 15x15 window spans 44% of
the frame and empties the bank. It may have measured the damage at coarse levels
rather than the benefit at fine ones. **Untested hypothesis: a patch size that
grows only at the fine levels**, where the object is shaped and the current patch
sees under half of it. Recorded as a hypothesis, not a result.

## Diagnostic adopted from the team lead's notebook

`N_eff = 1 / sum(w_i^2)` — how many source patches each estimate averages over.
Measured on our fine bank:

| sigma | N_eff | |
|---|---|---|
| 0.500 | 13.29 | broad averaging — **this is where blur enters** |
| 0.200 | 2.00 | |
| 0.100 | 1.02 | concentrated |

This confirms their diagnosis: the first step at each level averages ~13 patches.

### Their configuration vs ours

| | A3 (theirs) | ours |
|---|---|---|
| patch | **15** | 7 |
| stride | 4 | 3 |
| steps | **10** | 8 |
| scales | **2** | 5 |

Their strongest causal evidence is step count (A2 vs A3 differ only in T).
`run_optimize.py` sweeps patch size and T on exactly that reasoning.

## Layer status

| Layer | Status |
|---|---|
| L1 data spine | **done** — DOI grouping, hidden-test guard, modality check, furniture |
| L2 pyramid + patches | **done** — furniture-excluded banks |
| L3 denoiser | **done** — closed form + N_eff diagnostic |
| L4 single-scale sampler | **done** — verified on NIST fixture |
| L5 coarse-to-fine | **done** — label validity measured, scale ablation run |
| L6 efficiency | **partial** — stride/PCA/topk measured; no exact-vs-fast equivalence test |
| L7 evaluation | **partial** — metrics done; see gaps |

### Gaps, reported rather than hidden

1. **RODARE arm not run** — no local data. Therefore **no claim anywhere says SEM**.
2. **Three-arm downstream experiment not run** — needs a trained segmenter.
3. **Copying diagnostic is single-stage** — the document asks for hash candidates
   then correlation confirmation, with cross-group edges reported separately.
4. **L3 hand-checkable toy example** not yet written as a regression test.

## Label validity (L5) — measured

| | |
|---|---|
| median displacement | **104 px** |
| 90th percentile | 164 px |
| verdict | **INVALID — masks must NOT be inherited** |

This answers the earlier open question about giving masks to the other team:
not "yes" or "no" but **"not at this configuration"**. EMPS is the sparse regime
(2–9 instances/image); a dense regime (~800, RODARE) would be far more sensitive
to the same displacement. Never pool the two.

## Incident — hidden-test contamination (found and fixed)

Calibration image `0384c4e782` is in EMPS `test.csv`. Every sampler setting tuned
on it was selected using hidden-test data, violating rule 12.

Fixed: outputs deleted, `sid/manifest.py` added (DOI grouping, group-level
hidden-test detection), `prepare_source` and `rank_sources` now refuse hidden
data by default, and `tests/test_pipeline_guard.py` names that exact image so the
mistake cannot recur silently.

## Verified EMPS facts

| | |
|---|---|
| images | 465 |
| **DOI groups** | **322** — up to 12 images per paper, NOT independent |
| train / test | 366 / 99 |
| hidden DOI groups | 75 |
| instances | 11,535 |

## Figure furniture — policy history (`sid/furniture.py`)

Six versions, each kept with what it caught and what it broke. Tuned on
**surviving patch support** over a frozen 60-image sample, not mask area.

| version | added | how it failed |
|---|---|---|
| v1 border-only | border trim | EMPS scale bars sit *inside* the panel |
| v2 extreme components | saturated regions | no area floor — ate specimen pixels |
| v3 area floor | ignore specks | missed thin bars |
| v4 lines | long straight runs | **worst image kept 9% support** — masked dark substrates |
| v5 local contrast | components must stand out | line detector still masked 70% of a dark panel |
| v6 thin lines | lines thin *and* locally contrasting | **recall 0.00 on `ec2cc16d2a`** — see below |
| **v7 relative extremes** | image-relative saturation, panel-scaled window, bulk rule | current |

Audit over the frozen 60-image sample (`python run_furniture_audit.py v6 v7`):

| policy | mask % | mean support | images affected | worst |
|---|---|---|---|---|
| v6 | 9.90 | 0.895 | 19 / 60 | 0.579 |
| **v7** | 10.54 | **0.882** | **43 / 60** | 0.579 |

v7 costs **1.3 points of mean support** and does not make the worst case worse.
The jump from 19 to 43 affected images is the relative threshold doing its job —
these are published figure panels, so most of them do carry annotation — but with
no furniture labels for these 60 images that reading cannot be verified here, and
some of the 24 new detections may be false positives. It is the one number in this
table that a reviewer should push on.

At v4 the worst image kept 0.094.

The principle: **furniture is defined by being drawn on top** — small, thin, high
local contrast — not by absolute intensity.

A further fix, in `mask_pyramid`: an any-pixel downsample rule inflated an 18%
fine mask to 48% at the coarsest level and left zero usable patches. A majority
rule keeps it proportional.

### The v6 failure — furniture reproduced in generated output

Found by looking at `outputs/random/random_sources_seed777.png`, then under v6: the samples from source
`ec2cc16d2a` contain **legible fragments of the panel letter and the "100 nm"
scale bar**. The exclusion mask was applied. It caught none of it.

| | v6 | v7 |
|---|---|---|
| recall, panel letter "(b)" | **0.00** | 0.94 |
| recall, "100 nm" caption and bar | **0.00** | 0.83 |
| fine-level bank patches carrying furniture brightness | 3.02% | **0.00%** |
| specimen wrongly masked | — | 0.5% |
| patch support, `ec2cc16d2a` | 0.914 | 0.877 |
| patch support, headline source `f32c7bd62b` | 0.701 | 0.677 |

**Two independent blind spots, both measured:**

1. **The saturation cut-off was absolute.** Printed figures are rescaled and
   recompressed, so this annotation peaks at **0.976** against a 0.52 background
   — visibly white, and below the 0.98 cut. The whole frame held 16 pixels above
   it, under the 40-pixel area floor. Both content detectors start from a
   saturation test, so **no candidate was ever formed**; only the 2% border trim
   fired, and the bar is not in the border.
2. **The local-contrast window was smaller than the furniture is thick.**
   `_stands_out_locally` compares each pixel to a median over a fixed 9×9 window.
   The bar is 5–28 px thick, so the median inside it returns the bar's own value:
   measured contrast **0.078** against a 0.25 threshold. It needs a 25×25 window
   before the bar registers at all.

**Why the fix needed a third part.** A relative threshold always finds a top
percentile, so on a panel whose specimen *is* the brightest thing it selects the
particles. What separates annotation from specimen is not brightness but bulk: a
solid blob is its own local background so only its rim stands out (measured
0.06), while text and rules stand out throughout (0.32–1.00). v7 requires 30% of
a component to stand out — but **only for components admitted by the relative
threshold**, since genuine saturation is unambiguous and v6's behaviour there was
correct. Without that carve-out the fix broke the v4 regression test.

**The methodological finding — this is the part worth reporting.** The policy was
tuned on `support_fraction`, and `run_furniture_audit.py` reports mask %, support,
affected count and worst case. **Every one of those is a precision measure.**
Nothing measured recall, so a policy with zero recall passed the audit with
healthy support for as long as it existed. Every furniture test also used a
synthetic panel whose furniture is written as exactly `1.0`, which is the one
value real EMPS annotation never takes.

### The same failure in its other form — exclusion skipped entirely

Found while tracing which code paths apply the mask. `build_model` in
`sid/pipeline.py` had no exclusion parameter at all, and `build_banks` treats a
missing mask as "no exclusion wanted", so it built full banks in silence.
`make_panel.py` reached generation through it — the panel format intended for
presentation was the one path generating **without the Layer-1 guard**.

No reported result was affected: all four drivers behind the numbers in this file
build their banks directly and pass a mask. But the Layer-1 gate is unconditional
("no accepted patch touches figure furniture"), and the Layer-2 deliverable asks
for an assertion by name, which did not exist.

Fixed the way `prepare_source` already handles hidden data — **the guard is on by
default and has to be switched off deliberately**:

* `build_model(..., exclude=mask)` takes a full-resolution mask from the caller,
  and computes one from the source if none is given.
* `exclude_furniture=False` is the explicit opt-out.
* `PatchBank.exclusion_applied` records the fact, because inspecting pixels cannot
  tell "masked" apart from "this source had no furniture".
* `assert_furniture_excluded(banks)` fails loudly, and is called by `generate`,
  `generate_set` and `make_panel.py`.

Tested by failing: `tests/test_pipeline_furniture.py`, five tests.

Regression gate: `tests/test_furniture_real.py`, five tests on the real image —
recall on both ground-truth boxes, the premise that the furniture is unsaturated,
a precision guard so recall cannot be bought by masking the specimen, and a bank
contamination check.

## Modules

| File | Layer |
|---|---|
| `sid/data.py` | L1 loading + integrity |
| `sid/manifest.py` | L1 DOI grouping, hidden-test assertion, modality check |
| `sid/furniture.py` | L1 figure-furniture exclusion |
| `sid/nist.py` | L4 correctness fixture |
| `sid/pyramid.py` | L2 pyramid + `detail_sigmas` |
| `sid/patches.py` | L2 banks, PCA, aggregation window, exclusion |
| `sid/denoiser.py` | L3 closed-form denoiser + `effective_support` |
| `sid/sampler.py` | L4/L5 coarse-to-fine DDIM |
| `sid/source.py` | L1 eligible-source ranking |
| `sid/evaluate.py` | L7 metrics |
| `sid/display.py` | panel format (joint normalisation + occupancy) |
| `sid/pipeline.py` | driver |

## Docs

- Spec: `docs/superpowers/specs/2026-08-24-sid-emps-design.md`
- Plan: `docs/superpowers/plans/2026-08-24-sid-emps.md`
- Task doc: `AMAT4_STUDENTS_Training_Free_SID_Layered_Tasks.md`
