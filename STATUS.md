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
python run_furniture_audit.py       # L1 furniture policy support audit
python run_tests.py                 # 100 tests
```

Data lives once, shared, at `AMAT_DATA_ROOT` (`C:\AMAT_data`). Nothing is copied
into this repo. EMPS is in `emps/` (cloned from github.com/by256/emps).

Read `WALKTHROUGH.md` first — it explains each layer, in Hebrew.

## THE headline result — source selection is not optional

Five sources drawn **uniformly at random** from the 366 eligible, no ranking:

| | copy_fraction |
|---|---|
| ranked source `f32c7bd62b` | **0.0000** — generating |
| 5 random sources | **0.83, 0.92, 0.20, 0.88, 0.94** — all copying |

**5 of 5 copied. Median 0.88.** And they *look better* than the ranked result:
fine contrast up to 1.20, crisp particles, convincing texture — because copying
always wins on similarity metrics.

**Why:** the method assumes the source is statistically stationary. A frame with
two particles on empty background gives the bank nothing but "background" and
"one edge", so it degenerates into retrieval. The same collapse `topk=1`
demonstrates in the L3 toy test.

**Consequences:**
1. Source selection is a **precondition of the method**, not a polish step.
2. The ranking module works — `uniformity` was 0.055 for the good source
   vs 0.085–0.271 for the random ones.
3. `copy_fraction` is the only metric that catches this. Without it, all five
   would have been reported as successes.

Figures: `outputs/random/random_sources.png`, `outputs/failures/failure_gallery.png`.

## Full pipeline result (source `f32c7bd62b`, 192x192, 8 samples)

| gate | value | verdict |
|---|---|---|
| copying | 0.0000 | **PASS** — not copying the source |
| diversity | 0.262 | **PASS** — seeds genuinely differ |
| fine contrast | 0.61 | **FAIL** — target 1.0 |
| coarse structure | 0.59 | **FAIL** — target 1.0 |

Runtime **7.3 s/sample on CPU**, no GPU, no training. 100 tests passing.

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
  transfer here, most likely because they use 2 pyramid scales to our 5.

Measured orientation coherence by scale, which explains why:

| level | coherence |
|---|---|
| 61×61 | 0.28 — the **source itself** has no orientation at this scale |
| 192×192 | 0.60 |

Rod alignment is a fine-scale property, so no coarse level can decide it. That
rules out the obvious fixes and makes shape recovery an open problem rather than
a parameter to turn.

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
| L5 coarse-to-fine | **done** — including label-validity measurement |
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
| **v6 thin lines** | lines thin *and* locally contrasting | current |

Audit over 60 real images: mean support 0.895, worst 0.579 (was 0.094 at v4).

The principle: **furniture is defined by being drawn on top** — small, thin, high
local contrast — not by absolute intensity.

A seventh fix, in `mask_pyramid`: an any-pixel downsample rule inflated an 18%
fine mask to 48% at the coarsest level and left zero usable patches. A majority
rule keeps it proportional.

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
