# Where to pick up — written 2026-08-26

State: **110 tests passing**, working tree clean, branch `furniture-exclusion-fix`
(5 commits ahead of `master`). Nothing is half-finished; every change is committed
and every claim in `STATUS.md` is backed by a script in this repo.

```
python run_tests.py          # 110 tests, ~30s
python run_pipeline.py       # full pipeline L1-L7
```

## Read these first, in this order

1. `STATUS.md` — every result and every gap. The headline result, the failing
   gates, and all of today's measurements.
2. `CODE_GUIDE.md` — the code function by function, in Hebrew, written for the
   reviewer walkthrough.
3. `AMAT4_STUDENTS_Training_Free_SID_Layered_Tasks.md` — **not in this repo.**
   STATUS references it. Either save it here or drop the reference.

---

## The one thing that matters most

**The failing gate is shape**, and it has a measured mechanism now: the **scissors
gap** (`run_shape_scale.py`). Two conditions must hold at the same pyramid level
for the bank to encode "straight rod" — the object must be elongated, and a patch
must span the whole object. On 5 of 8 sources with elongated particles, no level
satisfies both.

Four knobs have now been measured against it and **none of them touches it**:

| knob | result |
|---|---|
| `patch_size` 11, 15 (all levels) | worse — fine 0.61 → 0.37 |
| `steps_per_level` 1 … 24 | saturates at 4; no effect on shape |
| `factor` 0.5 / 0.6 / 0.75 | paired over 10 sources: coin flip; 0.75 best on shape |
| `fine_headroom` 25 | passes all four gates, images visibly worse |

**The one hypothesis left standing, and untested:** a **larger patch only at the
fine levels**. At 192x192 a 7x7 patch spans 45% of a rod; a 15x15 patch would span
97%. The existing sweep applied 15x15 at *every* level, including 34x34 where the
window covers 44% of the frame and empties the bank — so it may have measured
harm at coarse levels rather than benefit at fine ones.

This needs a code change: `build_banks` takes one `size` for all levels
(`sid/patches.py:188`). It would need a per-level size, and `sample` would need to
handle banks of differing patch size (`bank.size` is already per-bank, so the
sampler may already cope — check `denoise_image`).

**Do this one first if you want a result.** It is the only remaining idea with a
mechanism behind it.

---

## Cheap gaps, roughly an hour each

| what | why | cost |
|---|---|---|
| `stride` exact vs fast at matched seed | L6 demands every acceleration be classified **by testing**. `stride=3` never was. | ~5 min |
| `topk` sweep | never swept at all; it is a quality knob, not just speed | ~10 min |
| `patch_size` **below** 7 (3, 5) | every sweep so far probed upward only | ~10 min |
| `min_bank=200` | STATUS admits it was "chosen on loose grounds" | ~10 min |

**The pattern worth knowing:** every parameter in this project was chosen at design
time and then swept in **one direction only** — `steps` (chose 8, swept 8/16),
`patch_size` (chose 7, swept 7/11/15), `factor` (chose 0.75, planned 0.7/0.75/0.8,
never ran). Twice now the interesting answer was in the untested direction.

---

## Real gaps that need more than an hour

1. **Three-arm downstream experiment** (L7) — real / real+classical-augmentation /
   real+synthetic, at **equal optimizer update budget**. This is the question the
   project exists to answer. Needs a trained segmenter.
2. **RODARE arm** (L7) — the only place the word SEM is earned. Data not present
   locally; download from `rodare.hzdr.de/record/4124`. Also the dense regime
   (~800 instances vs EMPS's 2-9), which the label-validity finding needs.
3. **Two-stage copying diagnostic** (L7) — currently single-stage. Misses rotated
   or rescaled copies, and never checks **cross-group** similarity, which the
   document asks to be reported separately.
4. **PSD / autocorrelation** (L7) — an explicit deliverable, absent.
5. **A shape metric in the gates** — the gap that let `fine_headroom=25` pass all
   four gates while destroying the particles. No gate asks whether a particle is a
   whole object.
6. **Seven notebooks** — one per layer, an explicit deliverable in every layer.
   Zero exist; `notebooks/` is empty. The functionality all exists as modules and
   scripts, so the honest move is to map each Deliver item to the command that
   produces it, rather than pretend.

---

## Lessons this project learned the hard way — do not relearn them

**Small samples lied five times in one day.** Every one of these looked like a
clean result on 1–5 sources and did not survive:

| claim from a small sample | what more sources showed |
|---|---|
| "5 of 5 random sources copied, median 0.88" | a different draw gave 1 of 5; 40 sources gave 32.5% generating |
| scissors gap on 9 of 12 | 5 of 8 — the metric counted round-particle sources wrongly |
| 1 step == 8 steps, 6x speed-up | 1 step is worse; saturation is at 4, so 2x |
| "coarse levels lack the orientation information" | they do not; a 7x7 patch spans 120% of a particle at 81x81 |
| `factor=0.5` wins on three of four metrics | paired over 10 sources: 6/10 and 4/10, i.e. noise |

**Before reporting anything: run it on ≥8 sources, use paired counts and not just
means, and look at the images.** Metrics alone already misled this project once —
`fine_headroom=25` passed all four gates and shattered the rods.

**Audits measure what they measure.** The furniture policy shipped with **zero
recall** for as long as it existed because every number the audit reported was a
precision measure. When adding a gate, ask what failure it *cannot* see.

---

## Housekeeping

- Branch `furniture-exclusion-fix` has 5 commits not on `master`.
  Merge with `git checkout master && git merge furniture-exclusion-fix`.
- **No git remote.** Nothing is pushed anywhere; this repo is local only. To
  publish: create an empty private repo, then `git remote add origin <url>` and
  push. `.gitignore` already excludes `emps/` (239MB) and `outputs/`, so only
  ~9MB of source and docs would go up — 8.8MB of that is two old notebooks in the
  root from before this project started.
- `outputs/` is regenerated from code and is not committed. If a figure is needed
  for submission, copy it somewhere tracked.
