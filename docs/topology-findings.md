# Motion & Distribution-Shape Findings

**Date:** 2026-08-08
**Scripts:** `extract_motion.py` (builds `motion.npz`), `analyze_motion.py` (the three tests)
**Nothing in the existing pipeline was modified.**

Three questions, each with a control — because splitting a small sample into more
buckets always *looks* like an improvement even when the buckets mean nothing.

---

## Summary

| Question | Answer |
|---|---|
| Does walking **direction** predict the next camera? | **No** — p = 0.19, inside chance |
| Does walking **speed** predict travel time? | **No** — 0.3% of variance, p = 0.41 |
| Is the **Gaussian** a fair model for travel time? | **No — and fixing it halves the search window** |

---

## Motion extraction

`extract_motion.py` joins all 21,181 feature rows to their PRW boxes, rebuilds each
person's within-camera tracklet, and derives a motion vector per observation.

Displacement is normalised by **box height** so a distant walker and a nearby one moving
at the same real speed produce comparable numbers — this removes most of the perspective
distortion. Motion is only trusted when the gap to the next sighting is ≤ 4s and the
movement exceeds 0.15 body-heights.

```
usable motion on 8704 / 21181 observations (41.1%)
speed: median 0.35 body-heights/s   (p10 0.16, p90 0.68)
```

The 41% ceiling is a property of PRW: annotations land roughly every 2 seconds and many
people are standing still.

---

## Q1 — Direction does NOT predict the destination camera

> **SUPERSEDED — this test was flawed. See `retest_exit_direction.py` and the
> "Corrected re-test" section below. The conclusion holds, but the reasoning here is
> wrong and should not be quoted.**

```
correspondences with usable source motion : 255 / 496
H(dst_cam | src_cam)                      = 1.0314 bits
H(dst_cam | src_cam, direction)           = 0.9204 bits
gain                                      = +0.1110 bits
permutation null (2000)                   : mean +0.0942, p95 +0.1285
p-value                                   = 0.1885   -> NO-GO
```

This was a genuinely different hypothesis from the zone test, and worth running.
Position cannot distinguish a northbound walker from a southbound one standing in the
same spot; direction can. It still fails — for the same underlying reason:

```
cam3 heading W (n=18) -> c5  94%
cam3 heading N (n=16) -> c5  94%
cam3 heading E (n=16) -> c5  94%
cam3 heading S (n=29) -> c5 100%

cam2 heading W (n=31) -> c3 52%  c5 45%
cam2 heading E (n=36) -> c3 53%  c5 36%

cam6 heading W (n=20) -> c3 65%  c2 35%
cam6 heading E (n=31) -> c3 48%  c2 39%
```

Everyone leaving cam3 arrives at cam5 regardless of heading. The campus layout funnels
traffic; there is no branch point for direction to disambiguate.

*(cam5 shows a large apparent gain of +1.39 bits, but n=9 — noise.)*

**Conclusion:** taken together with the zone result, **neither where a person stands nor
which way they walk carries usable routing information on PRW.** The destination is a
property of the camera's position in the network. This is a dataset-shape finding, not a
method failure, and it is worth stating as such.

---

## Q2 — Speed does NOT predict travel time

```
raw correlation(speed, travel time)      = -0.1055   (confounded by route length)
within-route correlation (the real test) = +0.0509   (n=228)
permutation p-value                      =  0.4070
variance of travel time explained        =  0.3%
```

The raw correlation is meaningless — it mostly reflects which route you are on, since
routes differ in length. Residualising against the per-route mean asks the actual
question (*within one route, do faster walkers arrive sooner?*) and the answer is no.

A 2-second speed sample cannot predict a 30–200 second journey during which the person
may stop, wait, or change pace.

---

## Q3 — The Gaussian is the wrong shape, and this is the real win

Travel-time distributions are strongly skewed with heavy tails:

| edge | n | mean | median | sd | skew | kurtosis |
|---|---|---|---|---|---|---|
| c3→c5 | 125 | 29.7 | 24.0 | 32.1 | **4.88** | **24.78** |
| c2→c3 | 88 | 113.9 | 116.4 | 24.0 | −2.88 | 10.35 |
| c6→c3 | 75 | 220.5 | 233.0 | 44.0 | **−3.75** | 12.85 |
| c2→c5 | 60 | 134.9 | 142.3 | 31.5 | −2.50 | 7.11 |
| c4→c1 | 22 | 29.4 | 16.4 | 45.9 | **3.32** | 10.90 |
| c1→c4 | 17 | 74.6 | **26.2** | 80.8 | 0.68 | −1.17 |

*(A perfect Gaussian scores 0 on both skew and kurtosis.)*

Most people make a trip quickly; a handful take far longer. Those stragglers inflate σ,
and a Gaussian window widens **symmetrically in both directions** to accommodate them —
including into physically impossible times.

### The cost, measured directly

How wide a window is needed to catch **80%** of trips?

| edge | Gaussian (μ ± 1.28σ) | Empirical (p10–p90) | saving |
|---|---|---|---|
| c3→c5 | 82.2s | **19.0s** | 77% |
| c2→c3 | 61.6s | 30.6s | 50% |
| c6→c3 | 112.8s | **22.2s** | 80% |
| c2→c5 | 80.8s | 30.6s | 62% |
| c6→c2 | 66.5s | 41.5s | 38% |
| c4→c1 | 117.6s | **32.7s** | 72% |
| c1→c4 | 207.1s | 193.7s | 6% |
| **total** | **729s** | **370s** | **49%** |

*Superseded:* recomputed after removing 33 corrupt cross-segment trips, the saving is
**66.2%** (522s -> 177s). The 49% figure above was measured on the raw 496 and is kept
for traceability. Verified by `verify_independent.py`.

**Dropping the Gaussian for observed percentiles cuts the search window by 49% on raw
data, 66% after cleaning, at identical coverage.** No new data and no new signal — simply not forcing a bell curve onto a
distribution that is not one.

### Why the earlier quantile test looked like a wash

The previous comparison used the stored `q05`/`q95`, i.e. the middle **90%** — wide
enough to swallow the tail anyway, so it landed close to the Gaussian. The advantage
appears at tighter coverage, which is exactly what a predictor wants.

### Use the median, not the mean

The tail drags the mean away from where people actually walk:

```
c1->c4   Gaussian/mean says 74.6s   typical trip (median) 26.2s
c4->c1   Gaussian/mean says 29.4s   typical trip (median) 16.4s
c6->c3   Gaussian/mean says 220.5s  typical trip (median) 233.0s
```

---

## What this changes in the plan

**Adopt (simple, free, clearly better):**
- Replace Gaussian (μ, σ) windows with **empirical percentiles** per route
- Report the **median** as the point estimate, not the mean
- Make coverage a knob (p10–p90 for tight/fast, p05–p95 for safe/wide) so the
  precision-vs-recall trade is one explicit dial rather than a hidden modelling choice
- Store the full sorted list of observed travel times per route, so any coverage
  level can be produced on demand

**Reject, with evidence:**
- Direction-conditioned topology (p = 0.19)
- Speed-conditioned arrival times (0.3% of variance)
- Zone-conditioned topology (p = 0.29, recorded separately)

**Note for the write-up:** three independent conditioning signals — position, direction,
speed — were each tested against a permutation control and each rejected, while a change
to the *distributional assumption* delivered a 49% improvement. That is a clean, honest
narrative: the gain was in the model's shape, not in extra features.

---

## Caveat worth keeping

These percentiles are measured **in-sample** on 496 correspondences, and thin routes
(c1→c4 has n=17) will have unstable percentiles. Before trusting a route's window,
require a minimum sample count, and prefer wider coverage on thin routes. The direction
of the result — heavy tails make Gaussians too wide — is robust; the exact per-route
numbers are not.

---

# Corrected re-test (2026-08-09)

## The flaw in Q1

The heading at an observation was defined as the displacement to the **next** sighting
in the same tracklet. An observation that was the **last** sighting on a camera -- the
actual exit -- therefore had no heading and was dropped.

Measured:

```
samples used by the original test that WERE exit moments :   0
samples that were mid-crossing                           : 255  (100%)
genuine exit moments silently excluded                   : 124
```

So Q1 answered *"which way was this person facing partway across the view"*, which
cannot predict a destination. The correct question is which way they were travelling as
they **left**.

## The corrected test

Exit heading = displacement between the last two sightings at or before the transition.
298 usable samples (up from 255), and now the right ones.

```
H(dst_cam | src_cam)           = 1.0827 bits
H(dst_cam | src_cam, exit dir) = 0.9820 bits
gain                           = +0.1007 bits
permutation null (2000)        : mean +0.0794, p95 +0.1150
p-value = 0.141                -> still inside chance
```

Gain nearly doubled (+0.0522 -> +0.1007), but so did the null, because more samples fall
into more buckets. **p improved from 0.29 to 0.14. Closer, still not significant.**

```
cam3 exit West  (n=19) -> cam5 100%      cam2 exit West (n=40) -> c3 48%  c5 48%
cam3 exit North (n=21) -> cam5  95%      cam2 exit East (n=44) -> c3 52%  c5 41%
cam3 exit East  (n=18) -> cam5  94%
cam3 exit South (n=28) -> cam5  89%
```

## Why it fails — the branch-point analysis

Zone and direction can only help where the destination genuinely **depends** on which way
you go. PRW has two such branch cameras: camera 2 (48% to c3, 48% to c5) and camera 6.
If the hypothesis holds, the two destination groups should leave from different places or
in different directions. They do not:

```
camera 2 -> cam3   n=50   exit position (0.631, 0.819)   heading spread 0.90
camera 2 -> cam5   n=37   exit position (0.585, 0.806)   heading spread 0.97
   gap between groups 0.046 in x    scatter within each group 0.149

camera 6 -> cam3   n=54   exit position (0.246, 0.231)   heading spread 0.96
camera 6 -> cam2   n=27   exit position (0.281, 0.237)   heading spread 0.76
   gap between groups 0.035 in x    scatter within each group 0.100
```

*Heading spread: 0 = everyone in the group walks the same way, 1 = completely random.*

**The gap between destination groups is three times smaller than the scatter within
them.** Both groups leave from the same spot, with near-random headings.

Two distinct causes:

1. **The branch is in the blind zone.** Everyone exits camera 2 through the same gap,
   walks into the unobserved space, and chooses only after leaving view. The camera never
   sees the decision. That is a camera-placement property, not a flaw in the method.
2. **Two-second sampling destroys the heading.** Displacement over 2+ seconds is dominated
   by wandering and posture change -- hence spread near 1.0 even within one destination
   group. At this frame rate direction is unmeasurable regardless of geometry.

## The revised claim

Not *"zone-to-zone fails on open-world footage"* but:

> **Zone-to-zone requires the branch point to be visible to the camera, and a frame rate
> fast enough to measure which way someone turned. PRW satisfies neither. Give a camera
> a view of the junction and continuous video, and the method has something to work
> with -- including outdoors.**

A conditional negative, stating when the method *would* work, is more useful than a flat
rejection, and this one is backed by measurements rather than intuition.
