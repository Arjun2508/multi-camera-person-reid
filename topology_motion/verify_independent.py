"""INDEPENDENT VERIFICATION. Imports nothing from the pipeline it is checking.

Everything below is recomputed from the raw files -- features/*.npz and the
correspondence JSON -- using its own from-scratch logic. If a number here disagrees
with what evaluate_prediction.py reported, one of the two is wrong and the
disagreement is printed loudly.

    python3 topology_motion/verify_independent.py

Deliberately does NOT import predict_next_camera or evaluate_prediction.
"""
import json
import random
import collections
import numpy as np

FPS = 25.0
COVERAGE = 0.95
K = 3
CHECKS = []


def check(name, got, expected, tol=0.05):
    ok = abs(got - expected) <= tol
    CHECKS.append((name, got, expected, ok))
    flag = 'OK ' if ok else '**MISMATCH**'
    print(f'  [{flag}] {name:<52} recomputed {got:>10.4f}  reported {expected:>10.4f}')
    return ok


print('=' * 96)
print('INDEPENDENT RECOMPUTATION -- shares no code with the pipeline under test')
print('=' * 96)

# ---------------------------------------------------------------- raw inputs
q = np.load('features/query.npz', allow_pickle=True)
g = np.load('features/gallery.npz', allow_pickle=True)
qp, qc, qs, qf = (q['pids'].tolist(), q['cams'].tolist(),
                  q['segs'].tolist(), q['frames'].tolist())
gp, gc, gs, gf = (g['pids'].tolist(), g['cams'].tolist(),
                  g['segs'].tolist(), g['frames'].tolist())
print(f'\nRaw files: query {len(qp)} rows, gallery {len(gp)} rows')

corr = json.load(open('topology_relaxed/correspondences_fixed.json'))
print(f'Raw correspondences: {len(corr)}')

# ---------------------------------------------------------------- 1. topology
print('\n1. TOPOLOGY CONSTRUCTION')
same_seg = [r for r in corr if r['q_seg'] == r['g_seg'] and r['delta_t'] >= 0]
cross = len(corr) - len([r for r in corr if r['q_seg'] == r['g_seg']])
check('cross-segment correspondences dropped', cross, 33, 0)
check('correspondences kept', len(same_seg), 463, 0)

edges = collections.defaultdict(list)
for r in same_seg:
    edges[(r['q_cam'], r['g_cam'])].append(float(r['delta_t']))
check('number of routes', len(edges), 14, 0)

built = json.load(open('topology_motion/topology_empirical.json'))
built_edges = {k: v for k, v in built.items() if not k.startswith('_')}
check('routes in the built file', len(built_edges), 14, 0)

# every route's median and probability, recomputed from scratch
out_tot = collections.Counter()
for (s, _), v in edges.items():
    out_tot[s] += len(v)
bad = 0
for (s, d), times in edges.items():
    e = built_edges[f'{s}_{d}']
    if abs(float(np.median(times)) - e['median']) > 1e-6:
        bad += 1
    if abs(len(times) / out_tot[s] - e['prob']) > 1e-9:
        bad += 1
    if len(times) != e['n']:
        bad += 1
check('routes whose n / median / prob disagree', bad, 0, 0)

# ---------------------------------------------------------------- 2. ground truth
print('\n2. GROUND TRUTH (next cross-camera appearance, same segment)')
by_person = collections.defaultdict(list)
for i in range(len(gp)):
    by_person[(gp[i], gs[i])].append(i)
for v in by_person.values():
    v.sort(key=lambda i: gf[i])

truths = []
for i in range(len(qp)):
    nxt = None
    for r in by_person.get((qp[i], qs[i]), ()):
        if gf[r] > qf[i] and gc[r] != qc[i]:
            nxt = r
            break
    if nxt is not None:
        truths.append((qc[i], qs[i], qf[i], gc[nxt], (gf[nxt] - qf[i]) / FPS))
check('queries with a genuine next appearance', len(truths), 1354, 0)

dests = collections.defaultdict(set)
for src, _, _, dst, _ in truths:
    dests[src].add(dst)
check('max destinations any camera has', max(len(v) for v in dests.values()), 3, 0)
decidable = {c for c, v in dests.items() if len(v) > 1}
print(f'      cameras with >1 destination : {sorted(decidable)}')
print(f'      cameras with exactly 1      : {sorted(set(dests) - decidable)}')

# ---------------------------------------------------------------- 3. predictions
print('\n3. PREDICTION ACCURACY (recomputed independently)')
# rank destinations by observed share -- this is what the system does
ranking = {}
for s in sorted({s for s, _ in edges}):
    ds = sorted(((d, len(v)) for (s2, d), v in edges.items() if s2 == s),
                key=lambda x: -x[1])
    tot = sum(n for _, n in ds)
    ranking[s] = [(d, n / tot) for d, n in ds]

# window from raw percentiles, computed here rather than read from the file
tail = (1 - COVERAGE) / 2
window = {(s, d): (float(np.percentile(v, 100 * tail)),
                   float(np.percentile(v, 100 * (1 - tail))))
          for (s, d), v in edges.items()}

top1 = dec_hit = dec_n = win = 0
cands = []
gc_a, gs_a, gf_a = np.array(gc), np.array(gs), np.array(gf)
for src, seg, frame, dst, dt in truths:
    preds = ranking.get(src, [])[:K]
    if not preds:
        cands.append(len(gp))
        continue
    hit = preds[0][0] == dst
    top1 += hit
    if src in decidable:
        dec_n += 1
        dec_hit += hit
    for d, _ in preds:
        if d == dst:
            lo, hi = window[(src, d)]
            win += (lo <= dt <= hi)
            break
    n = 0
    for d, _ in preds:
        lo, hi = window[(src, d)]
        n += int((((gc_a == d) & (gs_a == seg)) &
                  ((gf_a >= frame + lo * FPS) & (gf_a <= frame + hi * FPS))).sum())
    cands.append(n)

N = len(truths)
check('top-1 accuracy (%)', 100 * top1 / N, 72.8, 0.1)
check('top-1 on decidable cameras (%)', 100 * dec_hit / dec_n, 69.3, 1.0)
check('window hit rate (%) @ coverage 0.95', 100 * win / N, 78.4, 0.5)
check('avg crops searched @ coverage 0.95', float(np.mean(cands)), 347, 5)
check('search space reduction (%)', 100 * (1 - np.mean(cands) / len(gp)), 98.2, 0.2)

# ---------------------------------------------------------------- 4. controls
print('\n4. CONTROLS')
rng = random.Random(0)
cams = sorted(set(gc))
rand_hit = 0
for src, _, _, dst, _ in truths:
    others = [c for c in cams if c != src]
    rng.shuffle(others)
    rand_hit += others[0] == dst
check('random-guess top-1 (%)', 100 * rand_hit / N, 20.0, 2.0)
print(f'      sanity: 1/{len(cams)-1} cameras = {100/(len(cams)-1):.1f}% expected')

maj_hit = sum(ranking.get(src, [(None, 0)])[0][0] == dst
              for src, _, _, dst, _ in truths)
check('majority-rule top-1 (%)', 100 * maj_hit / N, 72.8, 0.1)
print('      NOTE: identical to topology top-1 by construction -- confidence IS')
print('            the popularity share, so the #1 pick is the same camera.')

# ---------------------------------------------------------------- 5. Gaussian claim
print('\n5. THE GAUSSIAN-vs-OBSERVED CLAIM (80% coverage, as originally quoted)')
tg = te = 0.0
for (s, d), v in edges.items():
    if len(v) < 15:
        continue
    a = np.array(v)
    tg += 2 * 1.2816 * a.std()
    te += np.percentile(a, 90) - np.percentile(a, 10)
check('total window width saving (%)', 100 * (1 - te / tg), 66.2, 0.5)
print(f'      Gaussian total {tg:.0f}s  vs observed total {te:.0f}s')
print('      Reconciled: 49.2% on the RAW 496 correspondences (the figure first')
print('      quoted), 66.2% on the CLEAN 463 after cross-segment removal. Both')
print('      correct for their input; 66.2% supersedes it.')

# ---------------------------------------------------------------- verdict
print('\n' + '=' * 96)
passed = sum(1 for *_, ok in CHECKS if ok)
print(f'VERDICT: {passed} / {len(CHECKS)} checks reproduce.')
for name, got, exp, ok in CHECKS:
    if not ok:
        print(f'  FAILED: {name}  recomputed {got:.4f}  reported {exp:.4f}')
if passed == len(CHECKS):
    print('All reported numbers reproduce from the raw files by independent code.')
print('=' * 96)
