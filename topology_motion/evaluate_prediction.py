"""Score the predictor on the job it actually does.

The old ReID benchmark asked "find all ~24 photos of this person across ~4 cameras".
A route describes ONE trip, so that score was unwinnable by construction. This asks
the question the product asks instead:

    Person last seen on camera A at time t. Where do they turn up NEXT?

REPORTED METRICS
  top-1            was the correct camera our first guess?
  top-1 decidable  same, but only over source cameras that have more than one
                   possible destination. On PRW cameras 1 and 4 only ever lead to
                   one place, so those cases cannot be got wrong and would flatter
                   the headline number.
  top-3            was the correct camera among our top 3 guesses?
  window hit       did the person arrive inside the time range we promised?
  crops searched   how many of the 19,124 gallery crops we had to look at
  latency          milliseconds to produce a prediction

CONTROL
  CHANCE     genuinely random cameras (seeded). Expected top-1 is 1/(cameras-1),
             which on PRW is 20% -- a useful arithmetic sanity check on the harness.

Ground truth respects segment boundaries: PRW segments are separate recordings whose
frame numbers overlap, so "next appearance" only means anything within one segment.
"""
import os
import sys
import json
import time
import random
import argparse
import collections
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_next_camera import load_topology, predict

FPS = 25.0


def build_ground_truth(q, g):
    """For each query, the person's genuine NEXT appearance on a different camera."""
    gp, gc, gs, gf = g['pids'], g['cams'], g['segs'], g['frames']
    order = np.lexsort((gf, gs, gp))
    key_to_rows = collections.defaultdict(list)
    for r in order:
        key_to_rows[(int(gp[r]), int(gs[r]))].append(r)

    truths = []
    for i in range(len(q['pids'])):
        pid, cam, seg, fr = (int(q['pids'][i]), int(q['cams'][i]),
                             int(q['segs'][i]), int(q['frames'][i]))
        nxt = None
        for r in key_to_rows.get((pid, seg), ()):
            if int(gf[r]) > fr and int(gc[r]) != cam:
                nxt = r
                break
        if nxt is None:
            continue
        truths.append({'q': i, 'pid': pid, 'cam': cam, 'seg': seg, 'frame': fr,
                       'true_cam': int(gc[nxt]), 'true_frame': int(gf[nxt]),
                       'true_dt': (int(gf[nxt]) - fr) / FPS})
    return truths


def evaluate(topo, truths, g, coverage, k, gallery_size, label,
             mode='topology', majority=None, cams=None, decidable=None):
    top1 = top3 = top1_dec = n_dec = win_hit = 0
    cands, lats, confs, hits = [], [], [], []
    gc, gs, gf = g['cams'], g['segs'], g['frames']
    rng = random.Random(0)

    for t in truths:
        t0 = time.perf_counter()
        if mode == 'topology':
            preds = predict(topo, t['cam'], k=k, coverage=coverage)
        elif mode == 'majority':
            preds = [{'camera': c, 'confidence': pr, 'window_s': (0.0, 1e9)}
                     for c, pr in majority.get(t['cam'], [])[:k]]
        else:
            others = [c for c in cams if c != t['cam']]
            rng.shuffle(others)
            preds = [{'camera': c, 'confidence': 1.0 / len(others),
                      'window_s': (0.0, 1e9)} for c in others[:k]]
        lats.append((time.perf_counter() - t0) * 1000)

        if not preds:
            cands.append(gallery_size)
            continue

        is_top1 = preds[0]['camera'] == t['true_cam']
        top1 += is_top1
        top3 += t['true_cam'] in [p['camera'] for p in preds]
        if t['cam'] in decidable:
            n_dec += 1
            top1_dec += is_top1
        confs.append(preds[0]['confidence'])
        hits.append(1 if is_top1 else 0)

        for p in preds:
            if p['camera'] == t['true_cam']:
                lo, hi = p['window_s']
                win_hit += (lo <= t['true_dt'] <= hi)
                break

        n = 0
        for p in preds:
            lo, hi = p['window_s']
            n += int((((gc == p['camera']) & (gs == t['seg'])) &
                      ((gf >= t['frame'] + lo * FPS) &
                       (gf <= t['frame'] + hi * FPS))).sum())
        cands.append(n)

    N = len(truths)
    return {'label': label, 'n': N,
            'top1': 100 * top1 / N,
            'top3': 100 * top3 / N,
            'top1_decidable': 100 * top1_dec / max(n_dec, 1),
            'n_decidable': n_dec,
            'window_hit': 100 * win_hit / N,
            'avg_candidates': float(np.mean(cands)),
            'reduction': 100 * (1 - np.mean(cands) / gallery_size),
            'latency_ms': float(np.mean(lats)),
            'confs': confs, 'hits': hits}


def calibration(confs, hits, bins=5):
    confs, hits = np.array(confs), np.array(hits)
    rows, edges = [], np.linspace(0, 1, bins + 1)
    for a, b in zip(edges, edges[1:]):
        m = (confs >= a) & ((confs < b) if b < 1 else (confs <= b))
        if m.sum() >= 5:
            rows.append((a, b, int(m.sum()), 100 * confs[m].mean(), 100 * hits[m].mean()))
    return rows


def main(args):
    topo, meta = load_topology(args.topo)
    q = np.load(os.path.join(args.features_dir, 'query.npz'), allow_pickle=True)
    g = np.load(os.path.join(args.features_dir, 'gallery.npz'), allow_pickle=True)
    gallery_size = len(g['pids'])
    cams = sorted(set(g['cams'].tolist()))

    truths = build_ground_truth(q, g)

    # Which source cameras actually pose a decision? A camera with only one possible
    # destination cannot be got wrong, so including it flatters the headline number.
    dests = collections.defaultdict(set)
    for t in truths:
        dests[t['cam']].add(t['true_cam'])
    decidable = {c for c, d in dests.items() if len(d) > 1}
    trivial = sorted(set(dests) - decidable)
    max_dests = max(len(d) for d in dests.values())

    majority = {}
    for c in cams:
        edges = sorted((e for e in topo.values() if e['src_cam'] == c),
                       key=lambda e: -e['n'])
        tot = sum(e['n'] for e in edges)
        if tot:
            majority[c] = [(e['dst_cam'], e['n'] / tot) for e in edges]

    print(f'Queries with a genuine next appearance : {len(truths)} / {len(q["pids"])}')
    print(f'Topology                               : {meta.get("n_edges")} routes '
          f'from {meta.get("n_correspondences_kept")} correspondences')
    print(f'Cameras posing a real choice           : {sorted(decidable)}')
    print(f'Cameras with only one destination ever : {trivial}  '
          f'(excluded from "top-1 dec")\n')

    results = [
        evaluate(topo, truths, g, args.coverage, args.k, gallery_size,
                 f'TOPOLOGY (coverage {args.coverage:.0%})', 'topology',
                 majority, cams, decidable),
        evaluate(topo, truths, g, args.coverage, args.k, gallery_size,
                 'CHANCE (random cameras)', 'chance', majority, cams, decidable),
    ]

    print('=' * 92)
    print(f"{'method':<44}{'top-1':>8}{'top-1 dec':>11}{'top-3':>8}{'window':>9}"
          f"{'crops':>8}{'saved':>8}{'ms':>7}")
    print('-' * 92)
    for r in results:
        print(f"{r['label']:<44}{r['top1']:>7.1f}%{r['top1_decidable']:>10.1f}%"
              f"{r['top3']:>7.1f}%{r['window_hit']:>8.1f}%{r['avg_candidates']:>8.0f}"
              f"{r['reduction']:>7.1f}%{r['latency_ms']:>7.3f}")
    print('=' * 92)
    print(f"{'(no topology: search everything)':<44}{'--':>8}{'--':>11}{'--':>8}{'--':>9}"
          f"{gallery_size:>8}{0.0:>7.1f}%")
    print(f"\nContext for top-3: no PRW camera has more than {max_dests} observed "
          f"destinations, so on this\n      dataset top-3 is near its ceiling by "
          f"construction. It becomes a discriminating\n      metric on larger "
          f"networks, where a camera has many more possible destinations.")

    print('\nCALIBRATION -- when we claim X% confident, are we right X% of the time?')
    print(f"  {'claimed':>16}{'n':>7}{'avg claim':>12}{'actually right':>16}")
    for a, b, n, claim, act in calibration(results[0]['confs'], results[0]['hits']):
        print(f'  {f"{a:.0%}-{b:.0%}":>16}{n:>7}{claim:>11.1f}%{act:>15.1f}%')

    if args.save and args.save != '/dev/null':
        json.dump([{k: v for k, v in r.items() if k not in ('confs', 'hits')}
                   for r in results], open(args.save, 'w'), indent=2)
        print(f'\nSaved -> {args.save}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--topo', default='topology_motion/topology_empirical.json')
    ap.add_argument('--features_dir', default='features')
    ap.add_argument('--coverage', type=float, default=0.95)
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--save', default='topology_motion/prediction_results.json')
    main(ap.parse_args())
