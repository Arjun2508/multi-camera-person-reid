"""End-to-end latency: predict -> fetch candidates -> match fingerprints -> answer.

The prediction step alone is trivially fast (~0.2 ms) and not the interesting number.
What matters is the whole job: given a tagged person, how long until the system hands
back "here they are, on camera 5, at this frame" -- and does it get it right.

Compared here:

  FULL SEARCH   match the tagged person against the entire 19,124-crop gallery.
                This is what a system with no topology has to do.

  FORWARD-ONLY  a fairer naive baseline: only crops from the same recording session,
                on a different camera, later in time. Uses no learned topology at all,
                just common sense. Included so the speedup is not overstated.

  TOPOLOGY      predict the top-k cameras and time windows, then match only inside
                those. The thing we built.

Correctness is measured as hit@1: is the highest-scoring crop actually the same
person? That is what a tracking tool needs -- one right answer, not a ranked list.

    python3 topology_motion/benchmark_latency.py
"""
import os
import sys
import json
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_next_camera import load_topology, predict
from evaluate_prediction import build_ground_truth

FPS = 25.0


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def main(args):
    topo, meta = load_topology(args.topo)
    q = np.load(os.path.join(args.features_dir, 'query.npz'), allow_pickle=True)
    g = np.load(os.path.join(args.features_dir, 'gallery.npz'), allow_pickle=True)

    qf = l2n(q['feats'].astype(np.float32))
    gf_feat = l2n(g['feats'].astype(np.float32))
    gp, gc, gs, gfr = g['pids'], g['cams'], g['segs'], g['frames']
    N_GAL = len(gp)
    all_idx = np.arange(N_GAL)

    truths = build_ground_truth(q, g)
    print(f'Test cases: {len(truths)}   gallery: {N_GAL} crops   '
          f'features: {qf.shape[1]}-dim\n')

    # Warm up BLAS so the first timed call is not paying start-up cost.
    _ = gf_feat @ qf[0]

    def run(mode):
        lats, hits, cands = [], [], []
        for t in truths:
            pid, cam, seg, fr = t['pid'], t['cam'], t['seg'], t['frame']
            feat = qf[t['q']]

            t0 = time.perf_counter()

            if mode == 'full':
                idx = all_idx
            elif mode == 'forward':
                idx = np.where((gs == seg) & (gc != cam) & (gfr > fr))[0]
            else:
                preds = predict(topo, cam, k=args.k, coverage=args.coverage)
                parts = []
                for p in preds:
                    lo, hi = p['window_s']
                    m = np.where((gc == p['camera']) & (gs == seg) &
                                 (gfr >= fr + lo * FPS) & (gfr <= fr + hi * FPS))[0]
                    if len(m):
                        parts.append(m)
                idx = np.unique(np.concatenate(parts)) if parts else np.array([], int)

            # Same junk rule everywhere: the person's own camera cannot be the answer.
            if len(idx):
                idx = idx[~((gp[idx] == pid) & (gc[idx] == cam))]

            if len(idx):
                sims = gf_feat[idx] @ feat
                best = idx[int(np.argmax(sims))]
                hit = int(gp[best] == pid)
            else:
                hit = 0

            lats.append((time.perf_counter() - t0) * 1000.0)
            hits.append(hit)
            cands.append(len(idx))
        return (np.array(lats), float(np.mean(hits)) * 100,
                float(np.mean(cands)))

    rows = []
    for mode, label in (('full', 'FULL SEARCH (no topology)'),
                        ('forward', 'FORWARD-ONLY (no topology, common sense)'),
                        ('topology', f'TOPOLOGY (coverage {args.coverage:.0%})')):
        lat, hit, cand = run(mode)
        rows.append({'label': label, 'mode': mode, 'hit_at_1': hit,
                     'avg_candidates': cand,
                     'avg_ms': float(lat.mean()), 'p95_ms': float(np.percentile(lat, 95)),
                     'median_ms': float(np.median(lat)), 'total_s': float(lat.sum() / 1000)})
        print(f'  {label:<42} done')

    base = rows[0]
    print('\n' + '=' * 96)
    print(f"{'method':<42}{'hit@1':>8}{'crops':>9}{'avg ms':>9}"
          f"{'p95 ms':>9}{'total s':>9}{'speedup':>9}")
    print('-' * 96)
    for r in rows:
        sp = base['avg_ms'] / r['avg_ms'] if r['avg_ms'] > 0 else 0
        print(f"{r['label']:<42}{r['hit_at_1']:>7.1f}%{r['avg_candidates']:>9.0f}"
              f"{r['avg_ms']:>9.3f}{r['p95_ms']:>9.3f}{r['total_s']:>9.2f}"
              f"{sp:>8.1f}x")
    print('=' * 96)

    topo_row, fwd = rows[-1], rows[1]
    print('\nTWO COMPARISONS -- quote both, they say different things:')
    print(f"\n  vs FULL SEARCH (the naive system)")
    print(f"      speed    {base['avg_ms'] / topo_row['avg_ms']:>6.1f}x faster")
    print(f"      accuracy {topo_row['hit_at_1'] - base['hit_at_1']:>+6.1f} points of hit@1")
    print(f"\n  vs FORWARD-ONLY (no learning, just 'later, different camera, same session')")
    print(f"      speed    {fwd['avg_ms'] / topo_row['avg_ms']:>6.1f}x faster")
    print(f"      accuracy {topo_row['hit_at_1'] - fwd['hit_at_1']:>+6.1f} points of hit@1")
    print(f"\n  search space cut vs full gallery: "
          f"{100 * (1 - topo_row['avg_candidates'] / N_GAL):.2f}%")
    print('\nREAD THIS BEFORE QUOTING THE SPEEDUP.')
    print('  Forward-only uses no learned topology at all, yet it beats full search on')
    print('  accuracy -- restricting to later crops on other cameras removes distractors.')
    print('  So the large speedup over full search is partly a comment on how weak full')
    print('  search is. The honest comparison for the learned topology is the second one.')
    print('\nhit@1 = the top-scoring crop is genuinely the same person.')
    print('Timings are wall-clock on this machine; compare the ratios, not the absolutes.')

    if args.save:
        json.dump(rows, open(args.save, 'w'), indent=2)
        print(f'\nSaved -> {args.save}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--topo', default='topology_motion/topology_empirical.json')
    ap.add_argument('--features_dir', default='features')
    ap.add_argument('--coverage', type=float, default=0.95)
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--save', default='topology_motion/latency_results.json')
    main(ap.parse_args())
