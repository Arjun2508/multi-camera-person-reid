"""Build a camera topology that stores OBSERVED travel times, not a fitted curve.

Why not a Gaussian: travel times on PRW are strongly skewed with heavy tails (see
FINDINGS.md). Most people make a trip quickly, a few take far longer. Fitting a bell
curve lets those stragglers inflate the spread, and the resulting window widens
symmetrically -- including into times nobody actually walks. Measured cost: Gaussian
windows are ~49% wider than needed for the same 80% coverage.

So this keeps the full sorted list of observed times per route. Any coverage level can
then be produced on demand at query time, instead of being baked in here.

Also fixes a correctness problem in the original pipeline: PRW segments are separate
recording sessions whose frame numbers overlap, so a cross-segment time difference is
meaningless. Those correspondences are dropped.

    python topology_motion/build_topology_empirical.py

Output: topology_motion/topology_empirical.json
"""
import os
import json
import argparse
import collections
import numpy as np


def main(args):
    corr = json.load(open(args.corr_path))
    print(f'Loaded {len(corr)} correspondences from {args.corr_path}')

    kept, dropped_seg = [], 0
    for r in corr:
        # Different segments are different recording sessions. Their frame numbers
        # overlap, so a time delta across them is not a real travel time.
        if r['q_seg'] != r['g_seg']:
            dropped_seg += 1
            continue
        if r['delta_t'] < 0:
            continue
        kept.append(r)
    print(f'  dropped {dropped_seg} cross-segment (frame clocks are not comparable)')
    print(f'  kept    {len(kept)}')

    by_edge = collections.defaultdict(list)
    for r in kept:
        by_edge[(r['q_cam'], r['g_cam'])].append(float(r['delta_t']))

    # How many trips left each camera in total -- the denominator for confidence.
    out_total = collections.Counter()
    for (s, _), v in by_edge.items():
        out_total[s] += len(v)

    topo = {}
    for (s, d), times in sorted(by_edge.items()):
        times = sorted(times)
        a = np.array(times)
        n = len(times)
        topo[f'{s}_{d}'] = {
            'src_cam': s,
            'dst_cam': d,
            'n': n,
            # Share of all trips observed leaving this camera. This is the routing
            # probability the predictor reports as confidence.
            'prob': n / out_total[s],
            # The point estimate. Median, not mean: the long tail drags the mean to
            # a time nobody walks (route 1->4: mean 74.6s, median 26.2s).
            'median': float(np.median(a)),
            'mean': float(a.mean()),
            # The full observed distribution, so any coverage can be cut at runtime.
            'times': [round(t, 3) for t in times],
            'percentiles': {str(p): float(np.percentile(a, p))
                            for p in (1, 5, 10, 25, 50, 75, 90, 95, 99)},
            'reliable': n >= args.min_n,
        }

    n_reliable = sum(1 for v in topo.values() if v['reliable'])
    srcs = sorted({v['src_cam'] for v in topo.values() if v['reliable']})
    all_cams = sorted({v['src_cam'] for v in topo.values()} |
                      {v['dst_cam'] for v in topo.values()})
    dead = [c for c in all_cams if c not in srcs]

    meta = {
        '_meta': {
            'source': args.corr_path,
            'n_correspondences_kept': len(kept),
            'n_dropped_cross_segment': dropped_seg,
            'min_n_for_reliable': args.min_n,
            'n_edges': len(topo),
            'n_edges_reliable': n_reliable,
            'cameras_with_outgoing_routes': srcs,
            'cameras_with_no_outgoing_route': dead,
        }
    }
    os.makedirs(os.path.dirname(args.out_path) or '.', exist_ok=True)
    json.dump({**meta, **topo}, open(args.out_path, 'w'), indent=1)

    print(f'\nRoutes: {len(topo)} total, {n_reliable} with n >= {args.min_n}')
    print(f'Cameras that can predict: {srcs}   dead: {dead if dead else "none"}')
    print(f'\n{"route":<10}{"n":>5}{"conf":>8}{"median":>9}{"p10-p90 window":>20}'
          f'{"gauss width":>13}{"saving":>8}')
    for k, v in sorted(topo.items(), key=lambda kv: -kv[1]['n']):
        a = np.array(v['times'])
        lo, hi = v['percentiles']['10'], v['percentiles']['90']
        emp = hi - lo
        gau = 2 * 1.2816 * a.std()
        save = f'{100 * (1 - emp / gau):.0f}%' if gau > 0 else '--'
        flag = '' if v['reliable'] else '  (thin)'
        print(f"c{v['src_cam']}->c{v['dst_cam']}{'':<4}{v['n']:>5}{v['prob']:>8.2f}"
              f"{v['median']:>9.1f}{f'[{lo:.0f}, {hi:.0f}]s':>20}"
              f"{gau:>12.0f}s{save:>8}{flag}")

    print(f'\nSaved -> {args.out_path}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--corr_path', default='topology_relaxed/correspondences_fixed.json')
    p.add_argument('--out_path', default='topology_motion/topology_empirical.json')
    p.add_argument('--min_n', type=int, default=3,
                   help='routes with fewer observed trips are kept but marked unreliable')
    main(p.parse_args())
