"""Fit the two things the locator needs, on a held-out TRAIN split.

The topology already tells us P(destination | the person goes somewhere). That is a
conditional probability, and reporting it as if it were a belief about a specific
person is wrong in two ways. This fits the missing pieces:

  1. P(leaves | camera)
     How often does a person on this camera reappear on ANY other camera at all?
     On PRW this ranges from 17.9% (camera 1) to 99.7% (camera 2). Without it, a
     camera whose only known route is "to camera 4" reports 100% confidence even
     though four out of five people there never move.

  2. P(similarity | same person) and P(similarity | different person)
     Turns a raw ReID cosine score into evidence. Their ratio is the likelihood
     ratio: how much more likely is this score if the match is genuine than if it
     is a coincidence. Stored as smoothed histograms rather than fitted Gaussians,
     because we already learned on this project that assuming a bell curve without
     checking is how you get burnt.

SPLIT
Identities are split in half by a hash of the person id, so the same person can
never appear in both halves. Everything here is fitted on TRAIN only; the locator
is evaluated on TEST. Without this, P(leaves) would be measured on the test set and
the whole result would be circular.

    python3 topology_motion/fit_models.py

Output: topology_motion/evidence_models.json
"""
import os
import sys
import json
import argparse
import collections
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_next_camera import load_topology, predict

FPS = 25.0
N_BINS = 24
SIM_LO, SIM_HI = 0.2, 1.0


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def split_ids(pids, frac=0.5, seed=0):
    """Split identities (not rows) so no person spans both halves."""
    uniq = np.unique(pids)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(uniq)
    cut = int(len(shuffled) * frac)
    return set(shuffled[:cut].tolist()), set(shuffled[cut:].tolist())


def next_appearance(pid, cam, seg, frame, index, gc, gf):
    """First sighting on a DIFFERENT camera strictly after `frame`."""
    for r in index.get((pid, seg), ()):
        if gf[r] > frame and gc[r] != cam:
            return r
    return None


def previous_appearance(pid, cam, seg, frame, index, gc, gf):
    """Last sighting on a DIFFERENT camera strictly before `frame`.

    index lists are sorted by frame, so walking backwards finds the latest one.
    """
    for r in reversed(index.get((pid, seg), ())):
        if gf[r] < frame and gc[r] != cam:
            return r
    return None


def main(args):
    topo, _ = load_topology(args.topo)
    q = np.load(os.path.join(args.features_dir, 'query.npz'), allow_pickle=True)
    g = np.load(os.path.join(args.features_dir, 'gallery.npz'), allow_pickle=True)
    qf = l2n(q['feats'].astype(np.float32))
    gfeat = l2n(g['feats'].astype(np.float32))
    gp, gc, gs, gf = g['pids'], g['cams'], g['segs'], g['frames']

    index = collections.defaultdict(list)
    for r in np.lexsort((gf, gs, gp)):
        index[(int(gp[r]), int(gs[r]))].append(r)

    train_ids, test_ids = split_ids(q['pids'], args.train_frac, args.seed)
    train_rows = [i for i in range(len(qf)) if int(q['pids'][i]) in train_ids]
    print(f'Identities: {len(train_ids)} train / {len(test_ids)} test')
    print(f'Query rows used for fitting: {len(train_rows)} / {len(qf)}\n')

    # ------------------------------- P(leaves | camera) and P(arrived | camera)
    # Two mirror-image quantities. Forward tracking needs to know how often anyone
    # on this camera goes on somewhere else at all; backward tracking needs how
    # often someone on this camera got here FROM another camera rather than simply
    # walking into the scene. They are not the same number.
    leaves = collections.defaultdict(lambda: [0, 0])
    arrives = collections.defaultdict(lambda: [0, 0])
    for i in train_rows:
        pid, cam, seg, fr = (int(q['pids'][i]), int(q['cams'][i]),
                             int(q['segs'][i]), int(q['frames'][i]))
        leaves[cam][0] += 1
        leaves[cam][1] += next_appearance(pid, cam, seg, fr, index, gc, gf) is not None
        arrives[cam][0] += 1
        arrives[cam][1] += previous_appearance(pid, cam, seg, fr, index,
                                               gc, gf) is not None

    p_leave, p_arrive = {}, {}
    print('Transition rates -- fitted on TRAIN identities only')
    print(f"  {'camera':<9}{'n':>7}{'P(leaves)':>12}{'P(arrived)':>13}")
    for c in sorted(leaves):
        n, k = leaves[c]
        na, ka = arrives[c]
        # Laplace smoothing keeps a thinly-observed camera from claiming 0% or 100%.
        p_leave[str(c)] = (k + 1) / (n + 2)
        p_arrive[str(c)] = (ka + 1) / (na + 2)
        print(f'  cam{c:<6}{n:>7}{100 * p_leave[str(c)]:>11.1f}%'
              f'{100 * p_arrive[str(c)]:>12.1f}%')

    # ------------------------------------- P(similarity | same) and | different
    # Collected exactly as the locator will see them: the best-scoring crop inside
    # each predicted camera window. Anything else would be fitting a distribution
    # the system never encounters.
    same, diff = [], []
    for i in train_rows:
        pid, cam, seg, fr = (int(q['pids'][i]), int(q['cams'][i]),
                             int(q['segs'][i]), int(q['frames'][i]))
        for p in predict(topo, cam, k=args.k, coverage=args.coverage):
            lo, hi = p['window_s']
            m = np.where((gc == p['camera']) & (gs == seg) &
                         (gf >= fr + lo * FPS) & (gf <= fr + hi * FPS))[0]
            m = m[~((gp[m] == pid) & (gc[m] == cam))]
            if not len(m):
                continue
            sims = gfeat[m] @ qf[i]
            b = int(np.argmax(sims))
            (same if gp[m[b]] == pid else diff).append(float(sims[b]))

    same, diff = np.array(same), np.array(diff)
    edges = np.linspace(SIM_LO, SIM_HI, N_BINS + 1)

    def hist(a):
        h, _ = np.histogram(np.clip(a, SIM_LO, SIM_HI - 1e-9), bins=edges)
        h = h + 1.0                      # Laplace smoothing: no zero-probability bin
        return (h / h.sum()).tolist()

    h_same, h_diff = hist(same), hist(diff)

    print(f'\nReID evidence model -- {len(same)} genuine matches, '
          f'{len(diff)} coincidental')
    print(f'  genuine       : median {np.median(same):.3f}  '
          f'p10 {np.percentile(same, 10):.3f}')
    print(f'  coincidental  : median {np.median(diff):.3f}  '
          f'p90 {np.percentile(diff, 90):.3f}')
    print(f'\n  {"similarity":<14}{"P(genuine)":>12}{"P(coincid.)":>13}'
          f'{"likelihood ratio":>19}')
    for j in range(N_BINS):
        if h_same[j] < 5e-3 and h_diff[j] < 5e-3:
            continue
        lr = h_same[j] / h_diff[j]
        print(f'  {edges[j]:.2f}-{edges[j+1]:.2f}    {h_same[j]:>11.4f}'
              f'{h_diff[j]:>13.4f}{lr:>18.2f}x')

    out = {
        'p_leave': p_leave,
        'p_leave_default': float(np.mean(list(p_leave.values()))),
        'p_arrive': p_arrive,
        'p_arrive_default': float(np.mean(list(p_arrive.values()))),
        'sim_bin_edges': edges.tolist(),
        'p_sim_given_same': h_same,
        'p_sim_given_diff': h_diff,
        'n_same': int(len(same)), 'n_diff': int(len(diff)),
        'train_ids': sorted(int(x) for x in train_ids),
        'test_ids': sorted(int(x) for x in test_ids),
        'settings': {'coverage': args.coverage, 'k': args.k,
                     'train_frac': args.train_frac, 'seed': args.seed},
    }
    json.dump(out, open(args.out, 'w'), indent=1)
    print(f'\nSaved -> {args.out}')
    print('Fitted on TRAIN identities only. Evaluate on TEST via evaluate_location.py')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--topo', default='topology_motion/topology_empirical.json')
    ap.add_argument('--features_dir', default='features')
    ap.add_argument('--out', default='topology_motion/evidence_models.json')
    ap.add_argument('--coverage', type=float, default=0.95)
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--train_frac', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=0)
    main(ap.parse_args())
