"""Evaluate the combined locator on the held-out TEST identities.

Three systems, same test set:

  TOPOLOGY ONLY   the old predict_next_camera behaviour. Ranks cameras by how many
                  people historically took each route. Never looks at the person.

  REID ONLY       no topology. Search every later crop on every other camera in the
                  segment and take the best match. Maximum accuracy available from
                  appearance alone, and the slowest thing you could do.

  COMBINED        topology shortlists 3 cameras and time windows; ReID scores what
                  is inside them; the two are fused into a posterior that can also
                  say "this person did not go anywhere".

Reported on every query in the test split, INCLUDING people who never move. That
matters: measuring only on people who did transition is what made the old
confidence look calibrated when it was not.

    python3 topology_motion/evaluate_location.py
"""
import os
import sys
import json
import time
import argparse
import collections
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_next_camera import load_topology, predict
from locate_person import Locator, l2n

FPS = 25.0


def main(args):
    topo, _ = load_topology(args.topo)
    models = json.load(open(args.models))
    q = np.load(os.path.join(args.features_dir, 'query.npz'), allow_pickle=True)
    graw = np.load(os.path.join(args.features_dir, 'gallery.npz'), allow_pickle=True)
    g = {k: graw[k] for k in graw.files}
    g['feats'] = l2n(g['feats'].astype(np.float32))
    qf = l2n(q['feats'].astype(np.float32))
    gp, gc, gs, gf = g['pids'], g['cams'], g['segs'], g['frames']
    N_GAL = len(gp)

    index = collections.defaultdict(list)
    for r in np.lexsort((gf, gs, gp)):
        index[(int(gp[r]), int(gs[r]))].append(r)

    # A prediction counts as correct if it names ANY camera the person genuinely
    # appears on later in this segment. The earlier version demanded the
    # chronologically FIRST one, which scored a correct find as wrong whenever the
    # person showed up on two cameras and the system picked the second. For a
    # "find this person again" tool, either answer is a success.
    def build_truth(id_set):
        out = []
        for i in range(len(qf)):
            if int(q['pids'][i]) not in id_set:
                continue
            pid, cam, seg, fr = (int(q['pids'][i]), int(q['cams'][i]),
                                 int(q['segs'][i]), int(q['frames'][i]))
            later = [r for r in index.get((pid, seg), ())
                     if gf[r] > fr and gc[r] != cam]
            true_cams = {int(gc[r]) for r in later}
            out.append({'i': i, 'pid': pid, 'cam': cam, 'seg': seg, 'frame': fr,
                        'moves': bool(true_cams), 'true_cams': true_cams,
                        'first_cam': int(gc[later[0]]) if later else None})
        return out

    test_truth = build_truth(set(models['test_ids']))
    n_move = sum(t['moves'] for t in test_truth)
    print(f"TEST split: {len(models['test_ids'])} identities, "
          f'{len(test_truth)} query rows')
    print(f'  of those, {n_move} actually move to another camera '
          f'({100 * n_move / len(test_truth):.1f}%), '
          f'{len(test_truth) - n_move} never do\n')

    loc = Locator(topo, models, g, args.coverage, args.k, args.stay_weight)

    def run(mode, truth):
        correct = correct_move = found = 0
        said_stay_right = said_stay = 0
        crops, lats, probs, hits = [], [], [], []
        for t in truth:
            t0 = time.perf_counter()
            if mode == 'topology':
                preds = predict(topo, t['cam'], k=args.k, coverage=args.coverage)
                top = preds[0]['camera'] if preds else None
                prob = preds[0]['confidence'] if preds else 0.0
                n = 0
                for p in preds:
                    lo, hi = p['window_s']
                    n += int(((gc == p['camera']) & (gs == t['seg']) &
                              (gf >= t['frame'] + lo * FPS) &
                              (gf <= t['frame'] + hi * FPS)).sum())
                pid_found = None
            elif mode == 'reid':
                m = np.where((gs == t['seg']) & (gc != t['cam']) &
                             (gf > t['frame']))[0]
                m = m[~((gp[m] == t['pid']) & (gc[m] == t['cam']))]
                n = len(m)
                if n:
                    sims = g['feats'][m] @ qf[t['i']]
                    b = int(np.argmax(sims))
                    top, pid_found = int(gc[m[b]]), int(gp[m[b]])
                    prob = float(sims[b])
                else:
                    top, pid_found, prob = None, None, 0.0
            else:
                r = loc.locate(qf[t['i']], t['cam'], t['seg'], t['frame'],
                               exclude_pid=t['pid'])
                n = r['crops_searched']
                best = r['hypotheses'][0] if r['hypotheses'] else None
                if best is None or r['p_not_found'] > best['probability']:
                    top, pid_found, prob = None, None, r['p_not_found']
                else:
                    top, pid_found, prob = best['camera'], best['pid'], best['probability']
            lats.append((time.perf_counter() - t0) * 1000)
            crops.append(n)

            # "Correct" means the whole answer is right, including saying
            # nothing-happened when nothing happened.
            if t['moves']:
                ok = (top in t['true_cams'])
                correct_move += ok
                if pid_found is not None:
                    found += (pid_found == t['pid'])
            else:
                ok = (top is None)
                said_stay_right += ok
            said_stay += (top is None)
            correct += ok
            if mode == 'combined':
                probs.append(prob)   # prob already is p_not_found when top is None
                hits.append(int(ok))
        N = len(truth)
        movers = sum(t['moves'] for t in truth)
        return {'accuracy': 100 * correct / max(N, 1),
                'on_movers': 100 * correct_move / max(movers, 1),
                'stay_recall': 100 * said_stay_right / max(N - movers, 1),
                'said_stay': said_stay,
                'identity_found': 100 * found / max(movers, 1),
                'crops': float(np.mean(crops)),
                'reduction': 100 * (1 - np.mean(crops) / N_GAL),
                'ms': float(np.mean(lats)), 'probs': probs, 'hits': hits}

    if args.sweep:
        # Tuned against the TRAIN identities only, so the reported test numbers
        # never see the value that was chosen for them.
        train_truth = build_truth(set(models['train_ids']))
        print(f'Tuning stay_weight on {len(train_truth)} TRAIN rows '
              f'(test rows untouched)')
        print(f"  {'stay_weight':>12}{'overall':>10}{'movers':>9}{'stays':>9}")
        best = None
        for w in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5):
            loc.stay_weight = w
            r = run('combined', train_truth)
            print(f'  {w:>12.2f}{r["accuracy"]:>9.1f}%{r["on_movers"]:>8.1f}%'
                  f'{r["stay_recall"]:>8.1f}%')
            if best is None or r['accuracy'] > best[1]:
                best = (w, r['accuracy'])
        loc.stay_weight = best[0]
        print(f'\n  chosen on train: stay_weight={best[0]} '
              f'({best[1]:.1f}% overall on train)\n')
    else:
        loc.stay_weight = args.stay_weight

    res = {m: run(m, test_truth) for m in ('topology', 'reid', 'combined')}

    print('=' * 100)
    print(f"{'system':<32}{'overall':>10}{'movers':>9}{'stays':>9}"
          f"{'identity':>10}{'crops':>9}{'saved':>8}{'ms':>8}")
    print('-' * 100)
    for key, label in (('reid', 'WITHOUT TOPOLOGY (ReID all)'),
                       ('combined', 'WITH TOPOLOGY (shortlist+ReID)'),
                       ('topology', '[diagnostic] topology alone')):
        r = res[key]
        ident = '--' if key == 'topology' else f"{r['identity_found']:.1f}%"
        print(f"{label:<32}{r['accuracy']:>9.1f}%{r['on_movers']:>8.1f}%"
              f"{r['stay_recall']:>8.1f}%{ident:>10}{r['crops']:>9.0f}"
              f"{r['reduction']:>7.1f}%{r['ms']:>8.3f}")
    print('=' * 100)
    print('  overall  : correct on every query, including "they did not move"')
    print('  movers   : correct camera, among people who did move')
    print('  stays    : correctly said "did not reappear", among people who did not')
    print('  identity : the matched crop is genuinely the same person')

    c = res['combined']
    if c['probs']:
        print('\nCALIBRATION of the combined probability, over ALL test queries')
        print(f"  {'stated':>14}{'n':>7}{'avg stated':>13}{'actually right':>17}")
        pr, hi = np.array(c['probs']), np.array(c['hits'])
        for a, b in zip(np.arange(0, 1, 0.2), np.arange(0.2, 1.01, 0.2)):
            m = (pr >= a) & ((pr < b) if b < 1 else (pr <= b))
            if m.sum() >= 10:
                print(f"  {f'{a:.0%}-{b:.0%}':>14}{int(m.sum()):>7}"
                      f"{100 * pr[m].mean():>12.1f}%{100 * hi[m].mean():>16.1f}%")

    if args.save:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk not in ('probs', 'hits')}
                   for k, v in res.items()}, open(args.save, 'w'), indent=2)
        print(f'\nSaved -> {args.save}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--topo', default='topology_motion/topology_empirical.json')
    ap.add_argument('--models', default='topology_motion/evidence_models.json')
    ap.add_argument('--features_dir', default='features')
    ap.add_argument('--coverage', type=float, default=0.95)
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--stay_weight', type=float, default=0.35)
    ap.add_argument('--sweep', action='store_true',
                    help='tune stay_weight on TRAIN identities before reporting test')
    ap.add_argument('--save', default='topology_motion/location_results.json')
    main(ap.parse_args())
