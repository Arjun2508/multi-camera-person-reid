"""Locate a specific person: topology narrows the search, ReID decides the answer.

This replaces the guessing in predict_next_camera.py. That function never received
the person's appearance at all -- two different people leaving camera 3 at the same
moment got identical predictions, because its confidence was a population statistic
(P(destination | somebody leaves)) dressed up as a belief about an individual.

The work is offline. Every frame already exists, so there is no reason to guess:
we can go and look. Topology's job is only to stop us looking everywhere.

    topology  ->  which 3 cameras and which time windows are worth opening
    ReID      ->  who is actually in them
    combined  ->  the probability actually reported

HOW THE PROBABILITY IS BUILT

Hypotheses for a person last seen on camera A:
    H_c : they reappear on camera c   (one per candidate camera)
    H_0 : they do not reappear on any of them (stayed put, or left the network)

Prior, from topology and the fitted leave-rate:
    P(H_c) = P(leaves camera A) x P(c | leaves)
    P(H_0) = 1 - P(leaves camera A)

Evidence: inside each candidate window we take the best-matching crop and its
cosine similarity s_c. From the fitted model we know how a genuine match scores
versus a coincidence, giving a likelihood ratio

    LR_c = P(s_c | same person) / P(s_c | different person)

Because every hypothesis explains the OTHER cameras' scores identically (as
coincidences), all those terms cancel, leaving

    P(H_c | evidence)  proportional to  P(H_c) x LR_c
    P(H_0 | evidence)  proportional to  P(H_0)

then normalised. So a strong ReID match can overturn a weak topology prior, and a
weak match on a popular route correctly collapses to "probably did not go anywhere".

    python3 topology_motion/locate_person.py --query_idx 42
"""
import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_next_camera import load_topology, predict

FPS = 25.0


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


class Locator:
    def __init__(self, topo, models, gallery, coverage=0.95, k=3, stay_weight=1.0):
        self.topo = topo
        self.g = gallery
        self.coverage = coverage
        self.k = k
        # Weight on the "does not reappear" hypothesis. 1.0 is the straight
        # probability 1 - P(leaves). Values below 1 make the system readier to
        # commit to a camera when ReID has found something; above 1, more cautious.
        # Tuned on the train split, never on test -- see evaluate_location.py --sweep.
        self.stay_weight = stay_weight
        self.p_leave = {int(c): v for c, v in models['p_leave'].items()}
        self.p_leave_default = models['p_leave_default']
        # Mirror-image priors for backward tracking. Older model files predate
        # these, so fall back to the forward ones rather than crashing.
        self.p_arrive = {int(c): v for c, v in models.get('p_arrive', {}).items()}
        self.p_arrive_default = models.get('p_arrive_default',
                                           models['p_leave_default'])
        self.edges = np.array(models['sim_bin_edges'])
        self.h_same = np.array(models['p_sim_given_same'])
        self.h_diff = np.array(models['p_sim_given_diff'])

    def likelihood_ratio(self, sim):
        """How much more likely is this score if the match is genuine?"""
        j = int(np.clip(np.searchsorted(self.edges, sim, side='right') - 1,
                        0, len(self.h_same) - 1))
        return float(self.h_same[j] / self.h_diff[j])

    def locate(self, feat, cam, seg, frame, exclude_pid=None, direction='forward'):
        """Return ranked hypotheses, each with a genuine posterior probability.

        direction='forward'   where does this person go next?
        direction='backward'  where did this person come from?

        The two are structurally identical: the topology is read the other way, the
        search window is mirrored around the anchor frame, and the "nothing
        happened" prior becomes P(did not arrive from another camera) instead of
        P(does not leave). The ReID evidence model is shared -- how alike two crops
        of one person look does not depend on which came first.
        """
        g = self.g
        preds = predict(self.topo, cam, k=self.k, coverage=self.coverage,
                        direction=direction)
        if direction == 'forward':
            p_move = self.p_leave.get(int(cam), self.p_leave_default)
        else:
            p_move = self.p_arrive.get(int(cam), self.p_arrive_default)

        # Topology priors, renormalised across the shortlist we actually search.
        total = sum(p['confidence'] for p in preds) or 1.0
        hyps, n_searched = [], 0

        for p in preds:
            # Signed offsets, so one rule covers both directions.
            lo, hi = p['offset_s']
            m = np.where((g['cams'] == p['camera']) & (g['segs'] == seg) &
                         (g['frames'] >= frame + lo * FPS) &
                         (g['frames'] <= frame + hi * FPS))[0]
            if exclude_pid is not None:
                m = m[~((g['pids'][m] == exclude_pid) & (g['cams'][m] == cam))]
            prior = p_move * (p['confidence'] / total)

            if not len(m):
                # Nothing was recorded there in that window, so the person cannot be
                # confirmed on this camera. No evidence, no posterior mass.
                hyps.append({'camera': p['camera'], 'prior': prior, 'lr': 0.0,
                             'similarity': None, 'row': None,
                             'n_candidates': 0, 'window_s': p['window_s'],
                             'offset_s': (lo, hi),
                             'topology_only': p['confidence']})
                continue

            n_searched += len(m)
            sims = g['feats'][m] @ feat
            b = int(np.argmax(sims))
            s = float(sims[b])
            hyps.append({'camera': p['camera'], 'prior': prior,
                         'lr': self.likelihood_ratio(s), 'similarity': s,
                         'row': int(m[b]), 'n_candidates': int(len(m)),
                         'window_s': p['window_s'], 'offset_s': (lo, hi),
                         'topology_only': p['confidence']})

        scores = [h['prior'] * h['lr'] for h in hyps]
        stay = (1.0 - p_move) * self.stay_weight
        z = sum(scores) + stay
        for h, sc in zip(hyps, scores):
            h['probability'] = sc / z
            path = self.g.get('paths')
            h['path'] = str(path[h['row']]) if (path is not None and
                                                h['row'] is not None) else None
            h['pid'] = int(g['pids'][h['row']]) if h['row'] is not None else None

        hyps.sort(key=lambda h: -h['probability'])
        return {'hypotheses': hyps,
                'p_not_found': stay / z,
                'p_move_prior': p_move,
                'p_leave_prior': p_move,      # kept for older callers
                'direction': direction,
                'crops_searched': n_searched,
                'gallery_size': len(g['pids'])}


def format_result(res, cam, frame):
    out = [f'Person last seen on camera {cam}, frame {frame}.',
           f'Topology shortlisted {len(res["hypotheses"])} cameras; '
           f'searched {res["crops_searched"]} crops '
           f'of {res["gallery_size"]} ({100 * res["crops_searched"] / res["gallery_size"]:.1f}%).',
           '', f'  {"outcome":<26}{"probability":>13}{"ReID match":>13}'
               f'{"topology alone":>17}', '  ' + '-' * 69]
    for h in res['hypotheses']:
        sim = f"{h['similarity']:.3f}" if h['similarity'] is not None else 'nothing there'
        bar = '#' * int(round(h['probability'] * 20))
        out.append(f"  camera {h['camera']}  {bar:<17}{h['probability'] * 100:>12.1f}%"
                   f"{sim:>13}{h['topology_only'] * 100:>16.1f}%")
        if h['window_s']:
            out.append(f"      window {h['window_s'][0]:.0f}-{h['window_s'][1]:.0f}s, "
                       f"{h['n_candidates']} crops, "
                       f"evidence x{h['lr']:.2f}")
    bar = '#' * int(round(res['p_not_found'] * 20))
    out.append(f"  does not reappear  {bar:<17}{res['p_not_found'] * 100:>11.1f}%"
               f"{'--':>13}{'--':>16}")
    out.append('')
    out.append(f"  (prior: {res['p_leave_prior'] * 100:.0f}% of people on camera "
               f"{cam} go on to another camera at all)")
    return '\n'.join(out)


def main(args):
    topo, _ = load_topology(args.topo)
    models = json.load(open(args.models))
    q = np.load(os.path.join(args.features_dir, 'query.npz'), allow_pickle=True)
    graw = np.load(os.path.join(args.features_dir, 'gallery.npz'), allow_pickle=True)
    g = {k: graw[k] for k in graw.files}
    g['feats'] = l2n(g['feats'].astype(np.float32))
    qf = l2n(q['feats'].astype(np.float32))

    i = args.query_idx
    if args.pid is not None:
        hits = np.where(q['pids'] == args.pid)[0]
        if not len(hits):
            print(f'no query with identity {args.pid}')
            return
        i = int(hits[0])

    loc = Locator(topo, models, g, args.coverage, args.k, args.stay_weight)
    res = loc.locate(qf[i], int(q['cams'][i]), int(q['segs'][i]),
                     int(q['frames'][i]), exclude_pid=int(q['pids'][i]))
    print()
    print(format_result(res, int(q['cams'][i]), int(q['frames'][i])))

    if not args.blind:
        truth = int(q['pids'][i])
        best = res['hypotheses'][0] if res['hypotheses'] else None
        # Whichever hypothesis actually won -- including "does not reappear".
        if best is None or res['p_not_found'] > best['probability']:
            gt_moves = ((graw['pids'] == truth) & (graw['segs'] == int(q['segs'][i])) &
                        (graw['frames'] > int(q['frames'][i])) &
                        (graw['cams'] != int(q['cams'][i]))).any()
            verdict = 'WRONG (they did reappear)' if gt_moves else 'CORRECT'
            print(f"\n  [ground truth] system answered 'does not reappear' -> {verdict}")
        else:
            print(f"\n  [ground truth] tagged identity {truth}; system answered "
                  f"camera {best['camera']} matching identity {best['pid']} -> "
                  f"{'CORRECT' if best['pid'] == truth else 'WRONG'}")

    if args.save:
        json.dump(res, open(args.save, 'w'), indent=2, default=str)
        print(f'\nSaved -> {args.save}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--topo', default='topology_motion/topology_empirical.json')
    ap.add_argument('--models', default='topology_motion/evidence_models.json')
    ap.add_argument('--features_dir', default='features')
    ap.add_argument('--query_idx', type=int, default=0)
    ap.add_argument('--pid', type=int, default=None)
    ap.add_argument('--coverage', type=float, default=0.95)
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--stay_weight', type=float, default=0.35,
                    help='prior weight on "does not reappear"; tuned on the train split')
    ap.add_argument('--blind', action='store_true')
    ap.add_argument('--save', default=None)
    main(ap.parse_args())
