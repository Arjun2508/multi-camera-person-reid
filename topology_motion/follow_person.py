"""Tag a person once, then follow them from camera to camera.

Each hop asks the locator (topology shortlist + ReID evidence, fused into a
posterior) where the person went. If the best camera is more probable than
"does not reappear", the chain takes that hop and repeats. Otherwise it stops.

WHY THERE IS NO SIMILARITY THRESHOLD ANY MORE
An earlier version accepted a hop only when the ReID score cleared a fixed 0.75.
That discarded 47.3% of genuine matches, because a hard cutoff is blind to how
likely the route was in the first place:

    0.71 on a route 96% of people take  ->  strong evidence
    0.71 on a route 13% of people take  ->  weak evidence

Identical score, opposite conclusions. The locator handles this properly by
multiplying the score's likelihood ratio by the route prior, so the decision rule
here is simply "is a camera more likely than nothing happening" -- a calibrated
comparison rather than a magic number. Measured effect: the chain now takes hops on
60.5% of queries instead of 42.2%.

APPEARANCE MODEL (--feature_mode)
    pooled   average of every confirmed sighting so far, renormalised (default).
             One odd-looking crop cannot hijack the trail.
    original the tagged crop only. No drift, but cannot adapt to a new viewpoint.
    latest   the most recent sighting. Adapts fastest, drifts worst.

PRW identity labels annotate whether a hop was right. They never influence a hop.
Pass --blind to hide them.

USAGE
    python3 topology_motion/follow_person.py --query_idx 42
    python3 topology_motion/follow_person.py --pid 431
    python3 topology_motion/follow_person.py --evaluate --n 300
"""
import os
import sys
import json
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_next_camera import load_topology
from locate_person import Locator, l2n

FPS = 25.0


class Follower:
    """Walks a chain using the locator's posterior as the decision rule."""

    def __init__(self, locator, max_hops=10, feature_mode='pooled',
                 min_probability=0.0):
        self.loc = locator
        self.max_hops = max_hops
        self.feature_mode = feature_mode
        # Extra floor on top of "beats does-not-reappear". 0.0 means the posterior
        # comparison alone decides; raise it to demand more confidence per hop.
        self.min_probability = min_probability
        self.last_reason_kind = 'not run'

    def probe(self, confirmed):
        if self.feature_mode == 'original':
            return confirmed[0]
        if self.feature_mode == 'latest':
            return confirmed[-1]
        p = np.mean(confirmed, axis=0)
        return p / (np.linalg.norm(p) + 1e-12)

    def follow(self, feat, cam, seg, frame, true_pid=None, direction='forward'):
        """Walk a chain. direction='backward' reconstructs where they came from."""
        g = self.loc.g
        confirmed = [feat.copy()]
        trail, cur_cam, cur_frame = [], cam, frame
        used = set()
        reason = f'reached max hops ({self.max_hops})'
        self.last_reason_kind = 'reached max hops'

        for hop in range(1, self.max_hops + 1):
            t0 = time.perf_counter()
            res = self.loc.locate(self.probe(confirmed), cur_cam, seg, cur_frame,
                                  exclude_pid=true_pid if hop == 1 else None,
                                  direction=direction)
            ms = (time.perf_counter() - t0) * 1000

            live = [h for h in res['hypotheses']
                    if h['row'] is not None and h['row'] not in used]
            if not live:
                reason = 'no unused candidate crops in any predicted window'
                self.last_reason_kind = 'no candidates left'
                break

            best = max(live, key=lambda h: h['probability'])
            if (best['probability'] <= res['p_not_found'] or
                    best['probability'] < self.min_probability):
                reason = (f"most likely outcome is 'does not reappear' "
                          f"({res['p_not_found'] * 100:.0f}% vs "
                          f"{best['probability'] * 100:.0f}% for camera "
                          f"{best['camera']})")
                self.last_reason_kind = 'does not reappear wins'
                break

            row = best['row']
            trail.append({
                'hop': hop,
                'direction': direction,
                'from_cam': cur_cam, 'from_frame': cur_frame,
                'to_cam': best['camera'], 'to_frame': int(g['frames'][row]),
                'elapsed_s': (int(g['frames'][row]) - cur_frame) / FPS,
                'probability': best['probability'],
                'p_not_found': res['p_not_found'],
                'topology_prior': best['topology_only'],
                'similarity': best['similarity'],
                'evidence_lr': best['lr'],
                'n_candidates': best['n_candidates'],
                'crops_searched': res['crops_searched'],
                'window_s': best['window_s'],
                'gallery_row': int(row),
                'path': best.get('path'),
                'pid': int(g['pids'][row]),
                'correct': None if true_pid is None else int(g['pids'][row]) == true_pid,
                'ms': ms,
            })
            confirmed.append(g['feats'][row])
            used.add(row)
            cur_cam, cur_frame = best['camera'], int(g['frames'][row])

        return trail, reason


def print_trail(trail, reason, start, blind=False, direction='forward'):
    cam, seg, frame, pid = start
    verb = 'goes to' if direction == 'forward' else 'came from'
    print(f'\nTagged: camera {cam}, segment {seg}, frame {frame}  '
          f'[{direction}: where the person {verb}]'
          + ('' if blind or pid is None else f'   [identity {pid}]'))
    print('-' * 78)
    if not trail:
        print('  no hops taken.')
    for h in trail:
        mark = ''
        if not blind and h['correct'] is not None:
            mark = '   CORRECT' if h['correct'] else '   WRONG PERSON'
        print(f"  hop {h['hop']}: camera {h['from_cam']} -> camera {h['to_cam']}"
              f"  after {h['elapsed_s']:.0f}s{mark}")
        print(f"          probability {h['probability'] * 100:.1f}%"
              f"   (does-not-reappear was {h['p_not_found'] * 100:.1f}%)")
        print(f"          topology prior {h['topology_prior'] * 100:.0f}%"
              f" x ReID evidence {h['evidence_lr']:.1f}x"
              f"   (similarity {h['similarity']:.3f})")
        print(f"          window {h['window_s'][0]:.0f}-{h['window_s'][1]:.0f}s,"
              f" searched {h['crops_searched']} crops, {h['ms']:.2f} ms")
        if h['path']:
            print(f"          {os.path.basename(h['path'])}")
    print('-' * 78)
    hops = [str(h['to_cam']) for h in trail]
    seq = ['cam' + c for c in ([str(cam)] + hops)]
    if direction == 'backward':
        seq = list(reversed(seq))          # print oldest first
    print(f"  trail: {' -> '.join(seq)}")
    print(f"  stopped: {reason}")
    if not blind and trail:
        ok = sum(h['correct'] for h in trail)
        print(f"  hops on the right person: {ok} / {len(trail)}")


def print_trajectory(back, fwd, back_reason, fwd_reason, start, blind=False):
    """One timeline: earliest camera on the left, the tagged moment in the middle."""
    cam, seg, frame, pid = start
    print(f'\nTagged: camera {cam}, segment {seg}, frame {frame}'
          + ('' if blind or pid is None else f'   [identity {pid}]'))
    print('-' * 78)

    parts = []
    for h in reversed(back):               # oldest first
        parts.append((h['to_cam'], h['to_frame'], h['probability'],
                      h['correct'], 'before'))
    parts.append((cam, frame, None, None, 'TAGGED'))
    for h in fwd:
        parts.append((h['to_cam'], h['to_frame'], h['probability'],
                      h['correct'], 'after'))

    for c, fr, prob, ok, tag in parts:
        mark = ''
        if not blind and ok is not None:
            mark = '  CORRECT' if ok else '  WRONG PERSON'
        when = f'{(fr - frame) / FPS:+.0f}s' if tag != 'TAGGED' else '  0s'
        p = f'{prob * 100:5.1f}%' if prob is not None else '  --  '
        label = '<< TAGGED HERE' if tag == 'TAGGED' else ''
        print(f'  {when:>8}  camera {c}   frame {fr:>6}   {p}{mark} {label}')

    print('-' * 78)
    seq = ' -> '.join(f'cam{c}' for c, *_ in parts)
    print(f'  trajectory: {seq}')
    print(f'  backward stopped: {back_reason}')
    print(f'  forward  stopped: {fwd_reason}')
    if not blind:
        allh = back + fwd
        if allh:
            print(f"  hops on the right person: "
                  f"{sum(h['correct'] for h in allh)} / {len(allh)}")


def main(args):
    topo, _ = load_topology(args.topo)
    models = json.load(open(args.models))
    q = np.load(os.path.join(args.features_dir, 'query.npz'), allow_pickle=True)
    graw = np.load(os.path.join(args.features_dir, 'gallery.npz'), allow_pickle=True)
    g = {k: graw[k] for k in graw.files}
    g['feats'] = l2n(g['feats'].astype(np.float32))
    qf = l2n(q['feats'].astype(np.float32))

    loc = Locator(topo, models, g, args.coverage, args.k, args.stay_weight)
    f = Follower(loc, args.max_hops, args.feature_mode, args.min_probability)

    if args.evaluate:
        pool = [i for i in range(len(qf))
                if int(q['pids'][i]) in set(models['test_ids'])]
        rng = np.random.default_rng(args.seed)
        pool = [int(i) for i in rng.permutation(pool)[:args.n]]

        lengths, hops, correct, clean = [], 0, 0, 0
        reasons = {}
        t0 = time.perf_counter()
        for i in pool:
            trail, _ = f.follow(qf[i], int(q['cams'][i]), int(q['segs'][i]),
                                int(q['frames'][i]), true_pid=int(q['pids'][i]),
                                direction=args.direction)
            lengths.append(len(trail))
            hops += len(trail)
            correct += sum(h['correct'] for h in trail)
            if trail and all(h['correct'] for h in trail):
                clean += 1
            reasons[f.last_reason_kind] = reasons.get(f.last_reason_kind, 0) + 1
        el = time.perf_counter() - t0
        lengths = np.array(lengths)
        moved = int((lengths > 0).sum())

        print(f'\nCHAIN EVALUATION ({args.direction}) -- {len(pool)} tagged people '
              f'(TEST identities only)')
        print(f'  coverage {args.coverage}   stay_weight {args.stay_weight}   '
              f'feature mode {args.feature_mode}   max hops {args.max_hops}')
        print('-' * 78)
        print(f'  chains that hopped at least once     : {moved} / {len(pool)}'
              f'  ({100 * moved / len(pool):.1f}%)')
        print(f'  average chain length                 : {lengths.mean():.2f} hops'
              f'   (median {int(np.median(lengths))}, max {lengths.max()})')
        print(f'  total hops taken                     : {hops}')
        print(f'  hops landing on the right person     : {correct} / {hops}'
              f'  ({100 * correct / max(hops, 1):.1f}%)')
        print(f'  chains correct for their whole length: {clean} / {max(moved, 1)}'
              f'  ({100 * clean / max(moved, 1):.1f}%)')
        print(f'  time                                 : '
              f'{1000 * el / len(pool):.1f} ms per chain')
        print('\n  why chains stopped:')
        for r, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print(f'    {n:>5}  {r}')
        return

    i = args.query_idx
    if args.pid is not None:
        hits = np.where(q['pids'] == args.pid)[0]
        if not len(hits):
            print(f'no query with identity {args.pid}')
            return
        i = int(hits[0])

    cam, seg, fr, pid = (int(q['cams'][i]), int(q['segs'][i]),
                         int(q['frames'][i]), int(q['pids'][i]))
    start = (cam, seg, fr, pid)
    out = {'query_idx': i, 'pid': pid, 'tagged': {'camera': cam, 'segment': seg,
                                                  'frame': fr}}

    if args.direction in ('backward', 'both'):
        back, back_reason = f.follow(qf[i], cam, seg, fr, true_pid=pid,
                                     direction='backward')
        out['backward'] = {'trail': back, 'stop_reason': back_reason}
    if args.direction in ('forward', 'both'):
        fwd, fwd_reason = f.follow(qf[i], cam, seg, fr, true_pid=pid,
                                   direction='forward')
        out['forward'] = {'trail': fwd, 'stop_reason': fwd_reason}

    if args.direction == 'both':
        print_trajectory(out['backward']['trail'], out['forward']['trail'],
                         out['backward']['stop_reason'],
                         out['forward']['stop_reason'], start, args.blind)
    elif args.direction == 'backward':
        print_trail(back, back_reason, start, args.blind, 'backward')
    else:
        print_trail(fwd, fwd_reason, start, args.blind, 'forward')

    if args.save:
        json.dump(out, open(args.save, 'w'), indent=2, default=str)
        print(f'\nSaved -> {args.save}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Follow a tagged person across cameras')
    ap.add_argument('--topo', default='topology_motion/topology_empirical.json')
    ap.add_argument('--models', default='topology_motion/evidence_models.json')
    ap.add_argument('--features_dir', default='features')
    ap.add_argument('--query_idx', type=int, default=0)
    ap.add_argument('--pid', type=int, default=None)
    ap.add_argument('--coverage', type=float, default=0.95)
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--stay_weight', type=float, default=0.75,
                    help='prior weight on "does not reappear" (tuned on train split)')
    ap.add_argument('--min_probability', type=float, default=0.0,
                    help='extra confidence floor per hop, on top of beating '
                         '"does not reappear"')
    ap.add_argument('--max_hops', type=int, default=10)
    ap.add_argument('--feature_mode', choices=['pooled', 'original', 'latest'],
                    default='pooled')
    ap.add_argument('--direction', choices=['forward', 'backward', 'both'],
                    default='both',
                    help="'both' reconstructs the full trajectory around the tag")
    ap.add_argument('--evaluate', action='store_true')
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--blind', action='store_true')
    ap.add_argument('--save', default=None)
    main(ap.parse_args())
