"""Predict which camera a person walks into next, and when.

    Person last seen on camera 3 at frame 41000.
    ->  camera 5   in  15-34 s   confidence 96%
        camera 2   in  25-65 s   confidence  2%

Windows come from the observed travel times directly (see FINDINGS.md), never from a
fitted bell curve. `coverage` is the one dial: 0.8 keeps the middle 80% of observed
trips, which is a tight fast search; 0.9 is safer and wider.

Usable as a library (`predict`) or from the command line for a single lookup.
"""
import json
import argparse
import numpy as np

FPS = 25.0


def load_topology(path='topology_motion/topology_empirical.json'):
    raw = json.load(open(path))
    return {k: v for k, v in raw.items() if not k.startswith('_')}, raw.get('_meta', {})


def window_for(edge, coverage):
    """Cut the observed travel times at the requested coverage.

    coverage=0.8 -> the 10th to 90th percentile, i.e. the middle 80% of real trips.
    Percentiles are taken from the stored sample, so an asymmetric distribution gets
    an asymmetric window -- which is the whole point.
    """
    tail = (1.0 - coverage) / 2.0
    times = np.asarray(edge['times'], dtype=float)
    lo = float(np.percentile(times, 100 * tail))
    hi = float(np.percentile(times, 100 * (1 - tail)))
    return lo, hi


def predict(topo, cam, k=3, coverage=0.95, min_n=3, include_thin=True,
            direction='forward'):
    """Rank the cameras connected to `cam`, in either time direction.

    direction='forward'   where does a person LEAVING cam go next?
                          routes are those with src_cam == cam.
    direction='backward'  where did a person ARRIVING at cam come from?
                          routes are those with dst_cam == cam.

    Backward is the same topology read the other way. A route's travel-time
    distribution is unchanged; only the sign of the offset flips, and the
    confidence is renormalised over the routes arriving at this camera rather than
    those leaving it -- a camera can be a popular destination while being an
    unpopular origin, so the two are genuinely different numbers.

    Each result carries:
        window_s   the travel time itself, always positive (for display)
        offset_s   signed offset from the anchor frame, so every caller can use the
                   same rule: search [frame + offset_lo*FPS, frame + offset_hi*FPS]

    min_n        routes with fewer observed trips than this count as thin.
    include_thin keep thin routes anyway, flagged, rather than staying silent. A
                 low-confidence answer beats no answer for a tracking tool.
    """
    if direction not in ('forward', 'backward'):
        raise ValueError(f'direction must be forward or backward, got {direction!r}')
    anchor = 'src_cam' if direction == 'forward' else 'dst_cam'
    other = 'dst_cam' if direction == 'forward' else 'src_cam'

    matching = [e for e in topo.values() if int(e[anchor]) == int(cam)]
    # Renormalise over the routes in THIS direction. For 'forward' this reproduces
    # the stored 'prob' field exactly; for 'backward' it is a different split.
    total_n = sum(e['n'] for e in matching) or 1

    out = []
    for edge in matching:
        if edge['n'] < min_n and not include_thin:
            continue
        lo, hi = window_for(edge, coverage)
        offset = (lo, hi) if direction == 'forward' else (-hi, -lo)
        out.append({
            'camera': int(edge[other]),
            'confidence': edge['n'] / total_n,
            'expected_s': float(edge['median']),
            'window_s': (lo, hi),
            'offset_s': offset,
            'n_observed': int(edge['n']),
            'thin': edge['n'] < min_n,
            'direction': direction,
        })
    out.sort(key=lambda d: -d['confidence'])
    return out[:k]


def predict_frames(topo, cam, frame, **kw):
    """Same as predict(), with each window converted to absolute frame numbers.

    Uses the signed offset, so this is correct in both directions.
    """
    preds = predict(topo, cam, **kw)
    for p in preds:
        lo, hi = p['offset_s']
        p['frame_window'] = (frame + lo * FPS, frame + hi * FPS)
    return preds


def format_predictions(preds, cam, direction='forward'):
    if not preds:
        return f'camera {cam}: no known routes -- no prediction'
    lines = [f'Person last seen on camera {cam}. Next, most likely:'
             if direction == 'forward' else
             f'Person seen on camera {cam}. They most likely came from:']
    for i, p in enumerate(preds, 1):
        bar = '#' * int(round(p['confidence'] * 20))
        thin = '   (thin: only %d observed trips)' % p['n_observed'] if p['thin'] else ''
        lines.append(
            f"  {i}. camera {p['camera']}  {bar:<20} {p['confidence']*100:5.1f}%   "
            f"in {p['window_s'][0]:.0f}-{p['window_s'][1]:.0f}s "
            f"(typically {p['expected_s']:.0f}s){thin}")
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--topo', default='topology_motion/topology_empirical.json')
    ap.add_argument('--camera', type=int, required=True, help='camera last seen on')
    ap.add_argument('--frame', type=int, default=None, help='frame last seen at')
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--coverage', type=float, default=0.95)
    ap.add_argument('--direction', choices=['forward', 'backward'], default='forward')
    args = ap.parse_args()

    topo, meta = load_topology(args.topo)
    kw = dict(k=args.k, coverage=args.coverage, direction=args.direction)
    if args.frame is None:
        preds = predict(topo, args.camera, **kw)
    else:
        preds = predict_frames(topo, args.camera, args.frame, **kw)
    print(format_predictions(preds, args.camera, args.direction))
    if args.frame is not None:
        print(f'\nSearch these frame ranges (camera {args.camera} @ frame {args.frame}):')
        for p in preds:
            a, b = p['frame_window']
            print(f"  camera {p['camera']}: frames {a:.0f} - {b:.0f}")
