"""
Improved correspondence builder for topology inference.

Fixes compared with the earlier version:
1) uses mutual-best matching across camera pairs
2) uses a minimum margin over the 2nd-best candidate to reject ambiguous matches
3) rejects implausible negative / excessively large time deltas for directed topology
4) reports diagnostics including true-match precision (for PRW analysis only)

Usage:
    python build_correspondences_gaussian_fixed.py
    python build_correspondences_gaussian_fixed.py --features_dir features --theta_sim 0.72
"""

import os
import json
import argparse
from collections import defaultdict

import numpy as np

FPS = 25.0


def l2_normalize(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norm


def load_features(features_dir):
    q = np.load(os.path.join(features_dir, 'query.npz'), allow_pickle=True)
    g = np.load(os.path.join(features_dir, 'gallery.npz'), allow_pickle=True)

    q_data = {
        'feats': l2_normalize(q['feats'].astype(np.float32)),
        'pids': q['pids'].astype(np.int32),
        'cams': q['cams'].astype(np.int32),
        'segs': q['segs'].astype(np.int32),
        'frames': q['frames'].astype(np.int32),
        'paths': q['paths'] if 'paths' in q else None,
    }
    g_data = {
        'feats': l2_normalize(g['feats'].astype(np.float32)),
        'pids': g['pids'].astype(np.int32),
        'cams': g['cams'].astype(np.int32),
        'segs': g['segs'].astype(np.int32),
        'frames': g['frames'].astype(np.int32),
        'paths': g['paths'] if 'paths' in g else None,
    }
    return q_data, g_data


def best_and_second_best(scores):
    if len(scores) == 0:
        return -1, -np.inf, -np.inf
    if len(scores) == 1:
        return 0, float(scores[0]), -np.inf
    order = np.argpartition(scores, -2)[-2:]
    vals = scores[order]
    local = np.argsort(vals)[::-1]
    best_local = int(order[local[0]])
    best_score = float(vals[local[0]])
    second_score = float(vals[local[1]])
    return best_local, best_score, second_score


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)

    print('Loading features ...')
    q, g = load_features(args.features_dir)
    q_feats, g_feats = q['feats'], g['feats']
    q_cams, g_cams = q['cams'], g['cams']
    q_frames, g_frames = q['frames'], g['frames']
    q_pids, g_pids = q['pids'], g['pids']

    print(f"  Query   : {len(q_feats):,} images")
    print(f"  Gallery : {len(g_feats):,} images")

    q_cam_to_idx = {int(cam): np.where(q_cams == cam)[0] for cam in np.unique(q_cams)}
    g_cam_to_idx = {int(cam): np.where(g_cams == cam)[0] for cam in np.unique(g_cams)}

    max_delta_frames = int(round(args.max_delta_s * FPS))
    min_delta_frames = int(round(args.min_delta_s * FPS))

    correspondences = []
    pair_counts = defaultdict(int)
    pair_true = defaultdict(int)

    print('\nBuilding correspondences (mutual-best + margin + temporal sanity) ...')

    for q_idx in range(len(q_feats)):
        q_cam = int(q_cams[q_idx])
        q_frame = int(q_frames[q_idx])
        q_pid = int(q_pids[q_idx])
        q_feat = q_feats[q_idx]

        for g_cam, g_idx_pool in g_cam_to_idx.items():
            if g_cam == q_cam:
                continue

            sims = q_feat @ g_feats[g_idx_pool].T
            best_local, best_sim, second_sim = best_and_second_best(sims)
            if best_local < 0 or best_sim < args.theta_sim:
                continue

            margin = best_sim - second_sim if np.isfinite(second_sim) else best_sim
            if margin < args.min_margin:
                continue

            g_idx = int(g_idx_pool[best_local])
            g_feat = g_feats[g_idx]

            # Mutual-best: the chosen gallery sample must also prefer this query
            # among queries from the source camera.
            reverse_q_pool = q_cam_to_idx[q_cam]
            reverse_scores = g_feat @ q_feats[reverse_q_pool].T
            reverse_best_local = int(np.argmax(reverse_scores))
            reverse_best_q_idx = int(reverse_q_pool[reverse_best_local])
            if reverse_best_q_idx != q_idx:
                continue

            delta_frames = int(g_frames[g_idx]) - q_frame
            if delta_frames < min_delta_frames or delta_frames > max_delta_frames:
                continue

            delta_t = delta_frames / FPS
            is_true = int(g_pids[g_idx]) == q_pid

            record = {
                'q_idx': q_idx,
                'q_pid': q_pid,
                'q_cam': q_cam,
                'q_seg': int(q['segs'][q_idx]),
                'q_frame': q_frame,
                'g_idx': g_idx,
                'g_pid': int(g_pids[g_idx]),
                'g_cam': int(g_cams[g_idx]),
                'g_seg': int(g['segs'][g_idx]),
                'g_frame': int(g_frames[g_idx]),
                'similarity': round(float(best_sim), 6),
                'second_similarity': round(float(second_sim), 6) if np.isfinite(second_sim) else None,
                'margin': round(float(margin), 6),
                'delta_frames': delta_frames,
                'delta_t': round(float(delta_t), 4),
                'mutual_best': True,
                'is_true_match': bool(is_true),
            }
            correspondences.append(record)
            pair_counts[(q_cam, int(g_cams[g_idx]))] += 1
            pair_true[(q_cam, int(g_cams[g_idx]))] += int(is_true)

    print(f"  Reliable correspondences found: {len(correspondences):,}")

    print('\nCorrespondence summary per camera pair:')
    print(f"  {'Pair':<14} {'Count':>8} {'Precision*':>12} {'Avg Δt(s)':>12}")
    pair_deltas = defaultdict(list)
    for c in correspondences:
        pair_deltas[(c['q_cam'], c['g_cam'])].append(c['delta_t'])

    for pair in sorted(pair_counts.keys()):
        n = pair_counts[pair]
        avg_dt = float(np.mean(pair_deltas[pair])) if n else 0.0
        prec = pair_true[pair] / max(n, 1)
        print(f"  CAM{pair[0]}→CAM{pair[1]} {n:>10} {prec:>11.3f} {avg_dt:>12.2f}")

    if correspondences:
        overall_precision = np.mean([c['is_true_match'] for c in correspondences])
        print(f"\n  Overall precision* : {overall_precision:.3f}")
        print("  * uses PRW labels only for diagnostics, not for filtering")

    out_path = os.path.join(args.out_dir, 'correspondences_fixed.json')
    with open(out_path, 'w') as f:
        json.dump(correspondences, f)

    print(f"\n✓ Saved correspondences → {out_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build cleaner cross-camera correspondences for Gaussian topology')
    parser.add_argument('--features_dir', default='features')
    parser.add_argument('--out_dir', default='topology')
    parser.add_argument('--theta_sim', type=float, default=0.72,
                        help='minimum cosine similarity for a correspondence')
    parser.add_argument('--min_margin', type=float, default=0.03,
                        help='minimum gap between best and 2nd-best match in the target camera')
    parser.add_argument('--min_delta_s', type=float, default=0.0,
                        help='minimum allowed transition time in seconds')
    parser.add_argument('--max_delta_s', type=float, default=180.0,
                        help='maximum allowed transition time in seconds')
    args = parser.parse_args()
    main(args)
