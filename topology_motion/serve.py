"""Local web interface for tagging a person and reconstructing their trajectory.

Runs on the Python standard library only -- no Flask, no npm, no CDN. Frames are
read from PRW/frames and downscaled on the way out so the six-camera grid stays
responsive over localhost.

    python3 topology_motion/serve.py
    then open http://127.0.0.1:8000

Endpoints
    GET  /                                the interface
    GET  /api/init                        segments, cameras, available frames
    GET  /api/frame?name=c2s2_028662      a downscaled JPEG
    GET  /api/detections?seg=&frame=      annotated boxes for every camera near a time
    GET  /api/trajectory?seg=&cam=&frame=&pid=    backward + forward trail
"""
import io
import os
import re
import sys
import json
import traceback
import argparse
import collections
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import scipy.io as sio
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_next_camera import load_topology
from locate_person import Locator, l2n
from follow_person import Follower

FPS = 25.0
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAME_DIR = os.path.join(ROOT, 'PRW', 'frames')
ANN_DIR = os.path.join(ROOT, 'PRW', 'annotations')
HERE = os.path.dirname(os.path.abspath(__file__))
FRAME_RE = re.compile(r'^c(\d+)s(\d+)_(\d+)$')


class State:
    """Everything loaded once at start-up and shared across requests."""

    def __init__(self, args):
        topo, _ = load_topology(os.path.join(ROOT, args.topo))
        models = json.load(open(os.path.join(ROOT, args.models)))
        graw = np.load(os.path.join(ROOT, args.features_dir, 'gallery.npz'),
                       allow_pickle=True)
        self.g = {k: graw[k] for k in graw.files}
        self.g['feats'] = l2n(self.g['feats'].astype(np.float32))

        self.locator = Locator(topo, models, self.g, args.coverage, args.k,
                               args.stay_weight)
        self.follower = Follower(self.locator, args.max_hops, 'pooled',
                                 args.min_probability)

        # Which frame files exist, per (segment, camera).
        self.frames = collections.defaultdict(list)
        for fn in os.listdir(FRAME_DIR):
            if not fn.endswith('.jpg'):
                continue
            m = FRAME_RE.match(fn[:-4])
            if m:
                cam, seg, num = int(m.group(1)), int(m.group(2)), int(m.group(3))
                self.frames[(seg, cam)].append(num)
        for v in self.frames.values():
            v.sort()

        # (pid, cam, seg, frame) -> gallery row, so a click on a box resolves to
        # the appearance features without re-running the network.
        self.row_of = {}
        for i in range(len(self.g['pids'])):
            key = (int(self.g['pids'][i]), int(self.g['cams'][i]),
                   int(self.g['segs'][i]), int(self.g['frames'][i]))
            self.row_of.setdefault(key, i)

        # A person is only taggable if they exist in the gallery, because that is
        # the universe the ReID search runs over. PRW/frames also contains training
        # frames with annotated people who have no gallery entry -- showing those as
        # clickable would offer the user something that cannot work.
        self.taggable = collections.defaultdict(set)
        for (pid, cam, sg, fr) in self.row_of:
            self.taggable[sg].add(fr)
        self.taggable = {k: sorted(v) for k, v in self.taggable.items()}

        self.segments = sorted({s for s, _ in self.frames})
        self.cams_in = {s: sorted(c for sg, c in self.frames if sg == s)
                        for s in self.segments}
        self.img_cache = collections.OrderedDict()
        self.ann_cache = {}
        self.size_cache = {}
        self.width = args.width

    def frame_span(self, seg):
        allf = [f for (s, _), v in self.frames.items() if s == seg for f in v]
        return (min(allf), max(allf)) if allf else (0, 0)

    def nearest(self, seg, cam, frame):
        """Latest available frame at or before `frame`; else the earliest after."""
        v = self.frames.get((seg, cam))
        if not v:
            return None
        j = np.searchsorted(v, frame, side='right') - 1
        if j >= 0:
            return v[j]
        return v[0]

    def jpeg(self, name):
        if name in self.img_cache:
            self.img_cache.move_to_end(name)
            return self.img_cache[name]
        path = os.path.join(FRAME_DIR, name + '.jpg')
        if not os.path.exists(path):
            return None
        im = Image.open(path).convert('RGB')
        if self.width and im.width > self.width:
            im = im.resize((self.width, round(im.height * self.width / im.width)),
                           Image.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, 'JPEG', quality=80)
        data = buf.getvalue()
        self.img_cache[name] = data
        while len(self.img_cache) > 240:
            self.img_cache.popitem(last=False)
        return data

    def frame_size(self, seg, cam):
        """Native resolution of this camera. NOT uniform across PRW: camera 6 is
        720x576 while the rest are 1920x1080, so box coordinates must be scaled
        per camera rather than by one global constant."""
        key = (seg, cam)
        if key in self.size_cache:
            return self.size_cache[key]
        v = self.frames.get(key)
        size = (1920, 1080)
        if v:
            path = os.path.join(FRAME_DIR, f'c{cam}s{seg}_{v[0]:06d}.jpg')
            if os.path.exists(path):
                with Image.open(path) as im:
                    size = im.size
        self.size_cache[key] = size
        return size

    def boxes(self, name):
        """Annotated boxes for one frame: [id, x, y, w, h] in original pixels."""
        if name in self.ann_cache:
            return self.ann_cache[name]
        path = os.path.join(ANN_DIR, name + '.jpg.mat')
        out = []
        if os.path.exists(path):
            m = sio.loadmat(path)
            for key in ('box_new', 'anno_file', 'anno_previous'):
                if key in m:
                    d = m[key]
                    d = d.reshape(1, -1) if d.ndim == 1 else d
                    for r in d:
                        if len(r) >= 5 and int(r[0]) != -2:
                            out.append({'pid': int(r[0]), 'x': float(r[1]),
                                        'y': float(r[2]), 'w': float(r[3]),
                                        'h': float(r[4])})
                    break
        self.ann_cache[name] = out
        return out


class Handler(BaseHTTPRequestHandler):
    state: State = None

    def log_message(self, *a):
        pass                                    # keep the console quiet

    def _send(self, code, body, ctype, cache=False):
        # A browser that navigated away mid-request leaves a closed socket. That is
        # normal, not a fault, so it must not drown out real errors in the log.
        try:
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            if cache:
                self.send_header('Cache-Control', 'max-age=3600')
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj):
        self._send(200, json.dumps(obj).encode(), 'application/json')

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        s = self.state
        try:
            if u.path in ('/', '/index.html'):
                with open(os.path.join(HERE, 'app.html'), 'rb') as f:
                    return self._send(200, f.read(), 'text/html; charset=utf-8')

            if u.path == '/api/init':
                return self._json({
                    'segments': [
                        {'segment': sg, 'cameras': s.cams_in[sg],
                         'span': s.frame_span(sg),
                         'frames': {str(c): s.frames[(sg, c)] for c in s.cams_in[sg]},
                         'taggable_frames': s.taggable.get(sg, []),
                         'n_taggable': len(s.taggable.get(sg, []))}
                        for sg in s.segments],
                    'fps': FPS})

            if u.path == '/api/frame':
                data = s.jpeg(q.get('name', ''))
                if data is None:
                    return self._send(404, b'no such frame', 'text/plain')
                return self._send(200, data, 'image/jpeg', cache=True)

            if u.path == '/api/detections':
                seg, frame = int(q['seg']), int(q['frame'])
                out = []
                for cam in s.cams_in[seg]:
                    w, h = s.frame_size(seg, cam)
                    near = s.nearest(seg, cam, frame)
                    if near is None:
                        out.append({'camera': cam, 'frame': None, 'boxes': [],
                                    'stale_s': None, 'name': None,
                                    'width': w, 'height': h})
                        continue
                    name = f'c{cam}s{seg}_{near:06d}'
                    boxes = []
                    for b in s.boxes(name):
                        b = dict(b)
                        b['taggable'] = (b['pid'], cam, seg, near) in s.row_of
                        boxes.append(b)
                    out.append({'camera': cam, 'frame': near, 'name': name,
                                'boxes': boxes, 'width': w, 'height': h,
                                'n_taggable': sum(b['taggable'] for b in boxes),
                                'stale_s': (frame - near) / FPS})
                return self._json({'cameras': out})

            if u.path == '/api/trajectory':
                seg, cam = int(q['seg']), int(q['cam'])
                frame, pid = int(q['frame']), int(q['pid'])
                row = s.row_of.get((pid, cam, seg, frame))
                if row is None:
                    return self._json({'error': 'no features for that detection'})
                feat = s.g['feats'][row]
                back, back_stop = s.follower.follow(feat, cam, seg, frame,
                                                    true_pid=pid,
                                                    direction='backward')
                fwd, fwd_stop = s.follower.follow(feat, cam, seg, frame,
                                                  true_pid=pid, direction='forward')
                loc = s.locator.locate(feat, cam, seg, frame, exclude_pid=pid,
                                       direction='forward')

                def clean(trail):
                    out = []
                    for h in trail:
                        out.append({
                            'camera': h['to_cam'], 'frame': h['to_frame'],
                            'elapsed_s': h['elapsed_s'],
                            'probability': h['probability'],
                            'p_not_found': h['p_not_found'],
                            'topology_prior': h['topology_prior'],
                            'similarity': h['similarity'],
                            'evidence_lr': h['evidence_lr'],
                            'crops_searched': h['crops_searched'],
                            'window_s': list(h['window_s']),
                            'pid': h['pid'], 'correct': h['correct'],
                            'name': f"c{h['to_cam']}s{seg}_{h['to_frame']:06d}",
                        })
                    return out

                return self._json({
                    'tagged': {'camera': cam, 'segment': seg, 'frame': frame,
                               'pid': pid,
                               'name': f'c{cam}s{seg}_{frame:06d}'},
                    'backward': clean(back), 'backward_stop': back_stop,
                    'forward': clean(fwd), 'forward_stop': fwd_stop,
                    'hypotheses': [
                        {'camera': h['camera'], 'probability': h['probability'],
                         'topology_only': h['topology_only'],
                         'similarity': h['similarity'],
                         'window_s': list(h['window_s']),
                         'n_candidates': h['n_candidates']}
                        for h in loc['hypotheses']],
                    'p_not_found': loc['p_not_found'],
                    'crops_searched': loc['crops_searched'],
                    'gallery_size': loc['gallery_size'],
                })

            return self._send(404, b'not found', 'text/plain')
        except Exception as exc:                # surface errors in the UI AND the log
            print(f'\n--- error handling {self.path} ---', file=sys.stderr)
            traceback.print_exc()
            return self._send(500, json.dumps({'error': f'{type(exc).__name__}: {exc}'})
                              .encode(), 'application/json')


def main(args):
    Handler.state = State(args)
    st = Handler.state
    print(f'Loaded {len(st.g["pids"])} gallery crops, '
          f'{sum(len(v) for v in st.frames.values())} frames, '
          f'segments {st.segments}')
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'\n  Open  http://{args.host}:{args.port}\n  Ctrl-C to stop\n')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('stopped')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--topo', default='topology_motion/topology_empirical.json')
    ap.add_argument('--models', default='topology_motion/evidence_models.json')
    ap.add_argument('--features_dir', default='features')
    ap.add_argument('--coverage', type=float, default=0.95)
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--stay_weight', type=float, default=0.75)
    ap.add_argument('--min_probability', type=float, default=0.7)
    ap.add_argument('--max_hops', type=int, default=10)
    ap.add_argument('--width', type=int, default=640,
                    help='downscale frames to this width before sending')
    main(ap.parse_args())
