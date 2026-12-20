"""Tiny HTTP render service for the TUM fr1_room 3D-Gaussian-Splatting reconstruction.

    python splat_server.py [--port 8792] [--model temp/tum/splat/model.pt]

GET /health                          -> {"ok":true,"gaussians":N,...}
GET /render?pose=<16 floats c2w>&fmt=png|jpg&bg=0.5&w=640&h=480
      pose = row-major 4x4 camera-to-world (OpenCV axes: x right, y down, z fwd), same convention as the dataset poses.
      returns the 3DGS novel-view render (RGB image) for that camera pose.
CORS: Access-Control-Allow-Origin: *  (the live viewer on :8791 fetches from here)
"""
import os, sys, json, time, argparse, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
SPLAT_DIR = os.path.join(ROOT, 'temp', 'tum', 'splat')
sys.path.insert(0, SPLAT_DIR)
_lock = threading.Lock()
_state = dict(renderer=None, t_load=None, n=0, detail=None, path=None)


def _get(args):
    if _state['renderer'] is None:
        from render_views import GSRenderer
        mp = args.model
        t0 = time.perf_counter()
        R = GSRenderer(model_path=mp, device='cuda')
        import copy as _copy
        s = float(getattr(args, 'scale', 1.0))
        if s != 1.0:
            R2 = _copy.copy(R); R2.W = int(round(R.W * s)); R2.H = int(round(R.H * s))
            K = R.K.clone(); K[0, 0] *= s; K[1, 1] *= s; K[0, 2] = (R.K[0, 2] + 0.5) * s - 0.5; K[1, 2] = (R.K[1, 2] + 0.5) * s - 0.5
            R2.K = K
            R = R2
        if not args.no_detail and os.path.abspath(mp) == os.path.join(SPLAT_DIR, 'model.pt'):
            try:
                from detail_renderer import DetailRenderer
                detail = DetailRenderer(R, SPLAT_DIR)
                _state['path'] = detail.path_json()
                _state['detail'] = detail
            except (OSError, ImportError, ValueError, RuntimeError, KeyError) as exc:
                print('Training views unavailable, using native 3DGS:', exc, flush=True)
        _state.update(renderer=R, scale=s, t_load=time.perf_counter() - t0)
    return _state['renderer']


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, *a):
        pass
    def _hdr(self, code, ctype, n):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(n))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', '*')
        self.send_header('Content-Length', '0')
        self.end_headers()
    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == '/path' and _state['path']:
            data = _state['path']
            self._hdr(200, 'application/json', len(data))
            self.wfile.write(data)
            return
        if u.path == '/health':
            try:
                with _lock:
                    r = _get(self.server.args)
                b = json.dumps(dict(ok=True, gaussians=r.num_gaussians, detail=_state['detail'] is not None,
                                    load_s=round(_state['t_load'], 2), renders=_state['n'],
                                    width=r.W, height=r.H, scale=_state['scale'], model=self.server.args.model)).encode()
            except Exception as e:
                b = json.dumps(dict(ok=False, error=repr(e))).encode()
            self._hdr(200, 'application/json', len(b)); self.wfile.write(b); return
        if u.path != '/render':
            self._hdr(404, 'text/plain', 9); self.wfile.write(b'not found'); return
        try:
            pose = np.array([float(x) for x in q.get('pose', [''])[0].split(',')], np.float64).reshape(4, 4)
            bgv = float(q.get('bg', ['0.5'])[0]); fmt = (q.get('fmt', ['jpg'])[0]).lower()
            with _lock:
                R = _get(self.server.args)
                detail = _state['detail'] if q.get('detail') == ['1'] else None
                preview = q.get('preview') == ['1']
                if detail is not None:
                    lighting = q.get('lighting', [''])[0]
                    power = np.clip(float(q.get('power', ['1'])[0]), 0, 4).item()
                    rgb = detail.render(pose, bgv, preview, lighting, power)
                else:
                    rgb = R.render_pose(pose, bg=(bgv, bgv, bgv))
            rgb = np.asarray(rgb)
            if rgb.ndim == 4: rgb = rgb[0]
            _state['n'] += 1
            bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
            if fmt == 'png':
                ok, buf = cv2.imencode('.png', bgr); ct = 'image/png'
            else:
                quality = 92 if preview else 97
                ok, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, quality]); ct = 'image/jpeg'
            data = buf.tobytes()
            self._hdr(200, ct, len(data))
            self.wfile.write(data)
            return
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            return
        except Exception as e:
            import traceback; traceback.print_exc()
            b = ('render error: ' + repr(e)).encode()
            self._hdr(500, 'text/plain', len(b)); self.wfile.write(b); return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8792)
    ap.add_argument('--no-detail', action='store_true', help='skip training-view cache')
    ap.add_argument('--model', default=os.environ.get('SPLAT_MODEL', os.path.join(SPLAT_DIR, 'model.pt')))
    ap.add_argument('--scale', type=float, default=float(os.environ.get('SPLAT_SCALE', '2.0')), help='render resolution scale (2 -> 1280x960 from the 640x480-trained model)')
    a = ap.parse_args()
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), H)
    srv.args = a
    print('splat_server on http://127.0.0.1:%d  model=%s' % (a.port, a.model), flush=True)
    try:
        _get(a); print('renderer loaded in %.1f s' % _state['t_load'], flush=True)
    except Exception as e:
        print('WARN preload failed:', repr(e), flush=True)
    srv.serve_forever()

if __name__ == '__main__':
    main()
