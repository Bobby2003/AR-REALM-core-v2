"""Static server for Relight/ + POST /locate (live camera relocalisation).

    cd Relight && python serve.py      # http://127.0.0.1:8791/

POST /locate  (body = JPEG/PNG bytes, optional ?hfov=degrees)
    -> JSON {ok, kf, inliers, matches, pose (4x4 c2w), ...}
The pose is in the same world frame as out/views_global.json (OpenCV camera axes, +Y down).
"""
from __future__ import annotations
import json
import threading
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
_LOC = None
_LOCK = threading.Lock()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(HERE), **kw)

    def log_message(self, *a):
        pass

    def do_POST(self):
        path = urlparse(self.path)
        if path.path != '/locate':
            self.send_response(404); self.end_headers(); return
        try:
            n = int(self.headers.get('Content-Length', '0') or 0)
            body = self.rfile.read(n) if n else b''
            img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError('bad image')
            qs = parse_qs(path.query)
            hfov = float(qs.get('hfov', ['90'])[0])
            global _LOC
            with _LOCK:
                if _LOC is None:
                    import locate
                    _LOC = locate.Locator()
                out = _LOC.locate(img, hfov_deg=hfov)
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as e:            # noqa: BLE001
            data = json.dumps(dict(ok=False, why=str(e))).encode()
            self.send_response(500)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)


if __name__ == '__main__':
    print('Relight server on http://127.0.0.1:8791/  (POST /locate for camera tracking)')
    ThreadingHTTPServer(('127.0.0.1', 8791), Handler).serve_forever()
