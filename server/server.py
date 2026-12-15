"""PC-side analysis server for the swing web app ("hybrid mode").

The phone page uploads a video, this PC runs the pose tracking and sends the joints back.
The page then measures and draws exactly as it does for phone-side analysis.

  python server.py            (needs: pip install mediapipe==0.10.21 opencv-python)

Listens on 127.0.0.1 only. To reach it from a phone on another network, put an HTTPS
tunnel in front of it (Cloudflare Tunnel, Tailscale Funnel ...).
Every request must carry the access key (header X-Key). The key is created on first run
and stored in key.txt next to this file - keep it private.
"""
import json
import os
import secrets
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import mediapipe as mp

HOST, PORT = "127.0.0.1", int(os.environ.get("SWING_PORT", 8787))
MAX_BYTES = 300 * 1024 * 1024
MAX_SAMPLES = 600
ALLOWED_ORIGINS = ("https://allentsai573.github.io", "http://localhost:8765", "http://127.0.0.1:8765")
HERE = os.path.dirname(os.path.abspath(__file__))
KEY_FILE = os.path.join(HERE, "key.txt")
UPLOADS = os.path.join(HERE, "uploads")
I = {"nose": 0, "ls": 11, "rs": 12, "le": 13, "re": 14, "lw": 15, "rw": 16,
     "lh": 23, "rh": 24, "lk": 25, "rk": 26, "la": 27, "ra": 28}


def load_key():
    if os.environ.get("SWING_KEY"):                      # for local testing
        return os.environ["SWING_KEY"]
    if not os.path.exists(KEY_FILE):
        with open(KEY_FILE, "w") as f:
            f.write(secrets.token_urlsafe(18))
    return open(KEY_FILE).read().strip()


KEY = load_key()


def analyze(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    every = max(1, -(-total // MAX_SAMPLES))            # keep at most MAX_SAMPLES frames
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1)
    samples, i, W, H = [], 0, 0, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        H, W = fr.shape[:2]
        if i % every == 0:
            r = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            if r.pose_landmarks and r.pose_world_landmarks:
                lm, wl = r.pose_landmarks.landmark, r.pose_world_landmarks.landmark
                samples.append({
                    "t": round(i / fps, 4),
                    "p": {k: [round(lm[j].x * W, 1), round(lm[j].y * H, 1)] for k, j in I.items()},
                    "w": {k: {"x": round(wl[j].x, 4), "y": round(wl[j].y, 4), "z": round(wl[j].z, 4)} for k, j in I.items()},
                })
        i += 1
    cap.release()
    pose.close()
    return {"samples": samples, "W": W, "H": H, "dur": i / fps, "step": every / fps, "fps": fps, "frames": i}


class Handler(BaseHTTPRequestHandler):
    server_version = "SwingServer/1"

    def cors(self):
        origin = self.headers.get("Origin", "")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Key")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Max-Age", "600")

    def reply(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authed(self):
        return secrets.compare_digest(self.headers.get("X-Key", ""), KEY)

    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.end_headers()

    def do_GET(self):
        if self.path.split("?")[0] != "/health":
            return self.reply(404, {"error": "not found"})
        if not self.authed():
            return self.reply(401, {"error": "bad key"})
        self.reply(200, {"ok": True, "version": 1})

    def do_POST(self):
        if self.path.split("?")[0] != "/analyze":
            return self.reply(404, {"error": "not found"})
        if not self.authed():
            return self.reply(401, {"error": "bad key"})
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= MAX_BYTES:
            return self.reply(413, {"error": "video too large or empty"})
        os.makedirs(UPLOADS, exist_ok=True)
        fd, path = tempfile.mkstemp(suffix=".mp4", dir=UPLOADS)
        try:
            with os.fdopen(fd, "wb") as f:
                left = size
                while left:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
            t0 = time.time()
            out = analyze(path)
            out["seconds"] = round(time.time() - t0, 2)
            print(f"analyzed {size / 1e6:.1f} MB, {out['frames']} frames, {len(out['samples'])} poses, {out['seconds']} s")
            self.reply(200, out)
        except Exception as e:                           # report, keep serving
            self.reply(500, {"error": str(e)})
        finally:
            try:
                os.remove(path)                          # the video is not kept
            except OSError:
                pass

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    print(f"Swing analysis server on http://{HOST}:{PORT}")
    print(f"Access key is stored in: {KEY_FILE}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
