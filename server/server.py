"""PC-side analysis server for the swing web app ("hybrid mode").

The phone page uploads a video, this PC runs the pose tracking and sends the joints back.
Every analysed swing is kept in  library/<id>/  (upright video + joints + notes) so the
phone can list old swings, replay them and re-analyse them without uploading again.
<id> is the fingerprint (SHA-256) of the uploaded file, so the same video is never stored twice.

  python server.py            (needs: pip install mediapipe==0.10.21 opencv-python, and ffmpeg)

Listens on 127.0.0.1 only; put an HTTPS tunnel (Tailscale serve, Cloudflare Tunnel) in front.
Every request must carry the access key (header X-Key), stored in key.txt next to this file.
"""
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import mediapipe as mp
import numpy as np

HOST, PORT = "127.0.0.1", int(os.environ.get("SWING_PORT", 8787))
MAX_BYTES = 300 * 1024 * 1024
MAX_SAMPLES = 600
ALLOWED_ORIGINS = ("https://allentsai573.github.io", "http://localhost:8765", "http://127.0.0.1:8765")
HERE = os.path.dirname(os.path.abspath(__file__))
KEY_FILE = os.path.join(HERE, "key.txt")
UPLOADS = os.path.join(HERE, "uploads")
LIBRARY = os.environ.get("SWING_LIBRARY") or os.path.join(HERE, "library")
ID_RE = re.compile(r"^[0-9a-f]{16}$")
I = {"nose": 0, "ls": 11, "rs": 12, "le": 13, "re": 14, "lw": 15, "rw": 16,
     "lh": 23, "rh": 24, "lk": 25, "rk": 26, "la": 27, "ra": 28}
FFMPEG = shutil.which("ffmpeg") or (r"C:\ffmpeg\bin\ffmpeg.exe" if os.path.exists(r"C:\ffmpeg\bin\ffmpeg.exe") else None)
ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def load_key():
    if os.environ.get("SWING_KEY"):                      # for local testing
        return os.environ["SWING_KEY"]
    if not os.path.exists(KEY_FILE):
        with open(KEY_FILE, "w") as f:
            f.write(secrets.token_urlsafe(18))
    return open(KEY_FILE).read().strip()


KEY = load_key()


# ------------------------------------------------------------------ video -> joints
def normalize(src, dst):
    """Phone videos are stored sideways with a 'rotate me' flag, and are often HEVC/HDR.
    Re-encode with ffmpeg so the pixels are upright, exactly as the phone shows them."""
    if not FFMPEG:
        return False
    r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", src, "-an", "-vf", "scale=-2:'min(1280,ih)'",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                        "-vsync", "passthrough", "-movflags", "+faststart", dst], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(dst):
        print("ffmpeg failed:", r.stderr[-300:])
        return False
    return True


def track(path, manual_rotate=False):
    cap = cv2.VideoCapture(path)
    rot = None
    if manual_rotate:                                    # no ffmpeg: turn the frames ourselves
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        rot = ROTATE.get(int(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    every = max(1, -(-total // MAX_SAMPLES))            # keep at most MAX_SAMPLES frames
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1)
    samples, i, W, H = [], 0, 0, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)            # real timestamp (slow-mo clips are not evenly spaced)
        if rot is not None:
            fr = cv2.rotate(fr, rot)
        H, W = fr.shape[:2]
        if i % every == 0:
            r = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            if r.pose_landmarks and r.pose_world_landmarks:
                lm, wl = r.pose_landmarks.landmark, r.pose_world_landmarks.landmark
                samples.append({
                    "t": round(t_ms / 1000, 4) if (t_ms > 0 or i == 0) else round(i / fps, 4),
                    "p": {k: [round(lm[j].x * W, 1), round(lm[j].y * H, 1)] for k, j in I.items()},
                    "w": {k: {"x": round(wl[j].x, 4), "y": round(wl[j].y, 4), "z": round(wl[j].z, 4)} for k, j in I.items()},
                })
        i += 1
    cap.release()
    pose.close()
    return {"samples": samples, "W": W, "H": H, "dur": i / fps, "step": every / fps, "fps": fps, "frames": i}


# ------------------------------------------------------------------ ball
def _blobs(fr, amin, amax):
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] > 180) & (hsv[..., 1] < 75)).astype(np.uint8) * 255
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    out = [(float(cen[k][0]), float(cen[k][1]), int(st[k][2]), int(st[k][3]))
           for k in range(1, n) if amin <= st[k][4] <= amax]
    return out, m


def _body_mask(p, W, H):
    u = H / 1280
    m = np.zeros((H, W), np.uint8)
    pt = lambda k: (int(p[k][0]), int(p[k][1]))
    for a, b, t in [("ls", "lh", 90), ("rs", "rh", 90), ("ls", "rs", 90), ("lh", "rh", 90), ("lh", "lk", 70), ("rh", "rk", 70),
                    ("lk", "la", 60), ("rk", "ra", 60), ("ls", "le", 50), ("rs", "re", 50), ("le", "lw", 46), ("re", "rw", 46)]:
        cv2.line(m, pt(a), pt(b), 255, max(1, int(t * u)))
    cv2.circle(m, pt("nose"), int(75 * u), 255, -1)
    cv2.circle(m, ((pt("lw")[0] + pt("rw")[0]) // 2, (pt("lw")[1] + pt("rw")[1]) // 2), int(45 * u), 255, -1)
    return m


def track_ball(item_id, impact_t):
    """Find the ball that leaves the mat at impact and follow it in the air.
    Looks only at the frames from 0.5 s before to 0.8 s after impact."""
    d = item_dir(item_id)
    pose = read_json(os.path.join(d, "pose.json"))
    cap = cv2.VideoCapture(os.path.join(d, "video.mp4"))
    frames, times = [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > impact_t + 0.8:
            break
        if t >= impact_t - 0.5:
            frames.append(fr)
            times.append(t)
    cap.release()
    if len(frames) < 8:
        return {"found": False, "why": "no frames around impact"}
    H, W = frames[0].shape[:2]
    u = (H / 1280) ** 2
    S = pose["samples"]
    pose_at = lambda t: min(S, key=lambda s: abs(s["t"] - t))["p"]

    # 1. the ball on the mat: a round white blob that sits still, then vanishes at impact
    best = None
    p0 = pose_at(times[0])
    feet_y = min(p0["la"][1], p0["ra"][1])
    first, _ = _blobs(frames[0], 25 * u, 700 * u)
    for b in first:
        if b[1] < H * 0.45 or not 0.55 <= b[2] / b[3] <= 1.8:
            continue
        cur, last, miss = [b[0], b[1]], 0, 0
        for j in range(1, len(frames)):
            c = [x for x in _blobs(frames[j], 25 * u, 3000 * u)[0] if abs(x[0] - cur[0]) + abs(x[1] - cur[1]) < (7 + 3 * miss) * H / 1280]   # at rest: barely moves
            if c:
                c.sort(key=lambda x: abs(x[0] - cur[0]) + abs(x[1] - cur[1]))
                cur, last, miss = [c[0][0], c[0][1]], j, 0
            else:
                miss += 1
                if miss > 3:
                    break
        if last == len(frames) - 1:
            continue                                     # still there at the end: not the ball that was hit
        gap = abs(times[last] - impact_t)
        if gap >= 0.2 or abs(cur[0] - b[0]) + abs(cur[1] - b[1]) > 40 * H / 1280:
            continue                                     # wrong moment, or it drifted: not a ball at rest
        # range balls lying far out also blink off when the body or club passes in front of them:
        # the real one lies at the player's feet (not higher up the picture) and is round
        score = gap + 2.0 * max(0.0, feet_y - b[1]) / H + 0.05 * abs(np.log(b[2] / b[3]))
        if best is None or score < best[0]:
            best = (score, last, cur)
    if best is None:
        return {"found": False, "why": "no ball leaves the mat at impact"}
    _, last, ball = best

    # 2. in the air: a new bright blob that keeps moving away; try every start and keep the longest path
    def chain(start_blob, j0):
        # speeds are in pixels per second: phone video does not always have evenly spaced frames
        pts = [(times[j0], start_blob[0], start_blob[1])]
        prev, tp = np.array(start_blob[:2]), times[j0]
        vel = (prev - np.array(ball)) / max(times[j0] - times[last], 1e-3)
        miss = 0
        for j in range(j0 + 1, len(frames)):
            dt = times[j] - tp
            if dt <= 0:
                continue
            sp = np.linalg.norm(vel) * dt
            pred = prev + vel * dt * 0.85
            c = [x for x in cands[j] if max(2.0, 0.25 * sp) < np.hypot(x[0] - prev[0], x[1] - prev[1]) < max(30 * H / 1280, 1.5 * sp)
                 and np.hypot(x[0] - pred[0], x[1] - pred[1]) < max(25 * H / 1280, 0.6 * sp)]
            if not c:
                miss += 1
                if miss > 4:
                    break
                continue
            c.sort(key=lambda x: np.hypot(x[0] - pred[0], x[1] - pred[1]))
            new = np.array(c[0][:2])
            vel, prev, tp, miss = (new - prev) / dt, new, times[j], 0
            pts.append((times[j], float(new[0]), float(new[1])))
        return pts

    cands = {}
    for j in range(last + 1, len(frames)):
        blobs, _ = _blobs(frames[j], 5 * u, 700 * u)
        _, mprev = _blobs(frames[max(0, j - 3)], 5 * u, 700 * u)
        static = cv2.dilate(mprev, np.ones((13, 13), np.uint8))
        bm = _body_mask(pose_at(times[j]), W, H)
        cands[j] = [x for x in blobs if not static[int(x[1]), int(x[0])] and not bm[int(x[1]), int(x[0])]
                    and x[1] < ball[1] + 8 * H / 1280]
    flight = []
    for j0 in range(last + 1, min(last + 10, len(frames))):   # the first frames are often a faint streak over the ground
        for b in cands[j0]:
            if 12 * H / 1280 < np.hypot(b[0] - ball[0], b[1] - ball[1]) < 0.6 * H:
                pts = chain(b, j0)
                if len(pts) > len(flight):
                    flight = pts
    out = {"found": True, "ball": [round(ball[0], 1), round(ball[1], 1)], "lostT": round(times[last], 4),
           "W": W, "H": H, "flight": [{"t": round(t, 4), "x": round(x, 1), "y": round(y, 1)} for t, x, y in flight]}
    if len(flight) < 3:
        out["flight"] = []
        out["why"] = "ball not visible in the air"
    return out


# ------------------------------------------------------------------ club head
BUSY_MAX = float(os.environ.get("SWING_BUSY_MAX") or 0.07)
CLUB_DIFF = int(os.environ.get("SWING_CLUB_DIFF") or 12)   # how different from the empty scene a pixel must be


def _read_span(item_id, t0, t1):
    cap = cv2.VideoCapture(os.path.join(item_dir(item_id), "video.mp4"))
    frames, times = [], []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > t1:
            break
        if t >= t0:
            frames.append(fr)
            times.append(t)
    cap.release()
    return frames, times


def track_club(item_id, take_t, impact_t, k=1.0):
    """Club head from takeaway to just after impact. Needs a camera that stands still.
    The club is what moves but is not the body: subtract the median picture of the swing (the club is in a
    different place in every frame, so it drops out of the median), then from the hands look along every
    direction for the longest streak of changed pixels. That is the shaft; its far end is the head.
    Frames where the shaft cannot be seen (in front of the body, pointing at the camera at the top, motion
    blur) are filled in from the frames around them and marked c=0."""
    d = item_dir(item_id)
    cache = os.path.join(d, "club.json")
    key = [round(take_t, 2), round(impact_t, 2), k, CLUB_DIFF, BUSY_MAX, 9]
    old = read_json(cache)
    if old and old.get("key") == key:
        return old
    PS = read_json(os.path.join(d, "pose.json"))["samples"]
    pose_at = lambda t: min(PS, key=lambda s: abs(s["t"] - t))["p"]
    frames, times = _read_span(item_id, take_t - 0.25 * k, impact_t + 0.3 * k)
    n = len(frames)
    if n < 12:
        return {"found": False, "why": "too few frames"}
    if n > 150:                                           # long slow-motion clips: fewer frames is plenty
        step = int(np.ceil(n / 150))
        frames, times = frames[::step], times[::step]
        n = len(frames)
    H, W = frames[0].shape[:2]
    tarr = np.array(times)

    def moving(j):
        """What is moving in frame j: its difference from the median of the frames within about a third of a
        second either side. A swinging club is in a different place in each of those, so it drops out of the
        median and stands out; the body, the mat and a club held still at address stay in it and cancel."""
        near = np.unique([int(np.abs(tarr - (times[j] + o * k)).argmin()) for o in np.linspace(-0.35, 0.35, 9)])
        bg = np.median(np.stack([frames[i] for i in near]), axis=0).astype(np.uint8)
        return cv2.GaussianBlur(cv2.absdiff(frames[j], bg).max(axis=2), (5, 5), 0)

    body_h = np.percentile([abs((s["p"]["la"][1] + s["p"]["ra"][1]) / 2 - s["p"]["nose"][1]) for s in PS], 90) / 0.93
    if body_h < 0.3 * H:
        return {"found": False, "why": "player too small in the picture"}
    ANG = np.deg2rad(np.arange(0, 360, 1.5))
    rr = np.arange(int(0.05 * body_h), int(0.85 * body_h))
    busy = np.zeros(n)                                   # share of the picture that is changing: high = camera moving
    G = max(4, int(0.06 * body_h))
    hands, hits, ends = [], np.zeros((n, len(ANG))), np.zeros((n, len(ANG)), int)
    for j in range(n):
        p = pose_at(times[j])
        hx, hy = (p["lw"][0] + p["rw"][0]) / 2, (p["lw"][1] + p["rw"][1]) / 2
        hands.append((hx, hy))
        diff = moving(j)
        bm = _body_mask(p, W, H)
        busy[j] = float(((diff > CLUB_DIFF) & (bm == 0)).mean())
        cv2.circle(bm, (int(hx), int(hy)), int(45 * H / 1280), 0, -1)      # the shaft starts at the hands
        xs = (hx + np.outer(np.cos(ANG), rr)).astype(int)
        ys = (hy + np.outer(np.sin(ANG), rr)).astype(int)
        ok = (xs >= 4) & (xs < W - 4) & (ys >= 4) & (ys < H - 4)
        xs, ys = np.clip(xs, 0, W - 1), np.clip(ys, 0, H - 1)
        hit = ok & (diff[ys, xs] > CLUB_DIFF) & (bm[ys, xs] == 0)
        seen = ok & (bm[ys, xs] == 0)                     # behind the body: unknown, neither hit nor gap
        for a in range(len(ANG)):
            idx = np.where(seen[a])[0]
            v = hit[a][idx]
            if not len(v):
                continue
            miss = np.cumsum(~v)
            cut = len(v)
            if len(v) > G:
                run = miss[G:] - miss[:-G]
                w = np.where(run == G)[0]
                if len(w):
                    cut = w[0] + 1
            on = np.where(v[:cut])[0]
            if len(on):
                hits[j, a] = len(on)
                ends[j, a] = idx[on[-1]]
    if os.environ.get("SWING_DEBUG"):
        print("busy median %.3f  90th %.3f" % (np.median(busy), np.percentile(busy, 90)))
    if np.median(busy) > BUSY_MAX:
        return {"found": False, "why": "camera is moving"}
    hits[busy > 1.5 * BUSY_MAX] = 0                                # a frame where everything moves tells us nothing
    # one direction per frame, moving smoothly (best path through the frames)
    A = len(ANG)
    ia = np.arange(A)
    dist = np.abs(ia[:, None] - ia[None, :])
    dist = np.minimum(dist, A - dist) * 1.5
    dp, bk = np.zeros_like(hits), np.zeros(hits.shape, int)
    dp[0] = hits[0]
    for j in range(1, n):
        pen = np.maximum(0, dist - 2500 / k * (times[j] - times[j - 1])) * 0.6
        tot = dp[j - 1][None, :] - pen
        bk[j] = tot.argmax(axis=1)
        dp[j] = hits[j] + tot.max(axis=1)
    path = [int(dp[-1].argmax())]
    for j in range(n - 1, 0, -1):
        path.append(int(bk[j][path[-1]]))
    path = np.array(path[::-1])
    jj = np.arange(n)
    ang, rad, hh = ANG[path], rr[ends[jj, path]].astype(float), hits[jj, path]
    cover = hh / (ends[jj, path] + 1.0)                  # how much of the line from the hands to the head is lit
    good = rad[(cover > 0.6) & (hh > 0.1 * body_h)]
    if len(good) < 6:
        return {"found": False, "why": "club not visible"}
    L = np.percentile(good, 75)                          # club length on screen
    conf = (cover > 0.55) & (hh >= 0.12 * L) & (rad > 0.25 * L) & (rad < 1.35 * L)
    ci = np.where(conf)[0]
    if len(ci) < 6:
        return {"found": False, "why": "club not visible"}
    # short gaps are filled in between the frames on either side; long ones are left open (c=0, not drawn):
    # a guess across the top of the swing or through the blur of the downswing would just be a wrong line
    seg = np.zeros(n, int)                               # 0 = not known; otherwise the number of the stretch it is in
    s_id = 1
    turn = lambda a, b: abs((b - a + np.pi) % (2 * np.pi) - np.pi)
    for m in range(len(ci)):
        # joined to the frame before only if that is close in time and the club has not swung far in between
        joined = m and ci[m] - ci[m - 1] <= 4 and turn(ang[ci[m - 1]], ang[ci[m]]) < np.deg2rad(40)
        if m and not joined:
            s_id += 1
        seg[ci[m - 1] if joined else ci[m]:ci[m] + 1] = s_id
    ua = np.unwrap(ang[ci])
    ang_i, rad_i = np.interp(jj, ci, ua), np.interp(jj, ci, rad[ci])
    rad_i = np.array([np.median(rad_i[max(0, j - 2):j + 3]) for j in range(n)])
    hx, hy = np.array([h[0] for h in hands]), np.array([h[1] for h in hands])
    px, py = hx + np.cos(ang_i) * rad_i, hy + np.sin(ang_i) * rad_i
    for sid in range(1, s_id + 1):                       # smooth each stretch on its own: takes out the jitter
        w = np.where(seg == sid)[0]
        if len(w) >= 3:
            for arr in (px, py):
                v = arr[w].copy()
                arr[w] = [v[max(0, q - 2):q + 3].mean() for q in range(len(w))]
    out = {"found": True, "key": key, "W": W, "H": H, "pts": [
        {"t": round(times[j], 4), "x": round(float(px[j]), 1), "y": round(float(py[j]), 1),
         "hx": round(float(hx[j]), 1), "hy": round(float(hy[j]), 1), "c": int(seg[j])} for j in range(n)],
        "seen": round(float((seg > 0).mean()), 2)}
    write_json(cache, out)
    return out


# ------------------------------------------------------------------ slow-motion video with the skeleton
BONES = [("ls", "rs"), ("lh", "rh"), ("ls", "lh"), ("rs", "rh"), ("ls", "le"), ("le", "lw"), ("rs", "re"), ("re", "rw"),
         ("lh", "lk"), ("lk", "la"), ("rh", "rk"), ("rk", "ra")]
FONT = "C:/Windows/Fonts/msjhbd.ttc"


def render_video(item_id, opt):
    """1080x1350 MP4: the swing in slow motion with skeleton and club path on the left, numbers on the right.
    opt: take/top/impact (video seconds), speed (how slow the video already is), rows [{name, you, c}], title."""
    from PIL import Image, ImageDraw, ImageFont
    d = item_dir(item_id)
    PS = read_json(os.path.join(d, "pose.json"))["samples"]
    take, top, impact, k = float(opt["take"]), float(opt["top"]), float(opt["impact"]), float(opt.get("speed") or 1)
    rows = (opt.get("rows") or [])[:12]
    stretch = max(1.0, 4.0 / k)                           # normal video is slowed 4x; slow motion is left as it is
    t0, t1 = max(0.0, take - 0.7 * k), impact + 1.6 * k
    club = track_club(item_id, take, impact, k) if opt.get("club", True) else {"found": False}
    cpts = club.get("pts", []) if club.get("found") else []
    OW, OH, FPS = 1080, 1350, 30
    cap = cv2.VideoCapture(os.path.join(d, "video.mp4"))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    VW = 760
    sc = min(VW / W, OH / H)
    ox, oy = int((VW - W * sc) / 2), int((OH - H * sc) / 2)
    sp = lambda pt: (int(ox + pt[0] * sc), int(oy + pt[1] * sc))
    F = {s: ImageFont.truetype(FONT, s) for s in (22, 26, 30, 44, 64)}
    COL = {"g": (60, 220, 110), "y": (255, 200, 0), "r": (255, 80, 80), "n": (130, 130, 140)}
    GREY, WHITE, ACC = (130, 130, 140), (255, 255, 255), (255, 214, 0)
    ts = [s["t"] for s in PS]

    def pose_at(t):
        i = int(np.searchsorted(ts, t))
        if i <= 0 or i >= len(PS):
            return PS[min(max(i, 0), len(PS) - 1)]["p"]
        a, b = PS[i - 1], PS[i]
        w = (t - a["t"]) / max(b["t"] - a["t"], 1e-6)
        return {key: [a["p"][key][0] * (1 - w) + b["p"][key][0] * w, a["p"][key][1] * (1 - w) + b["p"][key][1] * w]
                for key in a["p"]}

    def phase(t):
        return ("準備" if t < take else "上桿" if t < top else "下桿" if t < impact
                else "擊球" if t < impact + 0.06 * k else "送桿")

    panel = Image.new("RGB", (OW - VW, OH), (16, 17, 22))  # the part of the panel that never changes
    pd = ImageDraw.Draw(panel)
    pd.rectangle([0, 0, 4, OH], fill=ACC)
    pd.text((24, 26), "GOLF", font=F[64], fill=WHITE)
    pd.text((24, 104), str(opt.get("title") or "揮桿分析")[:16], font=F[22], fill=GREY)
    pd.line([24, 218, OW - VW - 24, 218], fill=(50, 52, 60), width=2)
    y = 240
    for r in rows:
        pd.ellipse([24, y + 6, 44, y + 26], fill=COL.get(r.get("c"), COL["n"]))
        pd.text((56, y), str(r.get("name", ""))[:9], font=F[22], fill=(200, 200, 205))
        pd.text((OW - VW - 20, y + 30), str(r.get("you", ""))[:14], font=F[30], fill=WHITE, anchor="ra")
        y += 78
    if cpts:
        pd.text((24, OH - 196), "桿頭：黃=上桿  紅=下桿", font=F[22], fill=GREY)
    pd.text((24, OH - 150), "慢動作播放" if stretch > 1 else "原速（影片本身是慢動作）", font=F[22], fill=GREY)
    pd.text((24, OH - 104), "揮桿進度", font=F[22], fill=GREY)
    panel = cv2.cvtColor(np.array(panel), cv2.COLOR_RGB2BGR)
    bar = (24, OH - 70, OW - VW - 24)

    raw = os.path.join(d, "export_raw.mp4")
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OW, OH))
    out_n, cur, cur_t = 0, None, None
    while True:
        ok, fr = cap.read()
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not ok or t > t1:
            break
        if t < t0:
            continue
        # show the previous frame until this one is due
        while cur is not None and t0 + out_n / FPS / stretch < t:
            vw.write(cur)
            out_n += 1
        f = np.zeros((OH, OW, 3), np.uint8)
        f[oy:oy + int(H * sc), ox:ox + int(W * sc)] = cv2.resize(fr, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
        ov = f.copy()
        for sid in sorted({c["c"] for c in cpts if c["c"]}):
            part = [c for c in cpts if c["c"] == sid and c["t"] <= t + 1e-3]
            # backswing yellow, downswing red; a stretch that runs through the top changes colour there
            for col, grp in (((0, 230, 255), [c for c in part if c["t"] <= top]),
                             ((70, 70, 255), [c for c in part if c["t"] >= top - 1e-3] if part and part[-1]["t"] > top else [])):
                trail = [sp((c["x"], c["y"])) for c in grp]
                if len(trail) > 1:
                    cv2.polylines(ov, [np.array(trail, np.int32)], False, (0, 0, 0), 9, cv2.LINE_AA)
                    cv2.polylines(ov, [np.array(trail, np.int32)], False, col, 5, cv2.LINE_AA)
        if cpts and cpts[0]["t"] <= t <= cpts[-1]["t"]:
            c = min(cpts, key=lambda c: abs(c["t"] - t))
            if c["c"]:
                cv2.circle(ov, sp((c["x"], c["y"])), 10, (255, 255, 255), -1, cv2.LINE_AA)
        p = pose_at(t)
        for a, b in BONES:
            col = (255, 255, 255) if a[0] != b[0] else ((255, 200, 0) if a[0] == "l" else (0, 140, 255))
            cv2.line(ov, sp(p[a]), sp(p[b]), col, 5, cv2.LINE_AA)
        sh = [(p["ls"][0] + p["rs"][0]) / 2, (p["ls"][1] + p["rs"][1]) / 2]
        hp = [(p["lh"][0] + p["rh"][0]) / 2, (p["lh"][1] + p["rh"][1]) / 2]
        cv2.line(ov, sp(sh), sp(hp), (255, 255, 255), 3, cv2.LINE_AA)
        for name, v in p.items():
            col = (0, 255, 255) if name == "nose" else ((255, 200, 0) if name[0] == "l" else (0, 140, 255))
            cv2.circle(ov, sp(v), 9, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(ov, sp(v), 6, col, -1, cv2.LINE_AA)
        f = cv2.addWeighted(ov, 0.9, f, 0.1, 0)
        f[:, VW:] = panel
        img = Image.fromarray(cv2.cvtColor(f[130:210, VW:], cv2.COLOR_BGR2RGB))      # only the strip that changes
        dd = ImageDraw.Draw(img)
        dd.text((24, 20), phase(t), font=F[44], fill=ACC)
        dd.text((OW - VW - 24, 38), f"{(t - take) / k:+.2f} 秒", font=F[26], fill=GREY, anchor="ra")
        f[130:210, VW:] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        x1, by, x2 = VW + bar[0], bar[1], VW + bar[2]
        cv2.rectangle(f, (x1, by), (x2, by + 10), (60, 52, 50), -1)
        cv2.rectangle(f, (x1, by), (int(x1 + (x2 - x1) * min(1, (t - t0) / (t1 - t0))), by + 10), (255, 255, 255), -1)
        for tt, col in ((take, (140, 130, 130)), (top, (0, 214, 255)), (impact, (80, 80, 255))):
            xx = int(x1 + (x2 - x1) * (tt - t0) / (t1 - t0))
            cv2.rectangle(f, (xx - 2, by - 8), (xx + 2, by + 18), col, -1)
        cur = f
    if cur is not None:
        for _ in range(FPS // 2):                         # hold the last frame half a second
            vw.write(cur)
    vw.release()
    cap.release()
    if cur is None:
        raise RuntimeError("no frames in that part of the video")
    out = os.path.join(d, "export.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", "-preset", "veryfast", "-movflags", "+faststart", out], check=True, timeout=300)
    os.remove(raw)
    return out


# ------------------------------------------------------------------ library
def item_dir(item_id):
    return os.path.join(LIBRARY, item_id)


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def run_tracking(item_id):
    d = item_dir(item_id)
    meta = read_json(os.path.join(d, "meta.json"), {})
    t0 = time.time()
    out = track(os.path.join(d, "video.mp4"), manual_rotate=not meta.get("upright", True))
    out.update({"id": item_id, "seconds": round(time.time() - t0, 2)})
    write_json(os.path.join(d, "pose.json"), out)
    return out


def add_item(upload_path, item_id, size):
    d = item_dir(item_id)
    os.makedirs(d, exist_ok=True)
    video = os.path.join(d, "video.mp4")
    upright = normalize(upload_path, video)
    if not upright:
        shutil.copyfile(upload_path, video)
    write_json(os.path.join(d, "meta.json"), {"id": item_id, "created": time.strftime("%Y-%m-%d %H:%M"),
                                              "upload_mb": round(size / 1e6, 1), "upright": upright})
    return run_tracking(item_id)


def list_items():
    out = []
    if os.path.isdir(LIBRARY):
        for name in os.listdir(LIBRARY):
            meta = ID_RE.match(name) and read_json(os.path.join(LIBRARY, name, "meta.json"))
            if meta:
                out.append(meta)
    return sorted(out, key=lambda m: m.get("created", ""), reverse=True)


# ------------------------------------------------------------------ http
class Handler(BaseHTTPRequestHandler):
    server_version = "SwingServer/2"

    def cors(self):
        origin = self.headers.get("Origin", "")
        if origin in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Key")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Max-Age", "600")

    def reply(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def route(self):
        """-> (parts, item_id or None); replies and returns None when the request is not allowed."""
        if not secrets.compare_digest(self.headers.get("X-Key", ""), KEY):
            self.reply(401, {"error": "bad key"})
            return None
        parts = [p for p in self.path.split("?")[0].split("/") if p]
        item_id = parts[1] if len(parts) > 1 else None
        if item_id is not None and not ID_RE.match(item_id):
            self.reply(400, {"error": "bad id"})
            return None
        return parts, item_id

    def body(self, limit):
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= limit:
            return None
        return self.rfile.read(size)

    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.end_headers()

    def do_GET(self):
        r = self.route()
        if not r:
            return
        parts, item_id = r
        if parts == ["health"]:
            return self.reply(200, {"ok": True, "version": 2})
        if parts == ["library"]:
            return self.reply(200, {"items": list_items()})
        if len(parts) == 2 and parts[0] == "item":
            pose = read_json(os.path.join(item_dir(item_id), "pose.json"))
            if not pose:
                return self.reply(404, {"error": "not found"})
            pose["meta"] = read_json(os.path.join(item_dir(item_id), "meta.json"), {})
            return self.reply(200, pose)
        if len(parts) == 2 and parts[0] == "video":
            path = os.path.join(item_dir(item_id), "video.mp4")
            if not os.path.exists(path):
                return self.reply(404, {"error": "not found"})
            self.send_response(200)
            self.cors()
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(os.path.getsize(path)))
            self.end_headers()
            with open(path, "rb") as f:
                shutil.copyfileobj(f, self.wfile)
            return
        self.reply(404, {"error": "not found"})

    def do_PUT(self):                                    # PUT /item/<id>/meta : notes from the page
        r = self.route()
        if not r:
            return
        parts, item_id = r
        if len(parts) != 3 or parts[0] != "item" or parts[2] != "meta":
            return self.reply(404, {"error": "not found"})
        path = os.path.join(item_dir(item_id), "meta.json")
        meta = read_json(path)
        raw = self.body(64 * 1024)
        if meta is None or raw is None:
            return self.reply(404, {"error": "not found"})
        try:
            extra = json.loads(raw)
        except ValueError:
            return self.reply(400, {"error": "bad json"})
        for k in ("form", "summary"):
            if isinstance(extra.get(k), dict):
                meta[k] = extra[k]
        write_json(path, meta)
        self.reply(200, {"ok": True})

    def do_DELETE(self):                                 # DELETE /item/<id>
        r = self.route()
        if not r:
            return
        parts, item_id = r
        if len(parts) != 2 or parts[0] != "item" or not os.path.isdir(item_dir(item_id)):
            return self.reply(404, {"error": "not found"})
        shutil.rmtree(item_dir(item_id))
        self.reply(200, {"ok": True})

    def do_POST(self):
        r = self.route()
        if not r:
            return
        parts, item_id = r
        try:
            if len(parts) == 2 and parts[0] == "reanalyze":
                if not os.path.exists(os.path.join(item_dir(item_id), "video.mp4")):
                    return self.reply(404, {"error": "not found"})
                out = run_tracking(item_id)
                out["meta"] = read_json(os.path.join(item_dir(item_id), "meta.json"), {})
                return self.reply(200, out)
            if len(parts) == 2 and parts[0] == "ball":   # POST /ball/<id>?impact=<seconds>
                if not os.path.exists(os.path.join(item_dir(item_id), "pose.json")):
                    return self.reply(404, {"error": "not found"})
                m = re.search(r"[?&]impact=([0-9.]+)", self.path)
                if not m:
                    return self.reply(400, {"error": "impact time missing"})
                return self.reply(200, track_ball(item_id, float(m.group(1))))
            if len(parts) == 2 and parts[0] in ("club", "render"):
                if not os.path.exists(os.path.join(item_dir(item_id), "pose.json")):
                    return self.reply(404, {"error": "not found"})
                opt = json.loads(self.body(200_000) or b"{}")
                if parts[0] == "club":                   # POST /club/<id>  {take, impact, speed}
                    return self.reply(200, track_club(item_id, float(opt["take"]), float(opt["impact"]),
                                                      float(opt.get("speed") or 1)))
                path = render_video(item_id, opt)        # POST /render/<id> -> the MP4 itself
                self.send_response(200)
                self.cors()
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(os.path.getsize(path)))
                self.end_headers()
                with open(path, "rb") as f:
                    shutil.copyfileobj(f, self.wfile)
                return
            if parts != ["analyze"]:
                return self.reply(404, {"error": "not found"})
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 < size <= MAX_BYTES:
                return self.reply(413, {"error": "video too large or empty"})
            os.makedirs(UPLOADS, exist_ok=True)
            fd, path = tempfile.mkstemp(suffix=".mp4", dir=UPLOADS)
            try:
                h = hashlib.sha256()
                with os.fdopen(fd, "wb") as f:
                    left = size
                    while left:
                        chunk = self.rfile.read(min(1 << 20, left))
                        if not chunk:
                            break
                        f.write(chunk)
                        h.update(chunk)
                        left -= len(chunk)
                new_id = h.hexdigest()[:16]
                cached = read_json(os.path.join(item_dir(new_id), "pose.json"))
                out = cached or add_item(path, new_id, size)
                out["cached"] = bool(cached)
                out["meta"] = read_json(os.path.join(item_dir(new_id), "meta.json"), {})
                print(f"{'reused' if cached else 'analysed'} {new_id}: {size / 1e6:.1f} MB, {len(out['samples'])} poses")
                self.reply(200, out)
            finally:
                try:
                    os.remove(path)                      # only the upright copy in library/ is kept
                except OSError:
                    pass
        except Exception as e:                           # report, keep serving
            self.reply(500, {"error": str(e)})

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    print(f"Swing analysis server on http://{HOST}:{PORT}")
    print(f"Access key is stored in: {KEY_FILE}")
    print(f"Swings are kept in: {LIBRARY}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
