// Swing analysis, phone-side. Pose tracking runs in the browser (MediaPipe Pose Landmarker).
// analyzeVideo() is the only part that would be swapped for a "send to my PC" backend later.
import { PoseLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODEL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task";
const MAX_SAMPLES = 320;

const $ = (id) => document.getElementById(id);
const I = { nose: 0, ls: 11, rs: 12, le: 13, re: 14, lw: 15, rw: 16, lh: 23, rh: 24, lk: 25, rk: 26, la: 27, ra: 28 };
const BONES = [["ls", "rs"], ["lh", "rh"], ["ls", "lh"], ["rs", "rh"], ["ls", "le"], ["le", "lw"], ["rs", "re"], ["re", "rw"],
               ["lh", "lk"], ["lk", "la"], ["rh", "rk"], ["rk", "ra"]];

// ---------------------------------------------------------------- form
const CLUBS = [["driver", "一號木桿", 10.5], ["3w", "3 號木桿", 15], ["5w", "5 號木桿", 18], ["hybrid", "混合桿", 22],
  ["4i", "4 號鐵", 21], ["5i", "5 號鐵", 24], ["6i", "6 號鐵", 27], ["7i", "7 號鐵", 31], ["8i", "8 號鐵", 35],
  ["9i", "9 號鐵", 39], ["pw", "PW", 44], ["aw", "AW / GW", 50], ["sw", "SW", 56]];
const FIELDS = ["view", "hand", "club", "loft", "height", "player", "speed", "gstHead", "gstBall", "gstDist", "gstMeet", "pcUrl", "pcKey"];

$("club").innerHTML = CLUBS.map(([v, n]) => `<option value="${v}">${n}</option>`).join("");
$("club").value = "7i";
const saved = JSON.parse(localStorage.getItem("swing.form") || "{}");
for (const f of FIELDS) if (saved[f] !== undefined && saved[f] !== "") $(f).value = saved[f];
const defaultLoft = () => CLUBS.find((c) => c[0] === $("club").value)[2];
const syncLoft = () => { $("loft").placeholder = `預設 ${defaultLoft()}`; };
syncLoft();
$("club").addEventListener("change", () => { $("loft").value = ""; syncLoft(); save(); });
function formData() { const o = {}; for (const f of FIELDS) o[f] = $(f).value; return o; }
function save() { localStorage.setItem("swing.form", JSON.stringify(formData())); }
for (const f of FIELDS) $(f).addEventListener("change", save);

// ---------------------------------------------------------------- video pick
const video = $("video");
let queue = [], batchTag = "";                         // several videos picked at once
let fileUrl = null, fileBlob = null, currentId = null;   // currentId: this swing's id in the PC library
function setVideo(url, name, blob = null) {
  currentId = null;
  if (fileUrl) URL.revokeObjectURL(fileUrl);
  fileUrl = url;
  fileBlob = blob;
  video.src = url;
  video.load();
  $("fileName").textContent = name ? `已選擇：${name}` : "";
  $("go").disabled = false;
  $("result").hidden = true;
}
for (const id of ["fileCam", "fileLib"]) {
  $(id).addEventListener("change", (e) => {
    const fs = [...e.target.files];
    if (!fs.length) return;
    setVideo(URL.createObjectURL(fs[0]), fs[0].name, fs[0]);
    queue = fs.length > 1 ? fs : [];
    if (queue.length) $("fileName").textContent = `已選擇 ${fs.length} 支影片，會一支一支傳到電腦分析。`;
    e.target.value = "";
  });
}
const demo = new URLSearchParams(location.search).get("demo");   // local testing only
if (demo) setVideo(demo, demo);

// ---------------------------------------------------------------- pose tracking
let landmarker = null, tsBase = 0;
async function getLandmarker() {
  if (landmarker) return landmarker;
  const fileset = await FilesetResolver.forVisionTasks(WASM);
  const make = (delegate) => PoseLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL, delegate }, runningMode: "VIDEO", numPoses: 1,
  });
  try { landmarker = await make("GPU"); } catch { landmarker = await make("CPU"); }
  return landmarker;
}
const once = (el, ev) => new Promise((r) => el.addEventListener(ev, r, { once: true }));
async function seek(t) {
  const p = once(video, "seeked");
  video.currentTime = t;
  await p;
}
function progress(frac, text) {
  $("barFill").style.width = `${Math.round(frac * 100)}%`;
  $("progText").textContent = batchTag + text;
}

async function analyzeVideo() {
  if (video.readyState < 1) await once(video, "loadedmetadata");
  progress(0, "載入姿勢模型…（第一次會比較久）");
  const lm = await getLandmarker();
  try { await video.play(); video.pause(); } catch { /* iOS: needs a tap, we are inside one */ }
  const dur = video.duration, W = video.videoWidth, H = video.videoHeight;
  const step = Math.max(1 / 30, dur / MAX_SAMPLES);
  const samples = [];
  for (let t = 0; t < dur - 0.01; t += step) {
    await seek(t);
    const res = lm.detectForVideo(video, Math.round(tsBase + t * 1000));
    if (res.landmarks && res.landmarks[0]) {
      const p = {}, w = {};
      for (const k in I) {
        p[k] = [res.landmarks[0][I[k]].x * W, res.landmarks[0][I[k]].y * H];
        w[k] = res.worldLandmarks[0][I[k]];
      }
      samples.push({ t, p, w });
    }
    progress(t / dur, `分析中 ${Math.round((t / dur) * 100)}%`);
  }
  tsBase += dur * 1000 + 1000;
  return { samples, W, H, dur, step };
}

// ---------------------------------------------------------------- PC-side analysis (hybrid mode)
const pcBase = () => $("pcUrl").value.trim().replace(/\/+$/, "");
async function pcHealth() {
  const r = await fetch(`${pcBase()}/health`, { headers: { "X-Key": $("pcKey").value.trim() } });
  if (r.status === 401) throw new Error("金鑰不正確");
  if (!r.ok) throw new Error(`電腦回應 ${r.status}`);
}
$("pcTest").addEventListener("click", async () => {
  $("pcStatus").textContent = "連線中…";
  try { await pcHealth(); $("pcStatus").textContent = "已連上電腦。"; }
  catch (e) { $("pcStatus").textContent = `連不上：${e.message === "Failed to fetch" ? "電腦沒開或網址不對" : e.message}`; }
});
async function pcFetch(path, opts = {}) {
  const r = await fetch(pcBase() + path, { ...opts, headers: { "X-Key": $("pcKey").value.trim(), ...(opts.headers || {}) } });
  if (!r.ok) { const e = new Error(`電腦回應 ${r.status}`); e.status = r.status; throw e; }
  return r;
}
async function fingerprint(blob) {          // same video -> same id, so it is never uploaded twice
  const buf = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return [...new Uint8Array(buf)].slice(0, 8).map((b) => b.toString(16).padStart(2, "0")).join("");
}
async function analyzeOnPc() {
  progress(0, "連線到電腦…");
  try { await pcHealth(); } catch (e) { throw new Error(e.message === "Failed to fetch" ? "連不上電腦" : e.message); }
  const blob = fileBlob || await (await fetch(video.currentSrc)).blob();
  if (video.readyState < 1) {                // a file the phone cannot open must not hang the queue
    const ok = await Promise.race([once(video, "loadedmetadata").then(() => true), once(video, "error").then(() => false),
      new Promise((r) => setTimeout(() => r(true), 8000))]);
    if (!ok) throw new Error("這個檔案不是可以播放的影片");
  }
  try {
    progress(0.05, "檢查是否分析過…");
    const hit = await (await pcFetch(`/item/${await fingerprint(blob)}`)).json();
    hit.cached = true;
    return hit;
  } catch (e) { if (e.status && e.status !== 404) throw e; }
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("POST", `${pcBase()}/analyze`);
    x.setRequestHeader("X-Key", $("pcKey").value.trim());
    x.setRequestHeader("Content-Type", "application/octet-stream");
    x.responseType = "json";
    x.upload.onprogress = (e) => progress((e.loaded / e.total) * 0.6, `上傳到電腦 ${Math.round((e.loaded / e.total) * 100)}%`);
    x.upload.onload = () => progress(0.7, "電腦分析中…");
    x.onload = () => (x.status === 200 && x.response && x.response.samples
      ? resolve(x.response) : reject(new Error((x.response && x.response.error) || `電腦回應 ${x.status}`)));
    x.onerror = () => reject(new Error("連不上電腦"));
    x.timeout = 180000;
    x.ontimeout = () => reject(new Error("電腦分析逾時"));
    x.send(blob);
  });
}

// ---------------------------------------------------------------- geometry
const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
function spineTilt(p) {
  const s = mid(p.ls, p.rs), h = mid(p.lh, p.rh);
  return (Math.atan2(Math.abs(s[0] - h[0]), h[1] - s[1]) * 180) / Math.PI;
}
function kneeFlex(p, side) {
  const h = p[side + "h"], k = p[side + "k"], a = p[side + "a"];
  const v1 = [h[0] - k[0], h[1] - k[1]], v2 = [a[0] - k[0], a[1] - k[1]];
  const c = (v1[0] * v2[0] + v1[1] * v2[1]) / (Math.hypot(...v1) * Math.hypot(...v2));
  return 180 - (Math.acos(Math.max(-1, Math.min(1, c))) * 180) / Math.PI;
}
function unwrapDeg(xs) {
  const out = [xs[0]];
  for (let i = 1; i < xs.length; i++) {
    let d = xs[i] - xs[i - 1];
    while (d > 180) d -= 360;
    while (d < -180) d += 360;
    out.push(out[i - 1] + d);
  }
  return out;
}

// ---------------------------------------------------------------- swing events + metrics
// Slow-motion video stretches time: k = how many times slower than real life (iPhone slo-mo plays 120 fps
// footage 4x slower, 240 fps 8x). "auto" tries each and keeps the one whose downswing lasts about as long as
// a real one (about 0.28 s; real downswings run 0.2-0.45 s, so the three choices do not overlap much).
function measure(d, form) {
  if (form.speed && form.speed !== "auto") return measureAt(d, form, Number(form.speed));
  let best = null, err = null;
  for (const k of [1, 4, 8]) {
    try {
      const m = measureAt(d, form, k), off = Math.abs(Math.log(m.downswing / 0.28));
      if (!best || off < best.off) best = { m, off };
    } catch (e) { err = err || e; }
  }
  if (!best) throw err;
  best.m.speedAuto = true;
  return best.m;
}
function measureAt({ samples: S0 }, form, k) {
  const S = k === 1 ? S0 : S0.map((s) => ({ ...s, t: s.t / k }));   // back to real-life seconds
  if (S.length < 20) throw new Error("影片裡偵測不到完整的人，請確認全身入鏡。");
  const n = S.length;
  const hs = S.map((s) => mid(s.p.lw, s.p.rw));
  const heights = S.map((s) => (mid(s.p.la, s.p.ra)[1] - s.p.nose[1]) / 0.93).sort((a, b) => a - b);
  const bodyPx = heights[Math.floor(n * 0.9)];

  // hand speed in body-heights per second, lightly smoothed
  const raw = hs.map((_, i) => {
    const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1);
    return dist(hs[a], hs[b]) / (S[b].t - S[a].t) / bodyPx;
  });
  const sp = raw.map((_, i) => mean(raw.slice(Math.max(0, i - 1), Math.min(n, i + 2))));
  const peak = sp.indexOf(Math.max(...sp));
  if (sp[peak] < 0.8) throw new Error("找不到揮桿動作，請確認影片裡有一次完整的揮桿。");

  // top: walk back from the fastest moment (downswing) to the pause before it
  let top = peak;
  while (top > 0 && sp[top] > 0.2 * sp[peak]) top--;
  while (top > 0 && sp[top - 1] < sp[top]) top--;
  // takeaway: back through the pause, then back through the backswing until the hands are still
  let j = top;
  while (j > 0 && sp[j] < 0.25) j--;
  while (j > 0 && sp[j] >= 0.08) j--;
  const take = j;
  const a0 = Math.max(0, take - 12), addr = S.slice(a0, Math.max(a0 + 1, take));
  const handAddr = [mean(addr.map((s) => mid(s.p.lw, s.p.rw)[0])), mean(addr.map((s) => mid(s.p.lw, s.p.rw)[1]))];
  // impact: hands come back closest to where they were at address
  let impact = top + 1, best = Infinity;
  for (let i = top + 1; i < n && S[i].t - S[top].t < 0.8; i++) {
    const d = dist(hs[i], handAddr);
    if (d < best) { best = d; impact = i; }
  }
  if (impact <= top || top <= take) throw new Error("無法判斷上桿與下桿，請換一支只含一次揮桿的影片。");

  const trail = form.hand === "left" ? "l" : "r", lead = trail === "r" ? "l" : "r";
  const addrP = addr[addr.length - 1].p;
  const spine0 = mean(addr.map((s) => spineTilt(s.p)));
  // head height is measured against the lead ankle (planted through impact), which cancels
  // most of the picture shift when the phone is hand-held
  const rel = (s) => s.p.nose[1] - s.p[lead + "a"][1];
  const nose0 = mean(addr.map(rel));
  const turn = (a, b) => {
    const seq = unwrapDeg(S.map((s) => (Math.atan2(s.w[b].z - s.w[a].z, s.w[b].x - s.w[a].x) * 180) / Math.PI));
    const base = mean(seq.slice(a0, Math.max(a0 + 1, take)));
    return Math.abs(seq[top] - base);
  };
  const bs = S[top].t - S[take].t, ds = S[impact].t - S[top].t;

  // power: when do hips, shoulders and hands reach top speed in the downswing?
  const rotSeq = (a, b) => unwrapDeg(S.map((s) => (Math.atan2(s.w[b].z - s.w[a].z, s.w[b].x - s.w[a].x) * 180) / Math.PI));
  const hipSeq = rotSeq("lh", "rh"), shSeq = rotSeq("ls", "rs");
  const rate = (seq, i) => { const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1); return Math.abs(seq[b] - seq[a]) / (S[b].t - S[a].t); };
  const end = Math.min(n - 1, impact + 1);
  const peakAt = (f) => { let bi = top, bv = -1; for (let i = top; i <= end; i++) { const v = f(i); if (v > bv) { bv = v; bi = i; } } return { i: bi, v: bv }; };
  const pHip = peakAt((i) => rate(hipSeq, i)), pSh = peakAt((i) => rate(shSeq, i)), pHand = peakAt((i) => sp[i]);
  const before = (i) => S[impact].t - S[i].t;                       // seconds before impact
  const baseTurn = (seq) => mean(seq.slice(a0, Math.max(a0 + 1, take)));
  const xFactor = Math.abs((shSeq[top] - baseTurn(shSeq)) - (hipSeq[top] - baseTurn(hipSeq)));
  const headUp = (i) => (-(rel(S[i]) - nose0) / bodyPx) * 100;    // % of height, + = up
  return {
    idx: { address: Math.max(0, take - 1), top, impact }, bodyPx, speed: k,
    spineAddr: spine0, spineTop: spineTilt(S[top].p), spineImpact: spineTilt(S[impact].p),
    trailKneeAddr: kneeFlex(addrP, trail), trailKneeTop: kneeFlex(S[top].p, trail),
    leadKneeAddr: kneeFlex(addrP, lead), leadKneeImpact: kneeFlex(S[impact].p, lead),
    headTop: headUp(top), headImpact: headUp(impact),
    shoulderTurn: turn("ls", "rs"), hipTurn: turn("lh", "rh"),
    backswing: bs, downswing: ds, tempo: bs / ds,
    xFactor, seq: { hip: before(pHip.i), shoulder: before(pSh.i), hand: before(pHand.i) },
    handPeak: pHand.v, frameGap: (S[impact].t - S[top].t) / Math.max(1, impact - top),
  };
}

// ---------------------------------------------------------------- benchmarks + feedback
const band = (v, g, y) => (v >= g[0] && v <= g[1] ? "g" : v >= y[0] && v <= y[1] ? "y" : "r");
function buildRows(m, form) {
  const dtl = form.view === "dtl";
  const cm = form.height ? Number(form.height) / 100 : null;
  const head = (pct) => (cm ? `${pct >= 0 ? "+" : ""}${(pct * cm).toFixed(1)} cm` : `${pct >= 0 ? "+" : ""}${pct.toFixed(0)}%`);
  const rows = [
    { id: "tempo", name: "節奏（上桿：下桿）", you: `${m.tempo.toFixed(1)} : 1`, pro: "約 3 : 1", c: band(m.tempo, [2.5, 3.5], [2.0, 4.0]) },
    { id: "backswing", name: "上桿時間", you: `${m.backswing.toFixed(2)} 秒`, pro: "0.7–0.8 秒", c: band(m.backswing, [0.6, 0.95], [0.5, 1.2]) },
    { id: "downswing", name: "下桿時間", you: `${m.downswing.toFixed(2)} 秒`, pro: "約 0.25 秒", c: band(m.downswing, [0.2, 0.3], [0.17, 0.4]) },
    { id: "shoulder", name: "肩膀轉動（頂點）", you: `約 ${m.shoulderTurn.toFixed(0)}°`, pro: "約 90°", c: band(m.shoulderTurn, [80, 115], [65, 125]) },
    { id: "hip", name: "髖部轉動（頂點）", you: `約 ${m.hipTurn.toFixed(0)}°`, pro: "約 40°", c: band(m.hipTurn, [30, 55], [20, 65]) },
    { id: "trailKnee", name: "後腳膝蓋彎曲（頂點）", you: `${m.trailKneeTop.toFixed(0)}°`, pro: "保留 5–10°", c: band(m.trailKneeTop, [5, 25], [0, 35]) },
    { id: "headImpact", name: "頭部高度（擊球）", you: head(m.headImpact), pro: "接近 0", c: band(Math.abs(m.headImpact), [0, 3], [0, 6]) },
    { id: "headTop", name: "頭部高度（頂點）", you: head(m.headTop), pro: "接近 0", c: band(Math.abs(m.headTop), [0, 3], [0, 6]) },
  ];
  if (dtl) {
    const d = m.spineTop - m.spineAddr;
    rows.splice(5, 0,
      { id: "spineAddr", name: "脊椎前傾（準備）", you: `${m.spineAddr.toFixed(0)}°`, pro: "約 40°", c: band(m.spineAddr, [35, 45], [28, 50]) },
      { id: "spineKeep", name: "脊椎前傾變化（到頂點）", you: `${d >= 0 ? "+" : ""}${d.toFixed(0)}°`, pro: "大致維持", c: band(Math.abs(d), [0, 5], [0, 12]) });
  }
  return rows;
}
const GOOD = {
  tempo: "節奏接近職業的 3 : 1，上桿和下桿的快慢搭配得很好。",
  shoulder: "肩膀轉得很滿，上桿到頂點時接近職業水準。",
  hip: "髖部轉動的量恰當，下半身穩定。",
  trailKnee: "後腳膝蓋在頂點保留了適當的彎曲。",
  spineKeep: "上桿時脊椎角度維持得很好，沒有站起來。",
  spineAddr: "準備姿勢的前傾角度恰當。",
  headImpact: "擊球時頭部高度很穩。",
  headTop: "上桿時頭部高度很穩。",
  downswing: "下桿速度夠快。",
  backswing: "上桿時間恰當。",
};
const FIX = {
  tempo: (m) => m.tempo > 3 ? ["上桿太慢", "上桿拖太久，到頂點時力量會斷掉。",
      ["數拍子空揮：心裡數「1、2、3」上桿、「4」擊球，四拍一樣快。每天 20 下。", "手機開節拍器每分鐘 80 拍，照拍子打球。每次 30 球。", "上桿到頂點不停頓，直接接下桿。空揮 15 下。"]]
    : ["上桿太急", "上桿太快，身體來不及轉到位。",
      ["數拍子空揮：「1、2、3」上桿、「4」擊球。每天 20 下。", "用一半的速度上桿，到頂點確認肩膀轉滿再下桿。15 下。", "手機開節拍器每分鐘 70 拍，照拍子打球。每次 30 球。"]],
  spineKeep: () => ["上桿時身體站起來了", "脊椎前傾變少，擊球時要再蹲回去，容易打厚或打薄。",
    ["屁股貼牆上桿：背對牆，屁股輕碰牆面，上桿時不離開牆。每天 15 下。", "胸口對著球上桿：感覺胸口一直朝向地面。空揮 20 下。", "半揮桿打球，只注意頭的高度不變。每次 20 球。"]],
  shoulder: () => ["肩膀轉得不夠", "上桿轉不滿，距離會變短。",
    ["雙手抱胸轉體：左肩轉到下巴下方。每天 20 下。", "上桿到頂點停 2 秒，確認背部朝向目標。15 下。", "坐在椅子上轉上半身，固定下半身。每天 20 下。"]],
  hip: (m) => m.hipTurn < 30 ? ["髖部轉得太少", "下半身鎖太死，肩膀也轉不開。",
      ["上桿時讓前腳膝蓋往球的方向移動一點。空揮 20 下。", "雙手叉腰練習髖部轉動。每天 20 下。", "前腳腳跟可以稍微離地上桿。15 下。"]]
    : ["髖部轉太多", "髖部跟著肩膀一起轉，上下半身沒有扭轉差。",
      ["後腳膝蓋保持朝前上桿。空揮 20 下。", "兩膝夾一顆球上桿。15 下。", "上桿時感覺後腳內側踩緊地面。20 下。"]],
  headImpact: () => ["擊球時頭部上下移動太多", "頭的高度一變，桿頭回到球的位置就不準。",
    ["頭頂輕靠牆做上桿與下桿。每天 15 下。", "半揮桿打球，眼睛盯著球的後緣。每次 20 球。", "請朋友用球桿握把輕放在你頭頂上方，揮桿時不要碰到。10 下。"]],
  headTop: () => ["上桿時頭部上下移動太多", "頭的高度一變，下桿就要花力氣修正。",
    ["頭頂輕靠牆做上桿。每天 15 下。", "胸口朝地面上桿。空揮 20 下。", "半揮桿打球，注意頭的高度。每次 20 球。"]],
  trailKnee: (m) => m.trailKneeTop < 5 ? ["後腳膝蓋完全打直", "膝蓋鎖死後身體容易站起來。",
      ["上桿時保留一點後腳膝蓋的彎度。空揮 20 下。", "後腳內側踩緊上桿。15 下。", "對著鏡子檢查頂點時的後腳。10 下。"]]
    : ["後腳膝蓋彎太多", "蹲太低會限制轉身。",
      ["上桿時讓後腳稍微伸直。空揮 20 下。", "站高一點做準備姿勢。15 下。", "對著鏡子檢查頂點時的後腳。10 下。"]],
  spineAddr: (m) => m.spineAddr < 35 ? ["準備時站得太直", "前傾不夠，手臂沒有空間揮動。",
      ["從髖部往前彎，讓手臂自然下垂再握桿。每天 15 下。", "準備好後檢查：肩膀在腳尖正上方。10 下。", "球桿橫放在髖部，往後推屁股做前傾。15 下。"]]
    : ["準備時彎得太低", "前傾太多容易失去平衡。",
      ["站高一點，重心放在腳掌中間。每天 15 下。", "準備好後檢查：肩膀在腳尖正上方。10 下。", "握桿後胸口稍微挺起。15 下。"]],
  downswing: () => ["下桿偏慢", "下桿速度不夠，球速上不來。",
    ["倒拿球桿揮，聽「咻」聲出現在球的位置之後。每天 20 下。", "由下半身先啟動下桿。空揮 15 下。", "連續揮桿不停頓 5 次為一組。3 組。"]],
  backswing: (m) => FIX.tempo(m),
};
const FIX_ORDER = ["tempo", "spineKeep", "shoulder", "headImpact", "hip", "headTop", "trailKnee", "spineAddr", "downswing", "backswing"];

// ---------------------------------------------------------------- power + distance
function powerRows(m, form) {
  const { hip, shoulder, hand } = m.seq, tol = m.frameGap * 0.6;
  const parts = [["髖", hip], ["肩", shoulder], ["手", hand]].sort((a, b) => b[1] - a[1]);
  const order = parts.map((p) => p[0]).join(" → ");
  const good = hip >= shoulder - tol && shoulder >= hand - tol;
  const half = hip >= hand - tol;
  const c = good ? "g" : half ? "y" : "r";
  const rows = [
    { name: "發力順序", you: order, pro: "髖 → 肩 → 手", c },
    { name: "上下半身扭轉差（頂點）", you: `約 ${m.xFactor.toFixed(0)}°`, pro: "約 45–50°", c: band(m.xFactor, [35, 60], [25, 70]) },
  ];
  if (form.height) rows.push({ name: "雙手最高速度", you: `約 ${(m.handPeak * Number(form.height) / 100).toFixed(1)} m/s`, pro: "—", c: "n" });
  const note = (good ? "下半身先啟動，再帶動肩膀和手，力量有照順序傳上來。"
    : half ? "髖部有先動，但肩膀和手的順序不夠清楚。"
    : "手或肩膀比髖部先加速，力量是用上半身硬打出來的。試著由下半身先啟動下桿。")
    + ` 影片每格間隔 ${(m.frameGap * 1000).toFixed(0)} 毫秒，順序只能看個大概；用 60 fps 以上拍會準很多。`;
  return { rows, note };
}

// Carry and roll fitted to 58 Trackman shots (4–PW irons, ball speed 38–58 m/s) from this project.
// carry_yd = 4.25*ballSpeed - 0.60*loft - 35.3 (fit error about 2–3 yd on that data); roll_yd = 32.4 - 0.72*loft
const SMASH = { "4i": 1.34, "5i": 1.37, "6i": 1.31, "7i": 1.31, "8i": 1.24, "9i": 1.22, pw: 1.17 };
function distance(form) {
  const head = Number(form.gstHead), gstDist = Number(form.gstDist), meet = Number(form.gstMeet);
  let ball = Number(form.gstBall), guessed = false;
  const rows = [], notes = [];
  let traj = null;
  if (head) rows.push(["桿頭速度（GST-8）", `${head} m/s`]);
  if (!ball && head && (meet || SMASH[form.club])) { ball = head * (meet || SMASH[form.club]); guessed = true; }
  if (ball) rows.push([guessed ? "球速（由桿頭速度推算）" : "球速（GST-8）", `${ball.toFixed(1)} m/s`]);
  if (meet) rows.push(["擊球效率（GST-8）", meet]);
  if (gstDist) rows.push(["GST-8 推定距離", `${gstDist} yd`]);
  if (ball && SMASH[form.club]) {
    const loft = Number(form.loft) || CLUBS.find((c) => c[0] === form.club)[2];
    const carry = 4.25 * ball - 0.6 * loft - 35.3, roll = Math.max(1, 32.4 - 0.72 * loft);
    rows.push(["估計 Carry", `${carry.toFixed(0)} yd`], ["估計滾動", `${roll.toFixed(0)} yd`], ["估計 Total", `${(carry + roll).toFixed(0)} yd`]);
    notes.push(`用球速 ${ball.toFixed(1)} m/s 和桿面角度 ${loft}° 估算，模型以 58 筆 Trackman 鐵桿數據校正。`);
    if (ball < 38 || ball > 58) notes.push("這個球速超出校正資料的範圍（38–58 m/s），估計值較不可靠。");
    if (guessed) notes.push("沒有填球速，是用桿頭速度推算的，誤差較大。");
    notes.push("滾動距離會隨場地軟硬變化，這裡是 Trackman 預設條件下的值。");
    // shape of the flight seen from the side: launch and landing angle follow the loft in the same Trackman data
    // (launch about 0.62 x loft, landing about 34 + 0.38 x loft; only 19 of the shots had these, so this is a sketch)
    const la = 0.62 * loft, ld = 34 + 0.38 * loft;
    const ta = Math.tan((la * Math.PI) / 180), tb = Math.tan((ld * Math.PI) / 180);
    const px = (carry * tb) / (ta + tb);                     // the peak sits past the middle: steeper coming down
    const apex = carry * (0.14 + 0.002 * loft);              // height is about 20% of carry (7i) to 23% (PW) in that data
    traj = { carry, total: carry + roll, px, py: apex / 0.75, apex, la, ld };
    rows.push(["估計最高點", `約 ${traj.apex.toFixed(0)} yd`]);
    notes.push("彈道圖的起飛角、落地角和最高點是依桿面角度套用典型值畫的示意，不是量到的。");
  } else if (ball) {
    notes.push("木桿、混合桿與挖起桿還沒有校正資料，暫時只顯示 GST-8 的數字。");
  }
  return { rows, notes, traj };
}
// side view of the predicted flight: carry, highest point, roll
function trajSvg(tr) {
  const W = 340, H = 150, L = 14, B = H - 26, sx = (W - 2 * L) / (tr.total * 1.02), sy = Math.min(sx, (B - 22) / tr.apex);
  const X = (x) => (L + x * sx).toFixed(1), Y = (y) => (B - y * sy).toFixed(1);
  const ax = tr.px + (tr.carry / 2 - tr.px) * 0.25;         // the curve peaks a little toward the middle of the two
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="預測彈道側面圖">
    <line x1="${L}" y1="${B}" x2="${W - L}" y2="${B}" stroke="#4a5" stroke-width="2"/>
    <path d="M ${X(0)} ${Y(0)} C ${X(tr.px)} ${Y(tr.py)} ${X(tr.px)} ${Y(tr.py)} ${X(tr.carry)} ${Y(0)}" fill="none" stroke="#ff5aff" stroke-width="3"/>
    <line x1="${X(tr.carry)}" y1="${B}" x2="${X(tr.total)}" y2="${B}" stroke="#ff5aff" stroke-width="3" stroke-dasharray="5 5"/>
    <circle cx="${X(0)}" cy="${B}" r="4" fill="#fff"/><circle cx="${X(tr.carry)}" cy="${B}" r="4" fill="#ff5aff"/><circle cx="${X(tr.total)}" cy="${B}" r="4" fill="#ffd600"/>
    <g fill="#ddd" font-size="11" text-anchor="middle">
      <text x="${X(ax)}" y="${(B - tr.apex * sy - 7).toFixed(1)}">最高 約${tr.apex.toFixed(0)} yd</text>
      <text x="${X(tr.carry)}" y="${B + 16}" text-anchor="end">Carry ${tr.carry.toFixed(0)}</text>
      <text x="${X(tr.total)}" y="${B + 16}" text-anchor="end" fill="#ffd600" dx="2" dy="-22">Total ${tr.total.toFixed(0)} yd</text>
    </g></svg>`;
}

// ---------------------------------------------------------------- render
let data = null, metrics = null, segEnd = 0;
function render(form) {
  const rows = buildRows(metrics, form);
  const cnt = { g: 0, y: 0, r: 0 };
  rows.forEach((r) => cnt[r.c]++);
  $("score").innerHTML = `<div class="pill g"><b>${cnt.g}</b><span>達標</span></div><div class="pill y"><b>${cnt.y}</b><span>接近</span></div><div class="pill r"><b>${cnt.r}</b><span>待改善</span></div>`;
  $("table").innerHTML = `<tr><th>項目</th><th class="num">你</th><th class="num">職業</th></tr>` +
    rows.map((r) => `<tr><td><span class="dot ${r.c}"></span>${r.name}</td><td class="num">${r.you}</td><td class="num">${r.pro}</td></tr>`).join("");
  $("tableNote").textContent = `影片速度：${metrics.speedAuto ? "自動判斷為" : ""}${metrics.speed === 1 ? "正常速度" : `慢動作 ${metrics.speed} 倍`}${metrics.speedAuto ? "（不對的話請在上面手動選）" : ""}。` + (form.height ? "" : " 沒有填身高，頭部移動以身高的百分比表示。");
  const strong = rows.filter((r) => r.c === "g" && GOOD[r.id]).slice(0, 2);
  $("strong").innerHTML = strong.length ? strong.map((r) => `<li>${GOOD[r.id]}</li>`).join("") : "<li>這次沒有達標的項目，先專心修下面那一件事。</li>";
  const bad = FIX_ORDER.map((id) => rows.find((r) => r.id === id)).filter(Boolean);
  const pick = bad.find((r) => r.c === "r") || bad.find((r) => r.c === "y");
  if (pick) {
    const [title, why, drills] = FIX[pick.id](metrics);
    $("fix").innerHTML = `<b>${title}</b><p>${why}</p><p class="hint">下週練習</p><ol>${drills.map((d) => `<li>${d}</li>`).join("")}</ol>`;
  } else $("fix").innerHTML = "<p>所有項目都達標，維持現在的練習。</p>";

  const pw = powerRows(metrics, form);
  $("powerTable").innerHTML = `<tr><th>項目</th><th class="num">你</th><th class="num">職業</th></tr>` +
    pw.rows.map((r) => `<tr><td><span class="dot ${r.c}"></span>${r.name}</td><td class="num">${r.you}</td><td class="num">${r.pro}</td></tr>`).join("");
  $("powerNote").textContent = pw.note;

  const dist = distance(form);
  $("gstCard").hidden = !dist.rows.length;
  $("gstTable").innerHTML = dist.rows.map(([n, v]) => `<tr><td>${n}</td><td class="num">${v}</td></tr>`).join("");
  $("distNote").textContent = dist.notes.join(" ");
  $("traj").innerHTML = dist.traj ? trajSvg(dist.traj) : "";
  $("itemActions").hidden = !currentId;
  $("result").hidden = false;
  return { tempo: metrics.tempo, g: cnt.g, y: cnt.y, r: cnt.r };
}

// ---------------------------------------------------------------- history (kept on the PC)
const clubName = (v) => (CLUBS.find((c) => c[0] === v) || [0, v || ""])[1];
async function loadHistory() {
  if (!pcBase()) { $("history").hidden = true; return; }
  try {
    const { items } = await (await pcFetch("/library")).json();
    $("history").hidden = !items.length;
    $("historyList").innerHTML = items.map((it) => {
      const f = it.form || {}, s = it.summary;
      return `<button class="hist" data-id="${it.id}"><span>${clubName(f.club)}${f.player ? " · " + escapeHtml(f.player) : ""}<small>${it.created}</small></span>` +
        `<span class="tag">${s ? `節奏 ${Number(s.tempo).toFixed(1)}:1 · ${s.g} 綠 ${s.y} 黃 ${s.r} 紅` : "尚無摘要"}</span></button>`;
    }).join("");
  } catch { $("history").hidden = true; }
}
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
async function saveMeta(form, summary) {
  if (!currentId) return;
  const keep = {}; for (const f of FIELDS) if (!f.startsWith("pc")) keep[f] = form[f];
  try {
    await pcFetch(`/item/${currentId}/meta`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ form: keep, summary }) });
  } catch (e) { console.warn("could not save notes", e); }
}
// Where the ball goes after we lose sight of it, on the picture. A ball flying away slows down on screen
// toward a point; fit that slow-down (speed proportional to the distance left) and a straight line for the side drift.
function predictFlight(b) {
  const F = b.flight;
  if (F.length < 5) return null;
  let n = 0, sy = 0, sv = 0, syy = 0, syv = 0;
  for (let i = 0; i + 2 < F.length; i++) {                 // two frames apart: less jitter in the speed
    const dt = F[i + 2].t - F[i].t, v = (F[i + 2].y - F[i].y) / dt, y = F[i + 1].y;
    n++; sy += y; sv += v; syy += y * y; syv += y * v;
  }
  const c = (n * syv - sy * sv) / (n * syy - sy * sy), a = (sv - c * sy) / n;
  const k = -c, yInf = -a / c, last = F[F.length - 1];
  if (!(k > 0.3 && k < 20) || !(yInf < last.y) || last.y - yInf > 0.5 * b.H) return null;
  let m = 0, sx = 0, sxy = 0, s1 = 0, s2 = 0;               // x as a straight line of y
  for (const f of F) { m++; sx += f.x; s1 += f.y; s2 += f.y * f.y; sxy += f.x * f.y; }
  const slope = (m * sxy - sx * s1) / (m * s2 - s1 * s1);
  return {
    span: 1.5,
    at: (t) => { const y = yInf + (last.y - yInf) * Math.exp(-k * (t - last.t)); return [last.x + slope * (y - last.y), y]; },
  };
}
// club head path: found on the PC (needs the stored video and a camera that stands still), drawn by drawOverlay
async function loadClub() {
  const note = $("ballNote"), target = data, S = data.samples, ix = metrics.idx;
  note.textContent = "";
  if (!currentId) { note.textContent = "桿頭軌跡需要電腦分析，這次是手機分析所以沒有。"; return; }
  try {
    const c = await (await pcFetch(`/club/${currentId}`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ take: S[ix.address].t, impact: S[ix.impact].t, speed: metrics.speed || 1 }) })).json();
    if (target !== data) return;
    data.club = c;
    note.textContent = c.found
      ? `桿頭軌跡：黃色是上桿、紅色是下桿。看得清楚的畫面佔 ${Math.round(c.seen * 100)}%；球桿被身體擋住或揮太快糊掉的地方留空不畫。`
      : "這支影片沒有畫桿頭軌跡：" + ({ "camera is moving": "鏡頭在移動或畫面晃動，需要腳架固定拍攝。", "player too small in the picture": "人在畫面裡太小，球桿太細看不清楚。" }[c.why] || "球桿和背景分不出來（例如深色桿身對著夜空）。");
  } catch (e) { note.textContent = `桿頭分析失敗：${e.message}`; }
}
const SHOW_CLUB = false;   // club head path is switched off too: too many gaps to be useful (code kept)
const SHOW_BALL = false;   // ball flight is switched off for now (the tracking code below is kept)
async function loadBall() {
  const note = $("ballNote"), target = data;
  note.textContent = "";
  if (!currentId) { note.textContent = "球的彈道需要電腦分析，這次是手機分析所以沒有。"; return; }
  try {
    const b = await (await pcFetch(`/ball/${currentId}?impact=${data.samples[metrics.idx.impact].t.toFixed(3)}`, { method: "POST" })).json();
    if (target !== data) return;
    data.ball = b;
    if (!b.found) note.textContent = "找不到被打出去的球（球太小、被擋住，或畫面太亮）。";
    else if (!b.flight.length) note.textContent = "有找到地墊上的球，但飛出去後在畫面上看不到。";
    else {
      const f = b.flight[Math.min(3, b.flight.length - 1)];
      const deg = (Math.atan2(f.x - b.ball[0], b.ball[1] - f.y) * 180) / Math.PI;
      note.textContent = `已追到球飛行 ${b.flight.length} 格（紫色線）。畫面上的起飛方向${Math.abs(deg) < 3 ? "接近正上方" : (deg > 0 ? "偏右" : "偏左") + ` ${Math.abs(deg).toFixed(0)}°`}；` +
        "這是畫面上的角度，相機沒有正對目標線時會有偏差。";
      b.predict = predictFlight(b);
      if (b.predict) note.textContent += "虛線是依已追到的趨勢往後推的預測，只到球爬升的那一段；完整的落點請看下面的彈道圖。";
    }
  } catch (e) { note.textContent = `彈道分析失敗：${e.message}`; }
}
function show(form, mode) {
  metrics = measure(data, form);
  window.__swing = { metrics };
  exportFile = null; $("export").textContent = "另存慢放影片"; $("exportNote").textContent = "";
  $("mode").textContent = mode;
  const summary = render(form);
  $("ballNote").textContent = "";
  if (SHOW_BALL) loadBall();
  if (SHOW_CLUB) loadClub();
  video.currentTime = data.samples[metrics.idx.top].t;
  $("result").scrollIntoView({ behavior: "smooth" });
  return summary;
}
async function openItem(id) {
  $("error").hidden = true;
  try {
    const item = await (await pcFetch(`/item/${id}`)).json();
    const blob = await (await pcFetch(`/video/${id}`)).blob();
    setVideo(URL.createObjectURL(blob), `${item.meta.created} 的紀錄`, blob);
    fileBlob = null;                                   // this is the PC's copy, not a new upload
    await once(video, "loadedmetadata");
    const saved = item.meta.form || {};
    for (const f of FIELDS) if (!f.startsWith("pc") && saved[f] !== undefined) $(f).value = saved[f];
    syncLoft();
    data = item; currentId = id;
    show(formData(), `歷史紀錄（${item.meta.created}）`);
  } catch (e) {
    $("error").textContent = `打不開這筆紀錄：${e.message}`; $("error").hidden = false;
  }
}
$("historyList").addEventListener("click", (e) => { const b = e.target.closest("[data-id]"); if (b) openItem(b.dataset.id); });
$("redo").addEventListener("click", async () => {
  if (!currentId) return;
  $("redo").disabled = true; $("redo").textContent = "分析中…";
  try {
    data = await (await pcFetch(`/reanalyze/${currentId}`, { method: "POST" })).json();
    const form = formData();
    await saveMeta(form, show(form, `已重新分析（${data.samples.length} 格，${data.seconds} 秒）`));
    loadHistory();
  } catch (e) { $("error").textContent = `重新分析失敗：${e.message}`; $("error").hidden = false; }
  $("redo").disabled = false; $("redo").textContent = "重新分析";
});
$("del").addEventListener("click", async () => {
  if (!currentId || !confirm("要從電腦上刪除這筆紀錄和影片嗎？刪除後無法復原。")) return;
  try { await pcFetch(`/item/${currentId}`, { method: "DELETE" }); currentId = null; $("result").hidden = true; loadHistory(); }
  catch (e) { $("error").textContent = `刪除失敗：${e.message}`; $("error").hidden = false; }
});
$("pcUrl").addEventListener("change", loadHistory);
$("pcKey").addEventListener("change", loadHistory);
loadHistory();

// skeleton overlay following the video
const cv = $("overlay"), ctx = cv.getContext("2d");
function drawOverlay() {
  requestAnimationFrame(drawOverlay);
  if (!data || $("result").hidden) return;
  if (cv.width !== data.W) { cv.width = data.W; cv.height = data.H; }
  ctx.clearRect(0, 0, cv.width, cv.height);
  const t = video.currentTime, S = data.samples;
  if (segEnd && t >= segEnd) { video.pause(); segEnd = 0; }
  let lo = 0, hi = S.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (S[m].t <= t) lo = m; else hi = m; }
  const s = Math.abs(S[lo].t - t) <= Math.abs(S[hi].t - t) ? S[lo] : S[hi];
  const u = data.W / 720;
  const club = data.club;
  if (club && club.found) {
    const topT = S[metrics.idx.top].t, P = club.pts;
    ctx.lineJoin = "round"; ctx.lineCap = "round";
    let run = [], runSeg = 0, runDown = false;
    const flush = () => {
      if (run.length > 1) {
        for (const [w, col] of [[9 * u, "#000"], [5 * u, runDown ? "#ff4646" : "#ffe600"]]) {
          ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath(); ctx.moveTo(run[0].x, run[0].y);
          for (const q of run) ctx.lineTo(q.x, q.y);
          ctx.stroke();
        }
      }
    };
    for (const q of P) {
      if (q.t > t + 0.02) break;
      const down = q.t > topT;
      if (!q.c || q.c !== runSeg || down !== runDown) { flush(); run = down !== runDown && q.c === runSeg && run.length ? [run[run.length - 1]] : []; runSeg = q.c; runDown = down; }
      if (q.c) run.push(q);
    }
    flush();
    if (P.length && t >= P[0].t && t <= P[P.length - 1].t) {
      let near = P[0];
      for (const q of P) if (Math.abs(q.t - t) < Math.abs(near.t - t)) near = q;
      if (near.c) { ctx.fillStyle = "#fff"; ctx.strokeStyle = "#000"; ctx.lineWidth = 2 * u; ctx.beginPath(); ctx.arc(near.x, near.y, 9 * u, 0, 7); ctx.fill(); ctx.stroke(); }
    }
  }
  const b = SHOW_BALL && data.ball;
  if (b && b.found) {
    ctx.strokeStyle = "#ff5aff"; ctx.lineWidth = 4 * u; ctx.lineJoin = "round";
    if (t <= b.lostT + 0.02) { ctx.beginPath(); ctx.arc(b.ball[0], b.ball[1], 16 * u, 0, 7); ctx.stroke(); }
    const seen = b.flight.filter((f) => f.t <= t + 0.02);
    if (seen.length) {
      ctx.beginPath(); ctx.moveTo(b.ball[0], b.ball[1]);
      for (const f of seen) ctx.lineTo(f.x, f.y);
      ctx.stroke();
      const last = seen[seen.length - 1];
      ctx.beginPath(); ctx.arc(last.x, last.y, 12 * u, 0, 7); ctx.stroke();
      const pr = b.predict;
      if (pr && seen.length === b.flight.length && t > last.t) {     // dashed: where the trend says it goes next
        ctx.setLineDash([14 * u, 12 * u]); ctx.lineWidth = 3 * u;
        ctx.beginPath(); ctx.moveTo(last.x, last.y);
        for (let q = last.t + 0.03; q <= Math.min(t, last.t + pr.span); q += 0.03) ctx.lineTo(...pr.at(q));
        ctx.stroke(); ctx.setLineDash([]);
      }
    }
  }
  if (Math.abs(s.t - t) > 0.25) return;
  ctx.lineCap = "round";
  for (const [a, b] of BONES) {
    ctx.strokeStyle = a[0] !== b[0] ? "#fff" : a[0] === "l" ? "#00c8ff" : "#ff8c00";
    ctx.lineWidth = 5 * u;
    ctx.beginPath(); ctx.moveTo(...s.p[a]); ctx.lineTo(...s.p[b]); ctx.stroke();
  }
  const sh = mid(s.p.ls, s.p.rs), hp = mid(s.p.lh, s.p.rh);
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 3 * u;
  ctx.beginPath(); ctx.moveTo(...sh); ctx.lineTo(...hp); ctx.stroke();
  for (const k in s.p) {
    ctx.fillStyle = k === "nose" ? "#ffe600" : k[0] === "l" ? "#00c8ff" : "#ff8c00";
    ctx.strokeStyle = "#000"; ctx.lineWidth = 2 * u;
    ctx.beginPath(); ctx.arc(s.p[k][0], s.p[k][1], 7 * u, 0, 7); ctx.fill(); ctx.stroke();
  }
}
requestAnimationFrame(drawOverlay);

document.querySelectorAll("[data-key]").forEach((b) => b.addEventListener("click", () => {
  video.pause(); segEnd = 0;
  video.currentTime = data.samples[metrics.idx[b.dataset.key]].t;
}));
// play only the swing: from just before the takeaway to a bit after impact (no walking in and out)
function playSwing(rate) {
  const S = data.samples, end = S[S.length - 1].t;
  video.playbackRate = rate;
  const k = metrics.speed || 1;                              // slow motion: the same real-life margins take k times longer
  video.currentTime = Math.max(0, S[metrics.idx.address].t - 0.7 * k);
  segEnd = Math.min(end, S[metrics.idx.impact].t + 1.6 * k);
  video.play();
}
video.addEventListener("timeupdate", () => { if (segEnd && video.currentTime >= segEnd) { video.pause(); segEnd = 0; } });
$("play").addEventListener("click", () => playSwing(1));
$("slow").addEventListener("click", () => playSwing(0.25));

// slow-motion video with skeleton, club path and the numbers, made on the PC. iPhone only lets a page hand over
// a file right after a tap, so making it and saving it are two taps on the same button.
let exportFile = null;
$("export").addEventListener("click", async () => {
  const btn = $("export"), note = $("exportNote");
  if (exportFile) {
    try {
      if (navigator.canShare && navigator.canShare({ files: [exportFile] })) { await navigator.share({ files: [exportFile] }); return; }
    } catch (e) { if (e.name === "AbortError") return; }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(exportFile); a.download = exportFile.name; a.click();
    return;
  }
  if (!currentId) return;
  const form = formData(), S = data.samples, ix = metrics.idx;
  btn.disabled = true; note.textContent = "電腦製作影片中，大約 10–30 秒…";
  try {
    const clubName = (CLUBS.find((c) => c[0] === form.club) || [])[1] || "";
    const r = await pcFetch(`/render/${currentId}`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ take: S[ix.address].t, top: S[ix.top].t, impact: S[ix.impact].t, speed: metrics.speed || 1, club: SHOW_CLUB,
        title: `${clubName} · ${form.view === "face" ? "正面" : "後方"}視角`,
        rows: buildRows(metrics, form).slice(0, 12).map((x) => ({ name: x.name, you: x.you, c: x.c })) }) });
    exportFile = new File([await r.blob()], `swing_${currentId.slice(0, 6)}.mp4`, { type: "video/mp4" });
    btn.textContent = "儲存／分享影片";
    note.textContent = `影片做好了（${(exportFile.size / 1e6).toFixed(1)} MB）。再按一次按鈕，選「儲存影片」就會進相簿。`;
  } catch (e) { note.textContent = `影片製作失敗：${e.message}`; }
  btn.disabled = false;
});
// ---------------------------------------------------------------- run
// several videos: one after another on the PC, each saved to the history. The GST-8 numbers on the form belong
// to one shot, so they are left out here.
async function runBatch() {
  const files = queue, form = { ...formData(), gstHead: "", gstBall: "", gstDist: "", gstMeet: "" };
  $("error").hidden = true;
  if (!pcBase()) { $("error").textContent = "一次分析多支影片需要電腦分析，請先填「電腦分析」的網址和金鑰。"; $("error").hidden = false; return; }
  $("progress").hidden = false; $("go").disabled = true;
  const failed = [];
  let done = 0;
  for (let i = 0; i < files.length; i++) {
    batchTag = `第 ${i + 1}/${files.length} 支：`;
    let got = null;
    try {
      setVideo(URL.createObjectURL(files[i]), files[i].name, files[i]);
      $("go").disabled = true;
      got = data = await analyzeOnPc();
      currentId = data.id || null;
      const mode = (data.cached ? "之前分析過，讀取電腦上的紀錄" : `由電腦分析（${data.samples.length} 格）`) + `，批次第 ${i + 1}/${files.length} 支`;
      const kept = data.cached && data.meta && data.meta.form && data.meta.summary;   // keep notes it already has
      const summary = show(kept ? data.meta.form : form, mode);
      if (!kept) await saveMeta(form, summary);
      done++;
    } catch (e) {
      console.warn("batch item failed", files[i].name, e);
      if (got && got.id && !got.cached) pcFetch(`/item/${got.id}`, { method: "DELETE" }).catch(() => {});   // no swing in it: do not keep
      failed.push(`${files[i].name}（${e.message || e}）`);
      if (/連不上電腦|金鑰/.test(e.message || "")) break;          // no point trying the rest
    }
  }
  batchTag = ""; queue = [];
  $("progress").hidden = true; $("go").disabled = false;
  $("fileName").textContent = `批次完成：${done} 支成功` + (failed.length ? `，${files.length - done} 支沒完成。` : "，都在下面的歷史紀錄裡。");
  if (failed.length) { $("error").textContent = "沒完成的影片：" + failed.join("；"); $("error").hidden = false; }
  loadHistory();
}
$("go").addEventListener("click", async () => {
  if (currentId && !fileBlob) { $("redo").click(); return; }     // a swing opened from history
  if (queue.length) { runBatch(); return; }
  const form = formData();
  $("error").hidden = true; $("progress").hidden = false; $("go").disabled = true;
  try {
    let mode = "在這支手機上分析（沒有存入歷史紀錄）";
    currentId = null;
    if (pcBase()) {
      try {
        data = await analyzeOnPc();
        currentId = data.id || null;
        mode = data.cached ? "這支影片之前分析過，直接讀取電腦上的紀錄"
          : `由電腦分析（${data.samples.length} 格，${data.seconds} 秒）`;
      } catch (e) {
        console.warn("PC analysis failed, falling back", e);
        mode = `電腦分析失敗（${e.message}），已改用手機分析`;
        data = await analyzeVideo();
      }
    } else data = await analyzeVideo();
    await saveMeta(form, show(form, mode));
    loadHistory();
  } catch (e) {
    console.error(e);
    $("error").textContent = e.message || String(e);
    $("error").hidden = false;
  } finally {
    $("progress").hidden = true; $("go").disabled = false;
  }
});
