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
const FIELDS = ["view", "hand", "club", "loft", "height", "player", "gstHead", "gstBall", "gstDist", "gstMeet", "pcUrl", "pcKey"];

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
let fileUrl = null, fileBlob = null;
function setVideo(url, name, blob = null) {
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
    const f = e.target.files[0];
    if (f) setVideo(URL.createObjectURL(f), f.name, f);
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
  $("progText").textContent = text;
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
async function analyzeOnPc() {
  progress(0, "連線到電腦…");
  try { await pcHealth(); } catch (e) { throw new Error(e.message === "Failed to fetch" ? "連不上電腦" : e.message); }
  const blob = fileBlob || await (await fetch(video.currentSrc)).blob();
  if (video.readyState < 1) await once(video, "loadedmetadata");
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
function measure({ samples: S }, form) {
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
  const headUp = (i) => (-(rel(S[i]) - nose0) / bodyPx) * 100;    // % of height, + = up
  return {
    idx: { address: Math.max(0, take - 1), top, impact }, bodyPx,
    spineAddr: spine0, spineTop: spineTilt(S[top].p), spineImpact: spineTilt(S[impact].p),
    trailKneeAddr: kneeFlex(addrP, trail), trailKneeTop: kneeFlex(S[top].p, trail),
    leadKneeAddr: kneeFlex(addrP, lead), leadKneeImpact: kneeFlex(S[impact].p, lead),
    headTop: headUp(top), headImpact: headUp(impact),
    shoulderTurn: turn("ls", "rs"), hipTurn: turn("lh", "rh"),
    backswing: bs, downswing: ds, tempo: bs / ds,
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

// ---------------------------------------------------------------- render
let data = null, metrics = null;
function render(form) {
  const rows = buildRows(metrics, form);
  const cnt = { g: 0, y: 0, r: 0 };
  rows.forEach((r) => cnt[r.c]++);
  $("score").innerHTML = `<div class="pill g"><b>${cnt.g}</b><span>達標</span></div><div class="pill y"><b>${cnt.y}</b><span>接近</span></div><div class="pill r"><b>${cnt.r}</b><span>待改善</span></div>`;
  $("table").innerHTML = `<tr><th>項目</th><th class="num">你</th><th class="num">職業</th></tr>` +
    rows.map((r) => `<tr><td><span class="dot ${r.c}"></span>${r.name}</td><td class="num">${r.you}</td><td class="num">${r.pro}</td></tr>`).join("");
  $("tableNote").textContent = form.height ? "" : "沒有填身高，頭部移動以身高的百分比表示。";
  const strong = rows.filter((r) => r.c === "g" && GOOD[r.id]).slice(0, 2);
  $("strong").innerHTML = strong.length ? strong.map((r) => `<li>${GOOD[r.id]}</li>`).join("") : "<li>這次沒有達標的項目，先專心修下面那一件事。</li>";
  const bad = FIX_ORDER.map((id) => rows.find((r) => r.id === id)).filter(Boolean);
  const pick = bad.find((r) => r.c === "r") || bad.find((r) => r.c === "y");
  if (pick) {
    const [title, why, drills] = FIX[pick.id](metrics);
    $("fix").innerHTML = `<b>${title}</b><p>${why}</p><p class="hint">下週練習</p><ol>${drills.map((d) => `<li>${d}</li>`).join("")}</ol>`;
  } else $("fix").innerHTML = "<p>所有項目都達標，維持現在的練習。</p>";

  const g = [["桿頭速度", form.gstHead, "m/s"], ["球速", form.gstBall, "m/s"], ["推定飛行距離", form.gstDist, "yd"], ["擊球效率", form.gstMeet, ""]].filter((x) => x[1]);
  $("gstCard").hidden = !g.length;
  $("gstTable").innerHTML = g.map(([n, v, u]) => `<tr><td>${n}</td><td class="num">${v} ${u}</td></tr>`).join("");
  $("result").hidden = false;
}

// skeleton overlay following the video
const cv = $("overlay"), ctx = cv.getContext("2d");
function drawOverlay() {
  requestAnimationFrame(drawOverlay);
  if (!data || $("result").hidden) return;
  if (cv.width !== data.W) { cv.width = data.W; cv.height = data.H; }
  ctx.clearRect(0, 0, cv.width, cv.height);
  const t = video.currentTime, S = data.samples;
  let lo = 0, hi = S.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (S[m].t <= t) lo = m; else hi = m; }
  const s = Math.abs(S[lo].t - t) <= Math.abs(S[hi].t - t) ? S[lo] : S[hi];
  if (Math.abs(s.t - t) > 0.25) return;
  const u = data.W / 720;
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
  video.pause();
  video.currentTime = data.samples[metrics.idx[b.dataset.key]].t;
}));
$("play").addEventListener("click", () => { video.playbackRate = 1; video.currentTime = 0; video.play(); });
$("slow").addEventListener("click", () => {
  video.playbackRate = 0.25;
  video.currentTime = Math.max(0, data.samples[metrics.idx.address].t - 0.3);
  video.play();
});

// ---------------------------------------------------------------- run
$("go").addEventListener("click", async () => {
  const form = formData();
  $("error").hidden = true; $("progress").hidden = false; $("go").disabled = true;
  try {
    let mode = "在這支手機上分析";
    if (pcBase()) {
      try {
        data = await analyzeOnPc();
        mode = `由電腦分析（${data.samples.length} 格，${data.seconds} 秒）`;
      } catch (e) {
        console.warn("PC analysis failed, falling back", e);
        mode = `電腦分析失敗（${e.message}），已改用手機分析`;
        data = await analyzeVideo();
      }
    } else data = await analyzeVideo();
    $("mode").textContent = mode;
    window.__data = data;
    metrics = measure(data, form);
    window.__swing = { metrics, frames: Object.fromEntries(Object.entries(metrics.idx).map(([k, i]) => [k, data.samples[i].t])) };
    render(form);
    video.currentTime = data.samples[metrics.idx.top].t;
    $("result").scrollIntoView({ behavior: "smooth" });
  } catch (e) {
    console.error(e);
    $("error").textContent = e.message || String(e);
    $("error").hidden = false;
  } finally {
    $("progress").hidden = true; $("go").disabled = false;
  }
});
