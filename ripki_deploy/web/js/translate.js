import { createCamera, createLandmarker, runLoop, drawRaw, brightness, cameraError } from "./camera.js";
import { resampleByTime, handsPresent, extract252Features, FEATURE_DIM } from "./core.js";

const $ = (id) => document.getElementById(id);
const video = $("video"), canvas = $("overlay"), ctx = canvas.getContext("2d"), stage = $("stage");
const cam = createCamera(video);

const CONFIRM_NEED = 3;
const INFER_INTERVAL_MS = 250;
const COOLDOWN_MS = 2000; 
const DEFAULT_THRESHOLD = 0.70;

const S = {
  running: false,
  hand: false,
  dark: false,
  modelStatus: "memuat",
  mode: "kata",
  tokens: [],
};

const MODELS = {
  kata: { model: null, steps: 45, threshold: DEFAULT_THRESHOLD, labels: [] },
  huruf: { model: null, steps: 20, threshold: DEFAULT_THRESHOLD, labels: [] },
  angka: { model: null, steps: 20, threshold: DEFAULT_THRESHOLD, labels: [] },
};

let landmarker = null, stopLoop = null, buf = [], aspect = 4 / 3;
let lastHandTs = 0, lastInfer = 0, inFlight = false;
let cand = null, count = 0, cooldownUntil = 0;
let display = {};

const store = {
  get(k, d) { try { return localStorage.getItem(k) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* abaikan */ } },
};

// ---------- status visual ----------
function refresh(err) {
  let state = "idle", msg = "Kamera mati. Tekan Mulai kamera.";
  if (err) { state = "error"; msg = err; }
  else if (S.running) {
    if (S.dark) { state = "searching"; msg = "Cahaya kurang. Pindah ke tempat yang lebih terang."; }
    else if (!S.hand) { state = "searching"; msg = "Tangan belum terlihat. Angkat tangan ke dalam bingkai."; }
    else { state = "tracking"; msg = "Tangan terlihat (" + S.mode.toUpperCase() + ")."; }
  }
  stage.dataset.state = state;
  $("stageMsg").textContent = msg;
  $("chipCam").textContent = "Kamera: " + (S.running ? "menyala" : "mati");
  $("chipHand").textContent = "Tangan: " + (S.running ? (S.hand ? "terlihat" : "belum terlihat") : "-");
  $("chipModel").textContent = "Model: " + S.modelStatus;
  $("start").hidden = S.running;
  $("stop").hidden = !S.running;
}

function setConfirm(text, n, need = CONFIRM_NEED) {
  $("detected").textContent = text;
  document.querySelectorAll("#pips i").forEach((p, i) => p.classList.toggle("on", i < n));
  $("pips").setAttribute("aria-valuenow", n);
  $("pips").setAttribute("aria-valuemax", need);
}

function setMode(newMode) {
  if (!MODELS[newMode]) return;
  S.mode = newMode;
  cand = null;
  count = 0;
  buf = [];
  document.querySelectorAll("[data-mode]").forEach((btn) => {
    const active = btn.dataset.mode === newMode;
    btn.classList.toggle("primary", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  if (performance.now() >= cooldownUntil) {
    setConfirm("Terdeteksi (" + newMode + "): -", 0);
  }
  refresh();
}

document.querySelectorAll("[data-mode]").forEach((btn) => {
  btn.addEventListener("click", () => setMode(btn.dataset.mode));
});

async function runInference(model, xInput) {
  try {
    return model.execute(xInput);
  } catch (e) {
    if (String(e.message || e).includes("executeAsync")) {
      return await model.executeAsync(xInput);
    }
    throw e;
  }
}

// ---------- pemuatan 3 model TensorFlow.js di browser ----------
async function loadModels() {
  S.modelStatus = "memuat";
  $("retry").hidden = true;
  $("modelNote").hidden = true;
  refresh();

  try {
    if (!window.tf) throw new Error("Library TensorFlow.js gagal dimuat. Periksa koneksi internet.");

    for (const mode of Object.keys(MODELS)) {
      const metaResp = await fetch(`models/${mode}/metadata.json`);
      if (!metaResp.ok) throw new Error(`Metadata ${mode} tidak ditemukan (HTTP ${metaResp.status})`);
      const meta = await metaResp.json();

      const steps = Array.isArray(meta.input_shape) ? Number(meta.input_shape[0]) : (mode === "kata" ? 45 : 20);
      const labels = meta.class_names || meta.classes || meta.labels || [];
      const threshold = Number(meta.confidence_threshold || DEFAULT_THRESHOLD);

      const model = await window.tf.loadGraphModel(`models/${mode}/model.json`);

      const dummy = window.tf.zeros([1, steps, FEATURE_DIM]);
      const warmOut = await runInference(model, dummy);
      dummy.dispose();
      if (Array.isArray(warmOut)) warmOut.forEach((t) => t.dispose());
      else warmOut.dispose();

      MODELS[mode] = { model, steps, threshold, labels };
    }

    S.modelStatus = "siap (3 model)";
    refresh();
  } catch (e) {
    console.error("Gagal memuat model TF.js:", e);
    S.modelStatus = "gagal";
    $("modelNote").textContent = "Gagal memuat model AI: " + (e.message || e);
    $("modelNote").hidden = false;
    $("retry").hidden = false;
    refresh();
  }
}

// ---------- kamera ----------
async function start() {
  $("stageMsg").textContent = "Memulai kamera…";
  try {
    if (!landmarker) landmarker = await createLandmarker();
    await cam.start();
    aspect = video.videoWidth / video.videoHeight;
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    stage.style.setProperty("--ar", aspect);
    buf = [];
    S.running = true;
    S.hand = false;
    lastHandTs = 0;
    cooldownUntil = 0;
    stopLoop = runLoop(video, landmarker, onFrame, () => $("mirror").checked);
    refresh();
  } catch (e) {
    cam.stop();
    S.running = false;
    refresh(cameraError(e));
  }
}

function stop() {
  if (stopLoop) stopLoop();
  cam.stop();
  S.running = false;
  S.hand = false;
  buf = [];
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  cand = null;
  count = 0;
  cooldownUntil = 0;
  setConfirm("Terdeteksi: -", 0);
  refresh();
}

setInterval(() => {
  if (!S.running) return;
  const dark = brightness(video, $("probe")) < 50;
  if (dark !== S.dark) { S.dark = dark; refresh(); }
}, 1000);

// ---------- loop per frame ----------
function onFrame(ts, raw, mirrored = false) {
  drawRaw(ctx, raw, canvas.width, canvas.height, mirrored);
  const has = raw.some((v) => v !== 0);
  if (has) lastHandTs = ts;
  const hand = ts - lastHandTs < 600;
  if (hand !== S.hand) { S.hand = hand; refresh(); }

  if (ts < cooldownUntil) {
    const sisa = ((cooldownUntil - ts) / 1000).toFixed(1);
    setConfirm("Jeda " + sisa + " dtk — siapkan isyarat berikutnya…", 0);
    return;
  }

  buf.push({ t: ts, raw });
  while (buf.length && buf[0].t < ts - 2200) buf.shift();

  if (!S.hand) {
    if (cand !== null || count > 0) {
      cand = null;
      count = 0;
      setConfirm("Terdeteksi (" + S.mode + "): -", 0);
    }
    return;
  }

  const modeCfg = MODELS[S.mode];
  if (!modeCfg || !modeCfg.model) return;

  const steps = modeCfg.steps;
  const windowMs = (steps / 30) * 1000;

  if (inFlight || ts - lastInfer < INFER_INTERVAL_MS || buf.length < 5) return;
  if (buf[buf.length - 1].t - buf[0].t < windowMs * 0.75) return;

  lastInfer = ts;
  infer(ts, steps, windowMs);
}

async function infer(ts, steps, windowMs) {
  const activeMode = S.mode;
  const cfg = MODELS[activeMode];
  if (!cfg || !cfg.model) return;

  const sampled = resampleByTime(buf, ts - windowMs, ts, steps);
  if (handsPresent(sampled) === 0) return;

  inFlight = true;
  let xInput = null;
  let outTensor = null;

  try {
    const flat252 = extract252Features(sampled);
    xInput = window.tf.tensor3d(flat252, [1, steps, FEATURE_DIM]);
    const rawOut = await runInference(cfg.model, xInput);
    outTensor = Array.isArray(rawOut) ? rawOut[0] : rawOut;
    const probs = await outTensor.data();

    if (activeMode !== S.mode || performance.now() < cooldownUntil) return;

    let bestIdx = 0;
    let bestConf = probs[0] || 0;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > bestConf) {
        bestConf = probs[i];
        bestIdx = i;
      }
    }

    const rawLabel = cfg.labels[bestIdx] || `class_${bestIdx}`;
    const isValid = bestConf >= cfg.threshold;

    if (!isValid) {
      cand = null;
      count = 0;
      const hint = " (" + formatLabel(rawLabel) + " " + Math.round(bestConf * 100) + "%)";
      setConfirm("Membaca (" + activeMode + "): belum yakin" + hint, 0);
      return;
    }

    count = rawLabel === cand ? count + 1 : 1;
    cand = rawLabel;
    const pretty = formatLabel(rawLabel);
    const pct = Math.round(bestConf * 100);

    setConfirm("Memverifikasi: " + pretty + " (" + pct + "%) [" + count + "/" + CONFIRM_NEED + "]", count);

    if (count >= CONFIRM_NEED) {
      addToken(pretty, activeMode);
      cooldownUntil = performance.now() + COOLDOWN_MS;
      cand = null;
      count = 0;
      buf = [];
      setConfirm("Terkunci: " + pretty + " — jeda 2.0 dtk", 0);
    }
  } catch (e) {
    console.error("Gagal menjalankan inferensi TF.js:", e);
  } finally {
    if (xInput) xInput.dispose();
    if (outTensor) outTensor.dispose();
    inFlight = false;
  }
}

function formatLabel(slug) {
  if (display[slug]) return display[slug];
  const clean = String(slug).replace(/^\d+_/, "").replace(/_/g, " ");
  return S.mode === "huruf" ? clean.toUpperCase() : clean;
}

function addToken(labelText, type) {
  S.tokens.push({ text: labelText, type });
  renderTranscript();
  if ($("beep").checked) beep();
  $("transcriptBox").classList.add("flash");
  setTimeout(() => $("transcriptBox").classList.remove("flash"), 400);
}

function buildText() {
  let out = "";
  for (let i = 0; i < S.tokens.length; i++) {
    const cur = S.tokens[i];
    if (cur.type === "space") {
      if (!out.endsWith(" ")) out += " ";
      continue;
    }
    if (i === 0) {
      out += cur.text;
      continue;
    }
    const prev = S.tokens[i - 1];
    const bothChar = (prev.type === "huruf" || prev.type === "angka") && (cur.type === "huruf" || cur.type === "angka");
    if (prev.type === "space" || bothChar) {
      out += cur.text;
    } else {
      out += " " + cur.text;
    }
  }
  return out;
}

function renderTranscript() {
  const fullText = buildText();
  $("transcript").textContent = fullText;
  $("transcriptBox").dataset.empty = S.tokens.length ? "no" : "yes";
  $("big-text").textContent = fullText;
  const empty = !S.tokens.length;
  for (const id of ["space", "undo", "clear", "copy", "speak", "bigOpen"]) {
    $(id).disabled = empty;
  }
}

function beep() {
  const a = new AudioContext(), o = a.createOscillator();
  o.frequency.value = 660; o.connect(a.destination); o.start(); o.stop(a.currentTime + 0.12);
}

$("space").onclick = () => addToken(" ", "space");
$("undo").onclick = () => { S.tokens.pop(); renderTranscript(); };
$("clear").onclick = () => { S.tokens = []; renderTranscript(); };
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText(buildText()); $("copyNote").textContent = "Tersalin."; }
  catch { $("copyNote").textContent = "Gagal menyalin. Blok teks lalu salin manual."; }
  setTimeout(() => ($("copyNote").textContent = ""), 2000);
};
if (!("speechSynthesis" in window)) { $("speak").hidden = true; }
$("speak").onclick = () => {
  const u = new SpeechSynthesisUtterance(buildText()); u.lang = "id-ID";
  speechSynthesis.cancel(); speechSynthesis.speak(u);
};

// ---------- teks besar dan ukuran teks ----------
const big = $("big");
$("bigOpen").onclick = () => { big.hidden = false; $("bigClose").focus(); };
$("bigClose").onclick = () => { big.hidden = true; $("bigOpen").focus(); };
addEventListener("keydown", (e) => { if (e.key === "Escape" && !big.hidden) $("bigClose").click(); });
const size = $("textSize");
size.value = store.get("ripki.textSize", "2");
const applySize = () => {
  document.documentElement.style.setProperty("--out-size", size.value + "rem");
  store.set("ripki.textSize", size.value);
};
size.oninput = applySize;
applySize();

// ---------- tombol ----------
$("start").onclick = start;
$("stop").onclick = stop;
$("retry").onclick = loadModels;
$("mirror").onchange = (e) => {
  stage.classList.toggle("mirror", e.target.checked);
  buf = [];
  cand = null;
  count = 0;
};
stage.classList.toggle("mirror", $("mirror").checked);

// ---------- panduan kosakata ----------
async function loadGuide() {
  try {
    const v = await (await fetch("vocab.json")).json();
    const ul = $("wordList");
    for (const w of v.words.filter((x) => x.active)) {
      display[w.slug] = display[w.slug] || w.label;
      const li = document.createElement("li");
      li.innerHTML = '<strong></strong><span class="badge"></span><div class="media"></div>';
      li.querySelector("strong").textContent = w.label;
      li.querySelector(".badge").textContent = w.verified ? "Sudah diverifikasi penutur BISINDO" : "Kosakata aktif";
      const media = li.querySelector(".media");
      const src = "contoh/" + w.slug + ".mp4";
      const ok = await fetch(src, { method: "HEAD" }).then((r) => r.ok).catch(() => false);
      if (ok) {
        media.innerHTML = '<video controls loop muted playsinline preload="none"></video>';
        media.firstChild.src = src;
      } else {
        media.textContent = "Contoh isyarat belum tersedia.";
      }
      ul.append(li);
    }
  } catch {
  }
}

setMode("kata");
renderTranscript();
refresh();
loadModels();
loadGuide();