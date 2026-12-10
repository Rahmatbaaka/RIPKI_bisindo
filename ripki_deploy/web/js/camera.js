// Kamera + MediaPipe HandLandmarker (tasks-vision, di-host sendiri) + gambar skeleton.
import { FilesetResolver, HandLandmarker } from "../vendor/mediapipe/vision_bundle.mjs";
import { RAW_DIM } from "./core.js";

const asset = (p) => new URL(p, import.meta.url).href;

export function cameraError(e) {
  if (!window.isSecureContext)
    return "Kamera hanya bisa dipakai lewat HTTPS atau localhost.";
  const m = {
    NotAllowedError: "Izin kamera ditolak. Klik ikon kamera atau gembok di bilah alamat, pilih Izinkan, lalu muat ulang halaman.",
    NotFoundError: "Kamera tidak ditemukan. Sambungkan kamera lalu coba lagi.",
    NotReadableError: "Kamera sedang dipakai aplikasi lain. Tutup aplikasi itu, lalu coba lagi.",
    OverconstrainedError: "Kamera tidak mendukung pengaturan yang diminta.",
  };
  if (e && e.message === "model-tangan-hilang")
    return "Berkas hand_landmarker.task belum ada. Jalankan: python scripts/setup_assets.py";
  return m[e && e.name] || "Kamera atau pendeteksi tangan gagal dimulai (" + ((e && e.message) || e) + ").";
}

export function createCamera(video) {
  let stream = null;
  return {
    get active() { return !!stream; },
    async start(facing = "user") {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: facing, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      video.srcObject = stream;
      await video.play();
    },
    stop() { 
      if (stream) stream.getTracks().forEach((t) => t.stop());
      stream = null;
      video.pause();
      video.srcObject = null;
    },
  };
}

export async function createLandmarker() {
  const url = asset("../vendor/mediapipe/hand_landmarker.task");
  const head = await fetch(url, { method: "HEAD" });
  if (!head.ok) throw new Error("model-tangan-hilang");
  const fileset = await FilesetResolver.forVisionTasks(asset("../vendor/mediapipe/wasm"));
  const opts = (delegate) => ({ baseOptions: { modelAssetPath: url, delegate }, runningMode: "VIDEO", numHands: 2 });
  try { return await HandLandmarker.createFromOptions(fileset, opts("GPU")); }
  catch { return await HandLandmarker.createFromOptions(fileset, opts("CPU")); }
}

export function resultToRaw(res) {
  const raw = new Float32Array(RAW_DIM), best = [-1, -1];
  const hd = res.handedness ?? res.handednesses ?? [];
  res.landmarks.forEach((lm, i) => {
    const cat = hd[i] && hd[i][0];
    if (!cat) return;
    const slot = cat.categoryName === "Left" ? 0 : 1;
    if (cat.score <= best[slot]) return;
    best[slot] = cat.score;
    for (let j = 0; j < 21; j++) {
      const o = slot * 63 + j * 3;
      raw[o] = lm[j].x; raw[o + 1] = lm[j].y; raw[o + 2] = lm[j].z;
    }
  });
  return raw;
}

export function runLoop(video, landmarker, onFrame, isMirrored = () => true) {
  let alive = true, lastTime = -1, lastTs = 0;
  const workCanvas = document.createElement("canvas");
  const workCtx = workCanvas.getContext("2d");

  const schedule = () => (video.requestVideoFrameCallback ? video.requestVideoFrameCallback(step) : requestAnimationFrame(step));
  function step() {
    if (!alive) return;
    if (video.readyState >= 2 && video.currentTime !== lastTime) {
      lastTime = video.currentTime;
      let ts = performance.now();
      if (ts <= lastTs) ts = lastTs + 1;
      lastTs = ts;

      const mirrored = typeof isMirrored === "function" ? isMirrored() : !!isMirrored;
      let source = video;

      if (mirrored && video.videoWidth > 0 && video.videoHeight > 0) {
        if (workCanvas.width !== video.videoWidth || workCanvas.height !== video.videoHeight) {
          workCanvas.width = video.videoWidth;
          workCanvas.height = video.videoHeight;
        }
        workCtx.save();
        workCtx.translate(workCanvas.width, 0);
        workCtx.scale(-1, 1);
        workCtx.drawImage(video, 0, 0, workCanvas.width, workCanvas.height);
        workCtx.restore();
        source = workCanvas;
      }

      try {
        onFrame(ts, resultToRaw(landmarker.detectForVideo(source, ts)), mirrored);
      } catch (e) {
        console.error(e);
      }
    }
    schedule();
  }
  schedule();
  return () => { alive = false; };
}

const COLORS = ["#ffc93c", "#5eead4"];
export function drawRaw(ctx, raw, w, h, mirrored = false) {
  ctx.clearRect(0, 0, w, h);
  ctx.lineWidth = Math.max(2, w / 220);
  const mapX = (x) => (mirrored ? 1 - x : x) * w;

  for (let s = 0; s < 2; s++) {
    const o = s * 63;
    let any = false;
    for (let i = 0; i < 63; i++) if (raw[o + i] !== 0) { any = true; break; }
    if (!any) continue;
    ctx.strokeStyle = ctx.fillStyle = COLORS[s];
    for (const { start, end } of HandLandmarker.HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(mapX(raw[o + start * 3]), raw[o + start * 3 + 1] * h);
      ctx.lineTo(mapX(raw[o + end * 3]), raw[o + end * 3 + 1] * h);
      ctx.stroke();
    }
    for (let j = 0; j < 21; j++) {
      ctx.beginPath();
      ctx.arc(mapX(raw[o + j * 3]), raw[o + j * 3 + 1] * h, ctx.lineWidth * 1.4, 0, 7);
      ctx.fill();
    }
  }
}

export function brightness(video, cv) {
  cv.width = 16; cv.height = 12;
  const c = cv.getContext("2d", { willReadFrequently: true });
  c.drawImage(video, 0, 0, 16, 12);
  const d = c.getImageData(0, 0, 16, 12).data;
  let s = 0;
  for (let i = 0; i < d.length; i += 4) s += 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2];
  return s / (d.length / 4);
}