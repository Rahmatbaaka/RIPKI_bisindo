export const RAW_DIM = 126;
export const FEATURE_DIM = 252;
export const MAX_GAP_MS = 250;

export function resampleByTime(frames, t0, t1, steps) {
  const out = [];
  let j = 0;
  for (let k = 0; k < steps; k++) {
    const tk = steps > 1 ? t0 + ((t1 - t0) * k) / (steps - 1) : t1;
    while (j + 1 < frames.length && Math.abs(frames[j + 1].t - tk) <= Math.abs(frames[j].t - tk)) {
      j++;
    }
    const f = frames[j];
    out.push(f && Math.abs(f.t - tk) <= MAX_GAP_MS ? f.raw : new Float32Array(RAW_DIM));
  }
  return out;
}

export function handsPresent(steps) {
  return steps.reduce((n, r) => n + (r.some((v) => v !== 0) ? 1 : 0), 0);
}

export function extract252Features(steps) {
  const T = steps.length;
  const pos = new Float32Array(T * RAW_DIM);

  for (let t = 0; t < T; t++) {
    const raw = steps[t];
    const baseT = t * RAW_DIM;

    for (let h = 0; h < 2; h++) {
      const o = h * 63;
      let any = false;
      for (let i = 0; i < 63; i++) {
        if (raw[o + i] !== 0) {
          any = true;
          break;
        }
      }
      if (!any) continue;

      const wx = raw[o];
      const wy = raw[o + 1];
      const wz = raw[o + 2];

      const cx9 = raw[o + 9 * 3] - wx;
      const cy9 = raw[o + 9 * 3 + 1] - wy;
      const cz9 = raw[o + 9 * 3 + 2] - wz;
      const palmScale = Math.hypot(cx9, cy9, cz9);
      const invScale = palmScale > 1e-6 ? 1.0 / palmScale : 1.0;

      for (let j = 0; j < 21; j++) {
        const srcIdx = o + j * 3;
        const dstIdx = baseT + srcIdx;
        pos[dstIdx] = (raw[srcIdx] - wx) * invScale;
        pos[dstIdx + 1] = (raw[srcIdx + 1] - wy) * invScale;
        pos[dstIdx + 2] = (raw[srcIdx + 2] - wz) * invScale;
      }
    }
  }

  const out = new Float32Array(T * FEATURE_DIM);
  for (let t = 0; t < T; t++) {
    const posOffset = t * RAW_DIM;
    const outOffset = t * FEATURE_DIM;
    out.set(pos.subarray(posOffset, posOffset + RAW_DIM), outOffset);

    if (t > 0) {
      const prevOffset = (t - 1) * RAW_DIM;
      const velOffset = outOffset + RAW_DIM;
      for (let d = 0; d < RAW_DIM; d++) {
        out[velOffset + d] = pos[posOffset + d] - pos[prevOffset + d];
      }
    }
  }

  return out;
}