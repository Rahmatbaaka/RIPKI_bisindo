// Uji paritas ekstraksi 252 fitur antara Python (scripts/features.py) dan JS (core.js).
import fs from "node:fs";
import { extract252Features, FEATURE_DIM } from "../ripki_deploy/web/js/core.js";

const cases = JSON.parse(
  fs.readFileSync(new URL("./parity_fixture.json", import.meta.url), "utf8")
);

let failed = 0;
cases.forEach((c, idx) => {
  const got = extract252Features(c.raw.map((r) => Float32Array.from(r)));
  const want = c.features.flat();
  const expectedLen = c.steps * FEATURE_DIM;
  let maxDiff = 0;
  for (let i = 0; i < want.length; i++) {
    const diff = Math.abs(want[i] - got[i]);
    if (diff > maxDiff) maxDiff = diff;
  }
  const ok = got.length === expectedLen && got.length === want.length && maxDiff < 1e-4;
  console.log(`${ok ? "OK   " : "GAGAL"} kasus ${idx} (T=${c.steps}): len=${got.length}, maxDiff=${maxDiff.toExponential(2)}`);
  if (!ok) failed++;
});

process.exit(failed > 0 ? 1 : 0);
