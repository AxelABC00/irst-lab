/* IRST-Lab — image processing core.
 * All maps are Float32Array of length W*H, row-major, values ~[0,1].
 */
"use strict";

// ---------------------------------------------------------------- utilities

function integralImage(img, W, H) {
  // (W+1)x(H+1) summed-area table, Float64 to avoid precision loss
  const S = new Float64Array((W + 1) * (H + 1));
  for (let y = 0; y < H; y++) {
    let row = 0;
    for (let x = 0; x < W; x++) {
      row += img[y * W + x];
      S[(y + 1) * (W + 1) + (x + 1)] = S[y * (W + 1) + (x + 1)] + row;
    }
  }
  return S;
}

function rectSum(S, W, x0, y0, x1, y1) {
  // inclusive rect [x0,x1]x[y0,y1]
  const w = W + 1;
  return S[(y1 + 1) * w + (x1 + 1)] - S[y0 * w + (x1 + 1)] - S[(y1 + 1) * w + x0] + S[y0 * w + x0];
}

// separable sliding min/max filter (square window, size k odd)
function slideExtreme(src, W, H, k, isMax) {
  const r = (k - 1) >> 1;
  const tmp = new Float32Array(W * H);
  const dst = new Float32Array(W * H);
  // horizontal
  for (let y = 0; y < H; y++) {
    const off = y * W;
    for (let x = 0; x < W; x++) {
      let v = src[off + x];
      const x0 = Math.max(0, x - r), x1 = Math.min(W - 1, x + r);
      for (let i = x0; i <= x1; i++) {
        const s = src[off + i];
        if (isMax ? s > v : s < v) v = s;
      }
      tmp[off + x] = v;
    }
  }
  // vertical
  for (let y = 0; y < H; y++) {
    const y0 = Math.max(0, y - r), y1 = Math.min(H - 1, y + r);
    for (let x = 0; x < W; x++) {
      let v = tmp[y * W + x];
      for (let j = y0; j <= y1; j++) {
        const s = tmp[j * W + x];
        if (isMax ? s > v : s < v) v = s;
      }
      dst[y * W + x] = v;
    }
  }
  return dst;
}

// 3x3 box blur — light denoise so single-pixel sensor noise doesn't trip
// the classical detectors (the CNN gets the raw frame)
function boxBlur3(src, W, H) {
  const out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let s = 0, n = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= H) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx < 0 || nx >= W) continue;
          s += src[ny * W + nx]; n++;
        }
      }
      out[y * W + x] = s / n;
    }
  }
  return out;
}

// -------------------------------------------------------------- 1. Top-Hat

function topHat(img, W, H, k) {
  const eroded = slideExtreme(img, W, H, k, false);
  const opened = slideExtreme(eroded, W, H, k, true);
  const out = new Float32Array(W * H);
  for (let i = 0; i < out.length; i++) out[i] = Math.max(0, img[i] - opened[i]);
  return out;
}

// ------------------------------------------------- 2. LCM (Chen et al. 2014)

// Local Contrast Measure at a single cell scale u (odd), ratio form.
// Lmax = max of the center u×u cell; m_i = mean of each of the 8 neighbouring
// u×u cells. Following Chen et al., a target must contrast against ALL its
// neighbours, so the measure uses min_i(Lmax/m_i) = Lmax / max_i(m_i).
// We output max(0, Lmax/max_i(m_i) − 1): brightness-invariant, ≈0 on flat
// regions and cloud interiors, suppressed on cloud edges (min over the 8
// directions keeps the bright-side neighbour), high only on point targets.
function lcmScale(img, W, H, u, S, maxMap) {
  const r = (u - 1) >> 1;
  const out = new Float32Array(W * H);
  const area = u * u;
  const b = u + r; // border where the full 3x3 cell grid fits
  const EPS = 1e-3;
  const offs = [-u, 0, u];
  for (let y = b; y < H - b; y++) {
    for (let x = b; x < W - b; x++) {
      const Lmax = maxMap[y * W + x];
      let mMax = EPS;
      for (let a = 0; a < 3; a++) {
        for (let c = 0; c < 3; c++) {
          if (offs[a] === 0 && offs[c] === 0) continue;
          const cy = y + offs[a], cx = x + offs[c];
          const m = rectSum(S, W, cx - r, cy - r, cx + r, cy + r) / area;
          if (m > mMax) mMax = m;
        }
      }
      const v = Lmax / mMax - 1;
      out[y * W + x] = v > 0 ? v : 0;
    }
  }
  return out;
}

function lcm(img, W, H, u = 5) {
  const S = integralImage(img, W, H);
  const maxMap = slideExtreme(img, W, H, u, true);
  return lcmScale(img, W, H, u, S, maxMap);
}

// multi-scale LCM: max response over target-sized scales.
// Each scale map is z-scored first so scales with broader response
// distributions don't dominate the max.
function mlcm(img, W, H, scales = [3, 5, 7, 9]) {
  const S = integralImage(img, W, H);
  let out = null;
  for (const u of scales) {
    const maxMap = slideExtreme(img, W, H, u, true);
    const m = lcmScale(img, W, H, u, S, maxMap);
    const [mu, sd] = meanStd(m);
    const inv = 1 / (sd + 1e-6);
    for (let i = 0; i < m.length; i++) m[i] = (m[i] - mu) * inv;
    if (!out) out = m;
    else for (let i = 0; i < out.length; i++) if (m[i] > out[i]) out[i] = m[i];
  }
  return out;
}

// ----------------------------------------------------- threshold + labelling

function meanStd(map) {
  let s = 0, s2 = 0, n = map.length;
  for (let i = 0; i < n; i++) { s += map[i]; s2 += map[i] * map[i]; }
  const mu = s / n;
  return [mu, Math.sqrt(Math.max(0, s2 / n - mu * mu))];
}

// binary = map > mu + k*sigma  (or fixed threshold if absThresh given)
function binarize(map, k, absThresh = null) {
  const bin = new Uint8Array(map.length);
  let T;
  if (absThresh !== null) T = absThresh;
  else { const [mu, sd] = meanStd(map); T = mu + k * sd; }
  for (let i = 0; i < map.length; i++) bin[i] = map[i] > T ? 1 : 0;
  return bin;
}

// 8-connected components → [{cx, cy, size}]
function components(bin, W, H, maxComps = 500) {
  const seen = new Uint8Array(bin.length);
  const comps = [];
  const stack = [];
  for (let start = 0; start < bin.length; start++) {
    if (!bin[start] || seen[start]) continue;
    let sx = 0, sy = 0, n = 0;
    stack.length = 0;
    stack.push(start);
    seen[start] = 1;
    while (stack.length) {
      const p = stack.pop();
      const y = (p / W) | 0, x = p - y * W;
      sx += x; sy += y; n++;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const ny = y + dy, nx = x + dx;
          if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
          const q = ny * W + nx;
          if (bin[q] && !seen[q]) { seen[q] = 1; stack.push(q); }
        }
      }
    }
    comps.push({ cx: sx / n, cy: sy / n, size: n });
    if (comps.length >= maxComps) break; // runaway threshold — bail out
  }
  return comps;
}

// match detections to ground-truth targets → {pd, fa, hits}
function scoreDetections(comps, targets, tolBase = 4) {
  const usedComp = new Array(comps.length).fill(false);
  let hits = 0;
  for (const t of targets) {
    const tol = Math.max(tolBase, 2.5 * t.sig + 2);
    let best = -1, bestD = Infinity;
    for (let i = 0; i < comps.length; i++) {
      if (usedComp[i]) continue;
      const d = Math.hypot(comps[i].cx - t.cx, comps[i].cy - t.cy);
      if (d < tol && d < bestD) { bestD = d; best = i; }
    }
    if (best >= 0) { usedComp[best] = true; hits++; }
  }
  const fa = comps.length - hits;
  return { hits, total: targets.length, fa };
}

// ------------------------------------------------------ synthetic IR scenes

// one octave of bilinear value noise on a (cells+1)^2 random grid
function valueNoise(W, H, cells, rand) {
  const g = new Float32Array((cells + 1) * (cells + 1));
  for (let i = 0; i < g.length; i++) g[i] = rand();
  const out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const fy = (y / (H - 1)) * cells;
    const gy = Math.min(cells - 1, fy | 0), ty = fy - gy;
    for (let x = 0; x < W; x++) {
      const fx = (x / (W - 1)) * cells;
      const gx = Math.min(cells - 1, fx | 0), tx = fx - gx;
      const i00 = g[gy * (cells + 1) + gx], i10 = g[gy * (cells + 1) + gx + 1];
      const i01 = g[(gy + 1) * (cells + 1) + gx], i11 = g[(gy + 1) * (cells + 1) + gx + 1];
      out[y * W + x] = (i00 * (1 - tx) + i10 * tx) * (1 - ty) + (i01 * (1 - tx) + i11 * tx) * ty;
    }
  }
  return out;
}

// mulberry32 PRNG so scenes are reproducible per seed
function makeRand(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianRand(rand) {
  // Box–Muller
  let u = 0, v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/**
 * Generate a synthetic IR scene.
 * opts: {nTargets, sigma, scr, clutter (0..1), noise, seed}
 * returns {img: Float32Array, targets: [{cx,cy,sig}]}
 */
function makeScene(W, H, opts) {
  const rand = makeRand(opts.seed);
  const img = new Float32Array(W * H);
  const base = 0.15 + 0.4 * rand();
  const slope = (rand() - 0.5) * 0.5;
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++)
      img[y * W + x] = base + slope * (y / H);

  // octaved cloud clutter
  const acc = new Float32Array(W * H);
  let amp = 1;
  for (const cells of [4, 8, 16, 32]) {
    const n = valueNoise(W, H, cells, rand);
    const a = amp * (0.4 + 0.6 * rand());
    for (let i = 0; i < acc.length; i++) acc[i] += a * n[i];
    amp *= 0.55;
  }
  const [mu, sd] = meanStd(acc);
  const cAmp = opts.clutter * 0.25;
  for (let i = 0; i < img.length; i++) img[i] += cAmp * (acc[i] - mu) / (sd + 1e-6);

  // occasional bright cloud bank
  if (rand() < 0.6 && opts.clutter > 0.1) {
    const bank = valueNoise(W, H, rand() < 0.5 ? 4 : 8, rand);
    const th = 0.55 + 0.2 * rand();
    const a = opts.clutter * (0.1 + 0.2 * rand());
    for (let i = 0; i < img.length; i++) if (bank[i] > th) img[i] += a * bank[i];
  }

  // sensor noise
  if (opts.noise > 0)
    for (let i = 0; i < img.length; i++) img[i] += opts.noise * gaussianRand(rand);

  // targets injected at controlled local SCR
  const targets = [];
  for (let t = 0; t < opts.nTargets; t++) {
    const cx = 10 + rand() * (W - 20);
    const cy = 10 + rand() * (H - 20);
    const sig = Math.max(0.5, opts.sigma + (rand() - 0.5) * 0.4);
    // local background stats in a 21x21 window
    let s = 0, s2 = 0, n = 0;
    const y0 = Math.max(0, cy - 10 | 0), y1 = Math.min(H, cy + 11 | 0);
    const x0 = Math.max(0, cx - 10 | 0), x1 = Math.min(W, cx + 11 | 0);
    for (let y = y0; y < y1; y++)
      for (let x = x0; x < x1; x++) { const v = img[y * W + x]; s += v; s2 += v * v; n++; }
    const lsd = Math.sqrt(Math.max(0, s2 / n - (s / n) * (s / n)));
    const ampT = Math.max(opts.scr * lsd, 0.03);
    const R = Math.ceil(4 * sig);
    for (let y = Math.max(0, (cy | 0) - R); y <= Math.min(H - 1, (cy | 0) + R); y++)
      for (let x = Math.max(0, (cx | 0) - R); x <= Math.min(W - 1, (cx | 0) + R); x++) {
        const d2 = (y - cy) * (y - cy) + (x - cx) * (x - cx);
        img[y * W + x] += ampT * Math.exp(-d2 / (2 * sig * sig));
      }
    targets.push({ cx, cy, sig });
  }

  for (let i = 0; i < img.length; i++) img[i] = Math.min(1, Math.max(0, img[i]));
  return { img, targets };
}
