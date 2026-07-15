/* IRST-Lab — UI, rendering and ONNX (TinyIRST) glue. */
"use strict";

const W = 256, H = 256;

const state = {
  img: null,        // Float32Array W*H in [0,1]
  targets: [],      // ground truth [{cx,cy,sig}] — empty for uploads
  synthetic: true,
  seed: 1,
  cnnSession: null,
  cnnBusy: false,
  cnnPending: false,
};

// ------------------------------------------------------------ colormap (inferno-ish)

const CMAP = (() => {
  const stops = [
    [0.0, 0, 0, 4], [0.25, 87, 16, 110], [0.5, 188, 55, 84],
    [0.75, 249, 142, 9], [1.0, 252, 255, 164],
  ];
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let a = stops[0], b = stops[stops.length - 1];
    for (let s = 0; s < stops.length - 1; s++)
      if (t >= stops[s][0] && t <= stops[s + 1][0]) { a = stops[s]; b = stops[s + 1]; break; }
    const f = (t - a[0]) / (b[0] - a[0] || 1);
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = Math.round(a[c + 1] + f * (b[c + 1] - a[c + 1]));
  }
  return lut;
})();

// ------------------------------------------------------------ rendering

function drawMap(canvas, map, { gray = false } = {}) {
  const ctx = canvas.getContext("2d");
  const im = ctx.createImageData(W, H);
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < map.length; i++) {
    if (map[i] < lo) lo = map[i];
    if (map[i] > hi) hi = map[i];
  }
  const span = hi - lo || 1;
  for (let i = 0; i < map.length; i++) {
    const v = Math.max(0, Math.min(255, ((map[i] - lo) / span * 255) | 0));
    if (gray) {
      im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = v;
    } else {
      im.data[i * 4] = CMAP[v * 3];
      im.data[i * 4 + 1] = CMAP[v * 3 + 1];
      im.data[i * 4 + 2] = CMAP[v * 3 + 2];
    }
    im.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
}

function drawOverlays(canvas, comps) {
  const ctx = canvas.getContext("2d");
  if (ui.showGT.checked && state.synthetic) {
    ctx.strokeStyle = "rgba(88,196,126,0.95)";
    ctx.lineWidth = 1.5;
    for (const t of state.targets) {
      ctx.beginPath();
      ctx.arc(t.cx, t.cy, Math.max(6, 3 * t.sig + 4), 0, Math.PI * 2);
      ctx.stroke();
    }
  }
  if (ui.showDet.checked && comps) {
    ctx.strokeStyle = "rgba(86,184,214,0.95)";
    ctx.lineWidth = 1.5;
    for (const c of comps) {
      const r = Math.max(5, Math.sqrt(c.size) + 3);
      ctx.strokeRect(c.cx - r, c.cy - r, 2 * r, 2 * r);
    }
  }
}

// ------------------------------------------------------------ UI handles

const $ = (id) => document.getElementById(id);
const ui = {
  nTargets: $("ntargets"), tSize: $("tsize"), scr: $("scr"),
  clutter: $("clutter"), noise: $("noise"),
  kThresh: $("kthresh"), cnnThresh: $("cnnthresh"), kernel: $("kernel"),
  showGT: $("show-gt"), showDet: $("show-det"),
};
const panels = {
  input: $("panel-input").querySelector("canvas"),
  tophat: $("panel-tophat").querySelector("canvas"),
  lcm: $("panel-lcm").querySelector("canvas"),
  mlcm: $("panel-mlcm").querySelector("canvas"),
  cnn: $("panel-cnn").querySelector("canvas"),
};
const scoreRows = {};

function fmtScore(sc, ms) {
  if (!sc) return `${ms.toFixed(0)} ms`;
  const pd = sc.total ? `${sc.hits}/${sc.total}` : "—";
  return `Pd ${pd} · FA ${sc.fa} · ${ms.toFixed(0)} ms`;
}

function updateScoreboard(name, label, sc, ms) {
  const tbody = document.querySelector("#scoreboard tbody");
  if (!scoreRows[name]) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${label}</td><td></td><td></td><td></td>`;
    tbody.appendChild(tr);
    scoreRows[name] = tr;
  }
  const cells = scoreRows[name].querySelectorAll("td");
  cells[1].textContent = sc && sc.total ? (sc.hits / sc.total).toFixed(2) : "—";
  cells[2].textContent = sc ? sc.fa : "—";
  cells[3].textContent = ms.toFixed(0);
}

// ------------------------------------------------------------ pipeline

function runClassical(name, label, computeFn, threshK) {
  const t0 = performance.now();
  const map = computeFn();
  const bin = binarize(map, threshK);
  const comps = components(bin, W, H).filter((c) => c.size >= 1);
  const ms = performance.now() - t0;
  const sc = state.synthetic ? scoreDetections(comps, state.targets) : { hits: 0, total: 0, fa: comps.length };
  drawMap(panels[name], map);
  drawOverlays(panels[name], comps);
  $(`stats-${name}`).textContent = fmtScore(sc, ms);
  updateScoreboard(name, label, sc, ms);
}

async function runCNN() {
  if (!state.cnnSession) return;
  if (state.cnnBusy) { state.cnnPending = true; return; }
  state.cnnBusy = true;
  try {
    const t0 = performance.now();
    const input = new ort.Tensor("float32", Float32Array.from(state.img), [1, 1, H, W]);
    const out = await state.cnnSession.run({ input });
    const prob = out.prob.data; // Float32Array W*H
    const map = Float32Array.from(prob);
    const bin = binarize(map, 0, parseFloat(ui.cnnThresh.value));
    const comps = components(bin, W, H);
    const ms = performance.now() - t0;
    const sc = state.synthetic ? scoreDetections(comps, state.targets) : { hits: 0, total: 0, fa: comps.length };
    drawMap(panels.cnn, map);
    drawOverlays(panels.cnn, comps);
    $("stats-cnn").textContent = fmtScore(sc, ms);
    updateScoreboard("cnn", "TinyIRST CNN", sc, ms);
  } catch (e) {
    $("stats-cnn").textContent = "CNN error: " + e.message;
  } finally {
    state.cnnBusy = false;
    if (state.cnnPending) { state.cnnPending = false; runCNN(); }
  }
}

function runAll() {
  if (!state.img) return;
  const k = parseFloat(ui.kThresh.value);
  const kernel = parseInt(ui.kernel.value, 10);

  drawMap(panels.input, state.img, { gray: true });
  drawOverlays(panels.input, null);
  $("stats-input").textContent = state.synthetic
    ? `${state.targets.length} target(s) · SCR ${ui.scr.value}`
    : "uploaded image (no ground truth)";

  const smooth = boxBlur3(state.img, W, H); // shared denoise for classical methods
  runClassical("tophat", "Top-Hat", () => topHat(smooth, W, H, kernel), k);
  runClassical("lcm", "LCM", () => lcm(smooth, W, H, 5), k);
  runClassical("mlcm", "MLCM", () => mlcm(smooth, W, H, [3, 5, 7, 9]), k);
  runCNN();
}

// ------------------------------------------------------------ scene / upload

function newScene(reseed = true) {
  if (reseed) state.seed = (Math.random() * 2 ** 31) | 0;
  const { img, targets } = makeScene(W, H, {
    nTargets: parseInt(ui.nTargets.value, 10),
    sigma: parseFloat(ui.tSize.value),
    scr: parseFloat(ui.scr.value),
    clutter: parseFloat(ui.clutter.value),
    noise: parseFloat(ui.noise.value),
    seed: state.seed,
  });
  state.img = img;
  state.targets = targets;
  state.synthetic = true;
  runAll();
}

function loadUpload(file) {
  const url = URL.createObjectURL(file);
  const im = new Image();
  im.onload = () => {
    URL.revokeObjectURL(url);
    const off = document.createElement("canvas");
    off.width = W; off.height = H;
    const ctx = off.getContext("2d");
    // cover-fit crop to square
    const s = Math.min(im.width, im.height);
    ctx.drawImage(im, (im.width - s) / 2, (im.height - s) / 2, s, s, 0, 0, W, H);
    const data = ctx.getImageData(0, 0, W, H).data;
    const img = new Float32Array(W * H);
    for (let i = 0; i < img.length; i++)
      img[i] = (0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]) / 255;
    state.img = img;
    state.targets = [];
    state.synthetic = false;
    runAll();
  };
  im.src = url;
}

// ------------------------------------------------------------ init

async function initCNN() {
  try {
    ort.env.wasm.numThreads = 1; // keeps it working on GitHub Pages (no COOP/COEP headers)
    state.cnnSession = await ort.InferenceSession.create("model/tinyirst.onnx", {
      executionProviders: ["wasm"],
    });
    $("stats-cnn").textContent = "model ready";
    runCNN();
  } catch (e) {
    $("stats-cnn").textContent = "model failed to load: " + e.message;
  }
}

function bindControls() {
  const sliderLabels = {
    ntargets: "v-ntargets", tsize: "v-tsize", scr: "v-scr", clutter: "v-clutter",
    noise: "v-noise", kthresh: "v-kthresh", cnnthresh: "v-cnnthresh", kernel: "v-kernel",
  };
  let raf = 0;
  const schedule = (fn) => { cancelAnimationFrame(raf); raf = requestAnimationFrame(fn); };

  for (const [id, lab] of Object.entries(sliderLabels)) {
    const el = $(id);
    el.addEventListener("input", () => {
      $(lab).textContent = parseFloat(el.value).toFixed(id === "cnnthresh" ? 2 : id === "ntargets" || id === "kernel" ? 0 : id === "noise" ? 3 : 1);
      const sceneParam = ["ntargets", "tsize", "scr", "clutter", "noise"].includes(id);
      if (sceneParam && state.synthetic) schedule(() => newScene(false));
      else schedule(runAll);
    });
  }
  ui.showGT.addEventListener("change", runAll);
  ui.showDet.addEventListener("change", runAll);
  $("btn-new-scene").addEventListener("click", () => newScene(true));
  $("upload").addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) loadUpload(e.target.files[0]);
  });
}

bindControls();
newScene(true);
initCNN();
