# IRST-Lab 🎯

**Interactive infrared small target detection — classical algorithms vs. a tiny CNN, running 100% in your browser.**

> **Live demo:** https://alperenberkecetinkaya.github.io/irst-lab/ *(enable GitHub Pages → deploy from branch → `/docs`)*

Detecting sub-10-pixel airborne objects (UAVs, missiles, aircraft) in cluttered infrared imagery — **IRSTD** — is a core problem in early-warning and counter-UAS systems. The academic literature is rich (top-hat filtering, local contrast measures, deep segmentation networks), but virtually all reference implementations live in MATLAB/Python scripts you have to download, configure and run.

**IRST-Lab is, to my knowledge, the first fully in-browser, interactive IRSTD playground.** No install, no server, no data leaves your machine.

## What it does

- **Procedural IR scene generator** — octaved value-noise cloud clutter, sky gradients, sensor noise, and small Gaussian targets injected at a *controlled local signal-to-clutter ratio (SCR)*. Because scenes are synthetic, ground truth is exact, so every detector is scored quantitatively (Pd / false alarms) in real time.
- **Three classical detectors**, implemented from scratch in dependency-free JavaScript:
  - **Top-Hat** — morphological white top-hat with separable min/max filters
  - **LCM** — local contrast measure (ratio form, after Chen et al., IEEE TGRS 2014)
  - **MLCM** — multi-scale LCM over target-sized windows (3/5/7/9 px)
- **TinyIRST** — a ~67k-parameter U-Net trained **entirely on the same procedural clutter model — zero real images** — exported to ONNX (270 KB) and run client-side with `onnxruntime-web`. Pixel-level recall 0.93 / precision 0.75 on held-out synthetic scenes.
- **Live scoreboard** — probability of detection, false alarm count and runtime per method, updated as you drag sliders (SCR, clutter density, target size, threshold k, kernel size).
- **Bring your own image** — upload any IR frame and run all four detectors on it.

## Why it's interesting

1. **Pd/FA trade-off, made tangible.** Drag the threshold slider and watch classical methods trade detections against false alarms — the fundamental ROC behaviour of every IRSTD paper, live.
2. **Synthetic-only training actually works.** TinyIRST never saw a real infrared image, yet cleanly separates point targets from cloud clutter the classical methods struggle with — a tiny, reproducible demonstration of procedural-data training for data-scarce defense domains.
3. **Everything is inspectable.** ~500 lines of readable JS implement the whole pipeline: integral images, separable morphology, connected components, detection scoring.

## Run locally

```bash
git clone https://github.com/AlperenBerkeCetinkaya/irst-lab
cd irst-lab
python -m http.server 8000 --directory docs
# open http://localhost:8000
```

## Retrain the model

```bash
pip install torch onnx numpy
cd training
python train_tinyirst.py   # ~5 min on CPU, writes docs/model/tinyirst.onnx
```

The training script contains the same scene generator as the web app (`make_scene`), a 5-block U-Net (`TinyIRST`), and ONNX export with dynamic spatial axes.

## Project layout

```
docs/                  # static site (GitHub Pages root)
  index.html
  style.css
  js/algorithms.js     # scene generator + Top-Hat, LCM, MLCM, thresholding, CC labelling, scoring
  js/app.js            # UI, rendering, onnxruntime-web glue
  model/tinyirst.onnx  # 270 KB trained model
training/
  train_tinyirst.py    # synthetic data gen + training + ONNX export
```

## References

- C. L. P. Chen et al., *A Local Contrast Method for Small Infrared Target Detection*, IEEE TGRS 52(1), 2014
- J. Han et al., multi-scale local contrast literature (MLCM/MPCM family)
- Morphological top-hat filtering for IR background suppression (Tom et al., 1993 onward)

## License

MIT
