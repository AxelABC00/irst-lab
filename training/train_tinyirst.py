"""
TinyIRST — a ~100k-parameter U-Net trained entirely on procedurally
generated infrared clutter scenes, for in-browser infrared small target
detection (IRSTD) via onnxruntime-web.

No real dataset is used: backgrounds are octaved value-noise "cloud" clutter
plus sky gradients and sensor noise; targets are sub-10px Gaussian blobs
injected at a controlled local signal-to-clutter ratio (SCR).

Output: web/model/tinyirst.onnx  (dynamic H/W, input 1x1xHxW in [0,1],
output 1x1xHxW target probability).
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(7)
np.random.seed(7)

SIZE = 128
DEVICE = "cpu"  # RTX 5070 (sm_120) is unsupported by this torch build
torch.set_num_threads(8)


# ----------------------------- synthetic scenes -----------------------------

def value_noise(size, cell, rng):
    """Bilinear-upsampled random grid — one octave of value noise."""
    g = rng.random((cell + 1, cell + 1)).astype(np.float32)
    t = torch.from_numpy(g)[None, None]
    up = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=True)
    return up[0, 0].numpy()


def make_scene(rng):
    img = np.full((SIZE, SIZE), rng.uniform(0.15, 0.55), dtype=np.float32)

    # sky gradient (IR sky is colder toward zenith)
    slope = rng.uniform(-0.25, 0.25)
    img += slope * np.linspace(0, 1, SIZE, dtype=np.float32)[:, None]

    # octaved cloud clutter
    amp_total = rng.uniform(0.05, 0.4)
    amp, acc = 1.0, np.zeros((SIZE, SIZE), np.float32)
    for cell in (4, 8, 16, 32):
        acc += amp * rng.uniform(0.4, 1.0) * value_noise(SIZE, cell, rng)
        amp *= 0.55
    acc = (acc - acc.mean()) / (acc.std() + 1e-6)
    img += amp_total * 0.25 * acc

    # occasional hard-edged bright cloud bank (main false-alarm source)
    if rng.random() < 0.5:
        bank = value_noise(SIZE, rng.choice([4, 8]), rng)
        mask = (bank > rng.uniform(0.55, 0.75)).astype(np.float32)
        img += rng.uniform(0.1, 0.3) * mask * bank

    # sensor noise + occasional row-pattern noise
    img += rng.normal(0, rng.uniform(0.004, 0.03), img.shape).astype(np.float32)
    if rng.random() < 0.3:
        img += (rng.normal(0, 0.01, (SIZE, 1)) * np.ones((1, SIZE))).astype(np.float32)

    # inject small targets at controlled local SCR
    gt = np.zeros((SIZE, SIZE), np.float32)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    for _ in range(rng.integers(0, 7)):
        cy, cx = rng.uniform(8, SIZE - 8, 2)
        sig = rng.uniform(0.6, 2.4)
        y0, y1 = int(max(0, cy - 10)), int(min(SIZE, cy + 10))
        x0, x1 = int(max(0, cx - 10)), int(min(SIZE, cx + 10))
        local = img[y0:y1, x0:x1]
        scr = rng.uniform(1.5, 9.0)
        amp = max(scr * local.std(), 0.03)
        blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sig * sig))
        img += amp * blob
        gt[blob > 0.35] = 1.0

    return np.clip(img, 0, 1), gt


def make_batch(n, rng):
    xs, ys = [], []
    for _ in range(n):
        x, y = make_scene(rng)
        xs.append(x)
        ys.append(y)
    x = torch.from_numpy(np.stack(xs))[:, None]
    y = torch.from_numpy(np.stack(ys))[:, None]
    return x.to(DEVICE), y.to(DEVICE)


# --------------------------------- model ------------------------------------

def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class TinyIRST(nn.Module):
    def __init__(self, c=12):
        super().__init__()
        self.enc1 = block(1, c)
        self.enc2 = block(c, 2 * c)
        self.enc3 = block(2 * c, 4 * c)
        self.dec2 = block(4 * c + 2 * c, 2 * c)
        self.dec1 = block(2 * c + c, c)
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([F.interpolate(e3, scale_factor=2.0, mode="nearest"), e2], 1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2.0, mode="nearest"), e1], 1))
        return torch.sigmoid(self.head(d1))


def soft_iou_loss(p, y, eps=1e-6):
    inter = (p * y).sum((1, 2, 3))
    union = (p + y - p * y).sum((1, 2, 3))
    return (1 - (inter + eps) / (union + eps)).mean()


# -------------------------------- training ----------------------------------

def main():
    rng = np.random.default_rng(7)
    model = TinyIRST().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={DEVICE} params={n_params}")

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    bce = nn.BCELoss(reduction="none")

    EPOCHS, STEPS, BATCH = 12, 100, 16
    for ep in range(EPOCHS):
        tot = 0.0
        for _ in range(STEPS):
            x, y = make_batch(BATCH, rng)
            p = model(x)
            w = 1.0 + 60.0 * y  # heavy positive weighting: targets are sparse
            loss = (bce(p, y) * w).mean() + soft_iou_loss(p, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        print(f"epoch {ep + 1}/{EPOCHS} loss={tot / STEPS:.4f}", flush=True)

    # quick synthetic eval: pixel-level detection quality at p>0.5
    model.eval()
    with torch.no_grad():
        x, y = make_batch(64, rng)
        p = model(x)
        pred = (p > 0.5).float()
        tp = (pred * y).sum().item()
        fp = (pred * (1 - y)).sum().item()
        fn = ((1 - pred) * y).sum().item()
        print(f"eval: recall={tp / (tp + fn + 1e-6):.3f} precision={tp / (tp + fp + 1e-6):.3f}")

    dummy = torch.zeros(1, 1, SIZE, SIZE, device=DEVICE)
    torch.onnx.export(
        model, dummy, "../web/model/tinyirst.onnx",
        input_names=["input"], output_names=["prob"],
        dynamic_axes={"input": {2: "h", 3: "w"}, "prob": {2: "h", 3: "w"}},
        opset_version=17, dynamo=False,
    )
    print("exported ../web/model/tinyirst.onnx")


if __name__ == "__main__":
    main()
