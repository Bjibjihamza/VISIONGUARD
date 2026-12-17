"""Train the CRNN-CTC plate reader (conda env visionguard-train).

    python training/train_crnn.py [--epochs 300] [--seed 42]

Backbone: torchvision ResNet-18 (ImageNet weights) up to layer3, with layer2/layer3 strides
changed to (2, 1) so that a 64x256 input gives 64 time steps. Head: fully convolutional (no LSTM)
so the model exports to ONNX and runs in OpenCV DNN 4.8. Loss: CTC.
Model selection: best exact-plate accuracy on valid (tie: lower valid CTC loss).
Outputs: weights/crnn/crnn_resnet18.pt, crnn_resnet18.onnx, charset.txt, train_log.csv.
"""
import argparse
import csv
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend" / "inference"))
from crnn_common import CHARSET, INPUT_H, INPUT_W, preprocess, read_crop, to_single_line  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ocr_dataset"
OUT = ROOT / "weights" / "crnn"
NUM_CLASSES = len(CHARSET) + 1  # + CTC blank (index 0)


class CRNN(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        for layer in (r.layer2, r.layer3):
            layer[0].conv1.stride = (2, 1)
            layer[0].downsample[0].stride = (2, 1)
        self.backbone = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        # 64x256 -> (256, 4, 64)
        self.collapse = nn.Sequential(nn.Conv2d(256, 256, (4, 1), bias=False), nn.BatchNorm2d(256), nn.ReLU(True))
        self.seq = nn.Sequential(
            nn.Conv2d(256, 256, (1, 3), padding=(0, 1), bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Dropout2d(0.2),
            nn.Conv2d(256, 256, (1, 3), padding=(0, 1), bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Dropout2d(0.2),
        )
        self.classifier = nn.Conv2d(256, NUM_CLASSES, 1)

    def forward(self, x):          # (N,3,64,256) -> logits (N,C,1,T)
        return self.classifier(self.seq(self.collapse(self.backbone(x))))


class Export(nn.Module):
    """ONNX graph: softmax probabilities (N, C, 1, T)."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return F.softmax(self.model(x), dim=1)


# ---------------------------------------------------------------- augmentation (OpenCV / numpy)

def augment(img, rng):
    h, w = img.shape[:2]
    # crop jitter / perspective: move each corner by up to 7% of the size (in or out)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jit = rng.uniform(-0.07, 0.07, (4, 2)) * [w, h]
    dst = (src + jit).astype(np.float32)
    dst -= dst.min(axis=0)
    out_w, out_h = int(dst[:, 0].max()) + 1, int(dst[:, 1].max()) + 1
    M = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(img, M, (out_w, out_h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:  # small rotation
        a = rng.uniform(-5, 5)
        R = cv2.getRotationMatrix2D((out_w / 2, out_h / 2), a, 1.0)
        img = cv2.warpAffine(img, R, (out_w, out_h), borderMode=cv2.BORDER_REPLICATE)
    img = img.astype(np.float32)
    if rng.random() < 0.8:  # brightness / contrast
        img = img * rng.uniform(0.6, 1.4) + rng.uniform(-40, 40)
    if rng.random() < 0.3:  # gamma
        img = 255 * (np.clip(img, 0, 255) / 255) ** rng.uniform(0.6, 1.6)
    if rng.random() < 0.2:
        img = img.mean(axis=2, keepdims=True).repeat(3, axis=2)
    if rng.random() < 0.3:
        img = img + rng.normal(0, rng.uniform(2, 12), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.4:  # downscale - upscale
        f = rng.uniform(0.25, 0.8)
        hh, ww = img.shape[:2]
        small = cv2.resize(img, (max(8, int(ww * f)), max(4, int(hh * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (ww, hh), interpolation=random.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
    r = rng.random()
    if r < 0.25:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    elif r < 0.4:  # horizontal motion blur
        k = int(rng.integers(3, 8))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2] = 1.0 / k
        img = cv2.filter2D(img, -1, kernel)
    if rng.random() < 0.5:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(20, 90))])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def load_split(split):
    items = []
    for line in (DATA / (split + ".tsv")).read_text(encoding="utf-8").splitlines():
        name, target, layout = line.split("\t")
        img = cv2.imread(str(DATA / split / name))
        items.append({"name": name, "img": img, "target": target, "layout": int(layout)})
    return items


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, items, seed, two_line_repeat=4):
        self.items = [it for it in items for _ in range(two_line_repeat if it["layout"] == 2 else 1)]
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = augment(it["img"], self.rng)
        if it["layout"] == 2:
            img = to_single_line(img)
        return torch.from_numpy(preprocess(img)), it["target"]


def collate(batch):
    x = torch.stack([b[0] for b in batch])
    targets = [torch.tensor([CHARSET.index(c) + 1 for c in b[1]]) for b in batch]
    return x, torch.cat(targets), torch.tensor([len(t) for t in targets])


def make_runner(model, device):
    @torch.no_grad()
    def run(batch):
        p = F.softmax(model(torch.from_numpy(batch).to(device)), dim=1)  # (N,C,1,T)
        return p[:, :, 0, :].permute(0, 2, 1).cpu().numpy()
    return run


def evaluate(model, items, device, ctc):
    model.eval()
    run = make_runner(model, device)
    exact, loss_sum = 0, 0.0
    with torch.no_grad():
        for it in items:
            exact += read_crop(run, it["img"])["text"] == it["target"]
            img = to_single_line(it["img"]) if it["layout"] == 2 else it["img"]
            x, t, tl = collate([(torch.from_numpy(preprocess(img)), it["target"])])
            logp = F.log_softmax(model(x.to(device)), dim=1)[:, :, 0, :].permute(2, 0, 1)
            loss_sum += ctc(logp, t, torch.tensor([logp.shape[0]]), tl).item()
    return exact, loss_sum / len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    train, valid = load_split("train"), load_split("valid")
    g = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(TrainSet(train, args.seed), batch_size=args.batch, shuffle=True,
                                         collate_fn=collate, generator=g, drop_last=True)
    model = CRNN().to(device)
    backbone = list(model.backbone.parameters())
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone")]
    opt = torch.optim.AdamW([{"params": backbone, "lr": args.lr * 0.3}, {"params": head, "lr": args.lr}],
                            weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * 0.3, args.lr],
                                                total_steps=args.epochs * len(loader), pct_start=0.1)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    OUT.mkdir(parents=True, exist_ok=True)
    best = (-1, float("inf"))
    best_epoch, log = 0, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, t, tl in loader:
            logp = F.log_softmax(model(x.to(device)), dim=1)[:, :, 0, :].permute(2, 0, 1)  # (T,N,C)
            loss = ctc(logp, t, torch.full((x.shape[0],), logp.shape[0], dtype=torch.long), tl)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.item()
        exact, vloss = evaluate(model, valid, device, ctc)
        log.append({"epoch": epoch, "train_loss": round(total / len(loader), 4), "valid_loss": round(vloss, 4),
                    "valid_exact": exact})
        improved = (exact, -vloss) > (best[0], -best[1])
        if improved:
            best, best_epoch = (exact, vloss), epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "valid_exact": exact,
                        "valid_total": len(valid), "charset": CHARSET, "input": [INPUT_H, INPUT_W],
                        "seed": args.seed}, OUT / "crnn_resnet18.pt")
        print("epoch {:3d}  train {:.4f}  valid loss {:.4f}  exact {}/{}{}  ({:.0f}s)".format(
            epoch, total / len(loader), vloss, exact, len(valid), "  *" if improved else "", time.time() - t0),
            flush=True)
        if epoch - best_epoch >= args.patience:
            print("early stop")
            break

    with (OUT / "train_log.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    (OUT / "charset.txt").write_text(CHARSET, encoding="utf-8")

    ckpt = torch.load(OUT / "crnn_resnet18.pt", map_location="cpu")
    model = CRNN(pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    torch.onnx.export(Export(model), torch.zeros(1, 3, INPUT_H, INPUT_W), str(OUT / "crnn_resnet18.onnx"),
                      input_names=["image"], output_names=["probs"], opset_version=11,
                      dynamic_axes={"image": {0: "n"}, "probs": {0: "n"}})
    print("best epoch {}  valid exact {}/{}  -> {}".format(ckpt["epoch"], ckpt["valid_exact"], len(valid), OUT))


if __name__ == "__main__":
    main()
