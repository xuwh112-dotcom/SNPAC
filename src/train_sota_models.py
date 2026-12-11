#!/usr/bin/env python3
"""Train and evaluate U-Net, DeepLabV3-ResNet50, ConvNeXt-Tiny-UNet, and Swin-Tiny-UNet."""
import argparse, json, math, os, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as tvm
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights

ROOT = Path(os.environ.get("SNVCV_ROOT", Path(__file__).resolve().parents[1]))
SEED = 20261210
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def seed_everything(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class SkinDataset(Dataset):
    def __init__(self, pairs, augment=False):
        self.pairs = pairs
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        cid, ip, mp = self.pairs[idx]
        img = np.asarray(Image.open(ip).convert("RGB"), dtype=np.float32) / 255.0
        msk = (np.asarray(Image.open(mp).convert("L")) >= 128).astype(np.float32)
        if self.augment:
            if np.random.rand() < 0.5:
                img = img[:, ::-1, :].copy()
                msk = msk[:, ::-1].copy()
            if np.random.rand() < 0.5:
                img = img[::-1, :, :].copy()
                msk = msk[::-1, :].copy()
            k = np.random.randint(0, 4)
            if k:
                img = np.rot90(img, k).copy()
                msk = np.rot90(msk, k).copy()
            if np.random.rand() < 0.5:
                gain = np.random.uniform(0.88, 1.12)
                bias = np.random.uniform(-0.05, 0.05)
                img = np.clip(img * gain + bias, 0.0, 1.0)
        img = (img - MEAN) / STD
        img_t = torch.from_numpy(img.transpose(2, 0, 1))
        msk_t = torch.from_numpy(msk[None, ...])
        return cid, img_t, msk_t

class ConvBlock(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1, bias=False),
            nn.BatchNorm2d(co),
            nn.ReLU(inplace=True),
            nn.Conv2d(co, co, 3, padding=1, bias=False),
            nn.BatchNorm2d(co),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class SimpleUNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.e1 = ConvBlock(3, base)
        self.e2 = ConvBlock(base, base * 2)
        self.e3 = ConvBlock(base * 2, base * 4)
        self.e4 = ConvBlock(base * 4, base * 8)
        self.b = ConvBlock(base * 8, base * 16)
        self.d4 = ConvBlock(base * 16 + base * 8, base * 8)
        self.d3 = ConvBlock(base * 8 + base * 4, base * 4)
        self.d2 = ConvBlock(base * 4 + base * 2, base * 2)
        self.d1 = ConvBlock(base * 2 + base, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(F.max_pool2d(x1, 2))
        x3 = self.e3(F.max_pool2d(x2, 2))
        x4 = self.e4(F.max_pool2d(x3, 2))
        xb = self.b(F.max_pool2d(x4, 2))
        u4 = self.d4(torch.cat([F.interpolate(xb, size=x4.shape[-2:], mode="bilinear", align_corners=False), x4], 1))
        u3 = self.d3(torch.cat([F.interpolate(u4, size=x3.shape[-2:], mode="bilinear", align_corners=False), x3], 1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=x2.shape[-2:], mode="bilinear", align_corners=False), x2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=x1.shape[-2:], mode="bilinear", align_corners=False), x1], 1))
        return self.head(u1)

class DeepLabV3Wrap(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
        self.net.classifier[4] = nn.Conv2d(256, 1, 1)
        if self.net.aux_classifier is not None:
            self.net.aux_classifier[4] = nn.Conv2d(256, 1, 1)

    def forward(self, x):
        return self.net(x)["out"]

class MultiScaleDecoder(nn.Module):
    def __init__(self, chans, dec=128):
        super().__init__()
        c1, c2, c3, c4 = chans
        self.p4 = nn.Conv2d(c4, dec, 1)
        self.p3 = nn.Conv2d(c3, dec, 1)
        self.p2 = nn.Conv2d(c2, dec, 1)
        self.p1 = nn.Conv2d(c1, dec, 1)
        self.s3 = ConvBlock(dec * 2, dec)
        self.s2 = ConvBlock(dec * 2, dec)
        self.s1 = ConvBlock(dec * 2, dec)
        self.head = nn.Sequential(ConvBlock(dec, 64), nn.Conv2d(64, 1, 1))

    def forward(self, feats, out_hw):
        f1, f2, f3, f4 = feats
        x = self.p4(f4)
        x = self.s3(torch.cat([F.interpolate(x, size=f3.shape[-2:], mode="bilinear", align_corners=False), self.p3(f3)], 1))
        x = self.s2(torch.cat([F.interpolate(x, size=f2.shape[-2:], mode="bilinear", align_corners=False), self.p2(f2)], 1))
        x = self.s1(torch.cat([F.interpolate(x, size=f1.shape[-2:], mode="bilinear", align_corners=False), self.p1(f1)], 1))
        x = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        return self.head(x)

class ConvNeXtUNet(nn.Module):
    def __init__(self):
        super().__init__()
        bb = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT)
        self.f = bb.features
        self.dec = MultiScaleDecoder([96, 192, 384, 768], dec=128)

    def forward(self, x):
        hw = x.shape[-2:]
        x = self.f[0](x); f1 = self.f[1](x)
        x = self.f[2](f1); f2 = self.f[3](x)
        x = self.f[4](f2); f3 = self.f[5](x)
        x = self.f[6](f3); f4 = self.f[7](x)
        return self.dec([f1, f2, f3, f4], hw)

class SwinUNet(nn.Module):
    def __init__(self):
        super().__init__()
        bb = tvm.swin_t(weights=tvm.Swin_T_Weights.DEFAULT)
        self.f = bb.features
        self.dec = MultiScaleDecoder([96, 192, 384, 768], dec=128)

    def forward(self, x):
        hw = x.shape[-2:]
        x = self.f[0](x); x = self.f[1](x); f1 = x.permute(0, 3, 1, 2).contiguous()
        x = self.f[2](x); x = self.f[3](x); f2 = x.permute(0, 3, 1, 2).contiguous()
        x = self.f[4](x); x = self.f[5](x); f3 = x.permute(0, 3, 1, 2).contiguous()
        x = self.f[6](x); x = self.f[7](x); f4 = x.permute(0, 3, 1, 2).contiguous()
        return self.dec([f1, f2, f3, f4], hw)

def build_model(name):
    if name == "unet": return SimpleUNet(base=32)
    if name == "deeplabv3_r50": return DeepLabV3Wrap()
    if name == "convnext_unet": return ConvNeXtUNet()
    if name == "swin_unet": return SwinUNet()
    raise ValueError(name)

def bce_dice_loss(logits, targets):
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(2, 3))
    denom = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    dice = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return 0.5 * bce + 0.5 * dice

def score_mask(pred, gt):
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    bp = pred & ~ndi.binary_erosion(pred, structure=np.ones((3, 3)))
    bg = gt & ~ndi.binary_erosion(gt, structure=np.ones((3, 3)))
    if not bp.any() or not bg.any():
        bf = float(not bp.any() and not bg.any())
    else:
        prec = float((ndi.distance_transform_edt(~bg)[bp] <= 2).mean())
        rec = float((ndi.distance_transform_edt(~bp)[bg] <= 2).mean())
        bf = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dice, iou, bf

def load_cached_split(cache_dir, split_name):
    d = Path(cache_dir) / split_name
    imgs = sorted((d / "images").glob("*.png"))
    pairs = []
    for ip in imgs:
        mp = d / "masks" / ip.name
        if mp.exists():
            pairs.append((ip.stem, str(ip), str(mp)))
    return pairs

@torch.no_grad()
def evaluate_model(model, pairs, device, save_dir=None):
    model.eval()
    loader = DataLoader(SkinDataset(pairs, augment=False), batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    rows = []
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for cids, imgs, msks in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.cuda.amp.autocast():
            probs = torch.sigmoid(model(imgs)).squeeze(1).cpu().numpy()
        gt_np = msks.squeeze(1).numpy() >= 0.5
        for cid, pr, gt in zip(cids, probs, gt_np):
            pred = pr >= 0.5
            d, j, bf = score_mask(pred, gt)
            rows.append({"id": cid, "dice": d, "iou": j, "bf2": bf})
            if save_dir is not None:
                Image.fromarray((np.clip(pr, 0, 1) * 255).astype(np.uint8)).save(Path(save_dir) / f"{cid}.png")
    torch.cuda.synchronize()
    ms_per_img_gpu = 1000.0 * (time.perf_counter() - t0) / len(pairs)
    return rows, ms_per_img_gpu

@torch.no_grad()
def measure_cpu_ms(model, n_runs=20):
    m_cpu = model.to("cpu").eval()
    x = torch.randn(1, 3, 256, 256)
    for _ in range(3):
        _ = m_cpu(x)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = m_cpu(x)
    ms = 1000.0 * (time.perf_counter() - t0) / n_runs
    return ms

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(ROOT / "data/cache_256"))
    ap.add_argument("--out-dir", default=str(ROOT / "results/sota"))
    ap.add_argument("--models", nargs="+", default=["unet", "deeplabv3_r50", "convnext_unet", "swin_unet"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    train_pairs = load_cached_split(args.cache_dir, "isic2017_train")
    val_pairs = load_cached_split(args.cache_dir, "isic2017_val")
    eval_splits = {
        "isic2017_test": load_cached_split(args.cache_dir, "isic2017_test"),
        "ph2": load_cached_split(args.cache_dir, "ph2"),
        "isic2018_test": load_cached_split(args.cache_dir, "isic2018_test"),
    }
    print(f"Train={len(train_pairs)}, Val={len(val_pairs)}, Tests={{k:len(v) for k,v in eval_splits.items()}}")

    summary = {}
    for mname in args.models:
        seed_everything(SEED)
        print(f"\n========== TRAINING {mname} ==========", flush=True)
        model = build_model(mname).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        lr = 3e-4 if mname != "unet" else 1e-3
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
        scaler = torch.cuda.amp.GradScaler()
        train_loader = DataLoader(SkinDataset(train_pairs, augment=True), batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

        best_val = -1.0
        best_path = out_root / f"{mname}_best.pt"
        t_start = time.perf_counter()
        for ep in range(1, args.epochs + 1):
            model.train()
            losses = []
            for _, imgs, msks in train_loader:
                imgs = imgs.to(device, non_blocking=True)
                msks = msks.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast():
                    logits = model(imgs)
                    loss = bce_dice_loss(logits, msks)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                losses.append(float(loss.item()))
            sched.step()
            if ep % 5 == 0 or ep == args.epochs:
                val_rows, _ = evaluate_model(model, val_pairs, device)
                vd = float(np.mean([r["dice"] for r in val_rows]))
                print(f"  ep {ep:2d}/{args.epochs} loss={np.mean(losses):.4f} val_dice={vd:.4f}", flush=True)
                if vd > best_val:
                    best_val = vd
                    torch.save(model.state_dict(), best_path)
        train_s = time.perf_counter() - t_start
        model.load_state_dict(torch.load(best_path, map_location=device))

        msum = {"params": n_params, "train_s": round(train_s, 1), "best_val_dice": round(best_val, 4), "splits": {}}
        for sname, spairs in eval_splits.items():
            rows, gpu_ms = evaluate_model(model, spairs, device, save_dir=out_root / "probs" / mname / sname)
            (out_root / f"{mname}_{sname}_rows.json").write_text(json.dumps(rows))
            dices = [r["dice"] for r in rows]
            ious = [r["iou"] for r in rows]
            bfs = [r["bf2"] for r in rows]
            msum["splits"][sname] = {
                "n": len(rows),
                "dice": round(float(np.mean(dices)), 4),
                "iou": round(float(np.mean(ious)), 4),
                "bf2": round(float(np.mean(bfs)), 4),
                "low_dice": int(sum(x < 0.5 for x in dices)),
                "gpu_ms": round(gpu_ms, 2),
            }
            print(f"  [EVAL {mname} | {sname}] Dice={msum['splits'][sname]['dice']:.4f} IoU={msum['splits'][sname]['iou']:.4f} BF2={msum['splits'][sname]['bf2']:.4f} Low={msum['splits'][sname]['low_dice']}", flush=True)
        msum["cpu_ms"] = round(measure_cpu_ms(model), 1)
        print(f"  [CPU {mname}] {msum['cpu_ms']:.1f} ms/img | params={n_params/1e6:.2f}M", flush=True)
        summary[mname] = msum
        (out_root / "sota_summary.json").write_text(json.dumps(summary, indent=2))
        del model
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
