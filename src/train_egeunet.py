#!/usr/bin/env python3
"""Train and evaluate lightweight EGE-UNet under the shared ISIC 2017 protocol."""
import argparse, json, os, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import sys
ROOT = Path(os.environ.get("SNVCV_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_sota_models import (
    SEED, seed_everything, SkinDataset, bce_dice_loss,
    load_cached_split, evaluate_model, measure_cpu_ms,
)


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class GroupMultiAxisHadamardProductAttention(nn.Module):
    def __init__(self, dim_in, dim_out, x=8, y=8):
        super().__init__()
        c_dim_in = dim_in // 4
        k_size = 3
        pad = (k_size - 1) // 2
        self.params_xy = nn.Parameter(torch.Tensor(1, c_dim_in, x, y), requires_grad=True)
        nn.init.ones_(self.params_xy)
        self.conv_xy = nn.Sequential(
            nn.Conv2d(c_dim_in, c_dim_in, kernel_size=k_size, padding=pad, groups=c_dim_in),
            nn.GELU(),
            nn.Conv2d(c_dim_in, c_dim_in, 1),
        )
        self.params_zx = nn.Parameter(torch.Tensor(1, 1, c_dim_in, x), requires_grad=True)
        nn.init.ones_(self.params_zx)
        self.conv_zx = nn.Sequential(
            nn.Conv1d(c_dim_in, c_dim_in, kernel_size=k_size, padding=pad, groups=c_dim_in),
            nn.GELU(),
            nn.Conv1d(c_dim_in, c_dim_in, 1),
        )
        self.params_zy = nn.Parameter(torch.Tensor(1, 1, c_dim_in, y), requires_grad=True)
        nn.init.ones_(self.params_zy)
        self.conv_zy = nn.Sequential(
            nn.Conv1d(c_dim_in, c_dim_in, kernel_size=k_size, padding=pad, groups=c_dim_in),
            nn.GELU(),
            nn.Conv1d(c_dim_in, c_dim_in, 1),
        )
        self.dw = nn.Sequential(nn.Conv2d(c_dim_in, c_dim_in, 1), nn.GELU(), nn.Conv2d(c_dim_in, c_dim_in, kernel_size=3, padding=1, groups=c_dim_in))
        self.norm1 = LayerNorm(dim_in, eps=1e-6, data_format="channels_first")
        self.norm2 = LayerNorm(dim_in, eps=1e-6, data_format="channels_first")
        self.ldw = nn.Sequential(
            nn.Conv2d(dim_in, dim_in, kernel_size=3, padding=1, groups=dim_in),
            nn.GELU(),
            nn.Conv2d(dim_in, dim_out, 1),
        )

    def forward(self, x):
        x = self.norm1(x)
        x1, x2, x3, x4 = torch.chunk(x, 4, dim=1)
        B, C, H, W = x1.size()
        params_xy = self.params_xy
        x1 = x1 * self.conv_xy(F.interpolate(params_xy, size=(H, W), mode="bilinear", align_corners=True))
        x2 = x2.permute(0, 3, 1, 2)
        params_zx = self.params_zx
        x2 = x2 * self.conv_zx(
            F.interpolate(params_zx, size=(C, H), mode="bilinear", align_corners=True).squeeze(0)
        ).unsqueeze(0)
        x2 = x2.permute(0, 2, 3, 1)
        x3 = x3.permute(0, 2, 1, 3)
        params_zy = self.params_zy
        x3 = x3 * self.conv_zy(
            F.interpolate(params_zy, size=(C, W), mode="bilinear", align_corners=True).squeeze(0)
        ).unsqueeze(0)
        x3 = x3.permute(0, 2, 1, 3)
        x4 = self.dw(x4)
        x = torch.cat([x1, x2, x3, x4], dim=1)
        x = self.norm2(x)
        x = self.ldw(x)
        return x


class GroupAggregationBridge(nn.Module):
    def __init__(self, dim_xh, dim_xl, k_size=3, d_list=(1, 2, 5, 7)):
        super().__init__()
        self.pre_project = nn.Conv2d(dim_xh, dim_xl, 1)
        group_size = dim_xl // 2
        self.g0 = nn.Sequential(
            LayerNorm(normalized_shape=group_size + 1, data_format="channels_first"),
            nn.Conv2d(group_size + 1, group_size + 1, kernel_size=3, stride=1,
                      padding=(k_size + (k_size - 1) * (d_list[0] - 1)) // 2,
                      dilation=d_list[0], groups=group_size + 1),
        )
        self.g1 = nn.Sequential(
            LayerNorm(normalized_shape=group_size + 1, data_format="channels_first"),
            nn.Conv2d(group_size + 1, group_size + 1, kernel_size=3, stride=1,
                      padding=(k_size + (k_size - 1) * (d_list[1] - 1)) // 2,
                      dilation=d_list[1], groups=group_size + 1),
        )
        self.g2 = nn.Sequential(
            LayerNorm(normalized_shape=group_size + 1, data_format="channels_first"),
            nn.Conv2d(group_size + 1, group_size + 1, kernel_size=3, stride=1,
                      padding=(k_size + (k_size - 1) * (d_list[2] - 1)) // 2,
                      dilation=d_list[2], groups=group_size + 1),
        )
        self.g3 = nn.Sequential(
            LayerNorm(normalized_shape=group_size + 1, data_format="channels_first"),
            nn.Conv2d(group_size + 1, group_size + 1, kernel_size=3, stride=1,
                      padding=(k_size + (k_size - 1) * (d_list[3] - 1)) // 2,
                      dilation=d_list[3], groups=group_size + 1),
        )
        self.tail_conv = nn.Sequential(
            LayerNorm(normalized_shape=dim_xl * 2 + 4, data_format="channels_first"),
            nn.Conv2d(dim_xl * 2 + 4, dim_xl, 1),
        )

    def forward(self, xh, xl, mask):
        xh = self.pre_project(xh)
        xh = F.interpolate(xh, size=xl.shape[-2:], mode="bilinear", align_corners=True)
        xh = torch.chunk(xh, 4, dim=1)
        xl = torch.chunk(xl, 4, dim=1)
        x0 = self.g0(torch.cat((xh[0], xl[0], mask), dim=1))
        x1 = self.g1(torch.cat((xh[1], xl[1], mask), dim=1))
        x2 = self.g2(torch.cat((xh[2], xl[2], mask), dim=1))
        x3 = self.g3(torch.cat((xh[3], xl[3], mask), dim=1))
        x = torch.cat((x0, x1, x2, x3), dim=1)
        x = self.tail_conv(x)
        return x


class EGEUNet(nn.Module):
    def __init__(self, num_classes=1, input_channels=3, c_list=(8, 16, 24, 32, 48, 64), gt_ds=True):
        super().__init__()
        self.gt_ds = gt_ds
        self.encoder1 = nn.Sequential(nn.Conv2d(input_channels, c_list[0], 3, stride=1, padding=1))
        self.encoder2 = nn.Sequential(nn.Conv2d(c_list[0], c_list[1], 3, stride=1, padding=1))
        self.encoder3 = nn.Sequential(nn.Conv2d(c_list[1], c_list[2], 3, stride=1, padding=1))
        self.encoder4 = nn.Sequential(GroupMultiAxisHadamardProductAttention(c_list[2], c_list[3]))
        self.encoder5 = nn.Sequential(GroupMultiAxisHadamardProductAttention(c_list[3], c_list[4]))
        self.encoder6 = nn.Sequential(GroupMultiAxisHadamardProductAttention(c_list[4], c_list[5]))

        self.GAB1 = GroupAggregationBridge(c_list[1], c_list[0])
        self.GAB2 = GroupAggregationBridge(c_list[2], c_list[1])
        self.GAB3 = GroupAggregationBridge(c_list[3], c_list[2])
        self.GAB4 = GroupAggregationBridge(c_list[4], c_list[3])
        self.GAB5 = GroupAggregationBridge(c_list[5], c_list[4])

        self.gt_conv1 = nn.Conv2d(c_list[4], 1, 1)
        self.gt_conv2 = nn.Conv2d(c_list[3], 1, 1)
        self.gt_conv3 = nn.Conv2d(c_list[2], 1, 1)
        self.gt_conv4 = nn.Conv2d(c_list[1], 1, 1)
        self.gt_conv5 = nn.Conv2d(c_list[0], 1, 1)

        self.decoder1 = nn.Sequential(GroupMultiAxisHadamardProductAttention(c_list[5], c_list[4]))
        self.decoder2 = nn.Sequential(GroupMultiAxisHadamardProductAttention(c_list[4], c_list[3]))
        self.decoder3 = nn.Sequential(GroupMultiAxisHadamardProductAttention(c_list[3], c_list[2]))
        self.decoder4 = nn.Sequential(nn.Conv2d(c_list[2], c_list[1], 3, stride=1, padding=1))
        self.decoder5 = nn.Sequential(nn.Conv2d(c_list[1], c_list[0], 3, stride=1, padding=1))

        self.ebn1 = nn.GroupNorm(4, c_list[0])
        self.ebn2 = nn.GroupNorm(4, c_list[1])
        self.ebn3 = nn.GroupNorm(4, c_list[2])
        self.ebn4 = nn.GroupNorm(4, c_list[3])
        self.ebn5 = nn.GroupNorm(4, c_list[4])
        self.dbn1 = nn.GroupNorm(4, c_list[4])
        self.dbn2 = nn.GroupNorm(4, c_list[3])
        self.dbn3 = nn.GroupNorm(4, c_list[2])
        self.dbn4 = nn.GroupNorm(4, c_list[1])
        self.dbn5 = nn.GroupNorm(4, c_list[0])

        self.final = nn.Conv2d(c_list[0], num_classes, kernel_size=1)

    def forward(self, x, return_ds=False):
        H, W = x.shape[-2:]
        out = F.gelu(F.max_pool2d(self.ebn1(self.encoder1(x)), 2, 2))
        t1 = out
        out = F.gelu(F.max_pool2d(self.ebn2(self.encoder2(out)), 2, 2))
        t2 = out
        out = F.gelu(F.max_pool2d(self.ebn3(self.encoder3(out)), 2, 2))
        t3 = out
        out = F.gelu(F.max_pool2d(self.ebn4(self.encoder4(out)), 2, 2))
        t4 = out
        out = F.gelu(F.max_pool2d(self.ebn5(self.encoder5(out)), 2, 2))
        t5 = out
        out = F.gelu(self.encoder6(out))
        t6 = out

        out5 = F.gelu(self.dbn1(self.decoder1(out)))
        gt_pre5 = self.gt_conv1(out5)
        t5 = self.GAB5(t6, t5, gt_pre5)
        out5 = out5 + t5

        out4 = F.gelu(F.interpolate(self.dbn2(self.decoder2(out5)), scale_factor=2, mode="bilinear", align_corners=True))
        gt_pre4 = self.gt_conv2(out4)
        t4 = self.GAB4(t5, t4, gt_pre4)
        out4 = out4 + t4

        out3 = F.gelu(F.interpolate(self.dbn3(self.decoder3(out4)), scale_factor=2, mode="bilinear", align_corners=True))
        gt_pre3 = self.gt_conv3(out3)
        t3 = self.GAB3(t4, t3, gt_pre3)
        out3 = out3 + t3

        out2 = F.gelu(F.interpolate(self.dbn4(self.decoder4(out3)), scale_factor=2, mode="bilinear", align_corners=True))
        gt_pre2 = self.gt_conv4(out2)
        t2 = self.GAB2(t3, t2, gt_pre2)
        out2 = out2 + t2

        out1 = F.gelu(F.interpolate(self.dbn5(self.decoder5(out2)), scale_factor=2, mode="bilinear", align_corners=True))
        gt_pre1 = self.gt_conv5(out1)
        t1 = self.GAB1(t2, t1, gt_pre1)
        out1 = out1 + t1

        logits = F.interpolate(self.final(out1), size=(H, W), mode="bilinear", align_corners=True)
        if return_ds and self.gt_ds:
            ds_preds = [
                F.interpolate(gt_pre5, size=(H, W), mode="bilinear", align_corners=True),
                F.interpolate(gt_pre4, size=(H, W), mode="bilinear", align_corners=True),
                F.interpolate(gt_pre3, size=(H, W), mode="bilinear", align_corners=True),
                F.interpolate(gt_pre2, size=(H, W), mode="bilinear", align_corners=True),
                F.interpolate(gt_pre1, size=(H, W), mode="bilinear", align_corners=True),
            ]
            return logits, ds_preds
        return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(ROOT / "data/cache_256"))
    ap.add_argument("--out-dir", default=str(ROOT / "results/sota"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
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

    seed_everything(SEED)
    model = EGEUNet(num_classes=1, input_channels=3, c_list=(8, 16, 24, 32, 48, 64), gt_ds=True).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"========== TRAINING ege_unet (params={n_params:,} = {n_params/1e6:.4f}M, epochs={args.epochs}) ==========", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler()
    train_loader = DataLoader(SkinDataset(train_pairs, augment=True), batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    best_val = -1.0
    best_path = out_root / "ege_unet_best.pt"
    ds_weights = (0.1, 0.2, 0.3, 0.4, 0.5)
    t_start = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for _, imgs, msks in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            msks = msks.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                logits, ds_preds = model(imgs, return_ds=True)
                loss = bce_dice_loss(logits, msks)
                for w, dp in zip(ds_weights, ds_preds):
                    loss = loss + w * bce_dice_loss(dp, msks)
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
        rows, gpu_ms = evaluate_model(model, spairs, device, save_dir=out_root / "probs" / "ege_unet" / sname)
        (out_root / f"ege_unet_{sname}_rows.json").write_text(json.dumps(rows))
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
        print(f"  [EVAL ege_unet | {sname}] Dice={msum['splits'][sname]['dice']:.4f} IoU={msum['splits'][sname]['iou']:.4f} BF2={msum['splits'][sname]['bf2']:.4f} Low={msum['splits'][sname]['low_dice']}", flush=True)

    msum["cpu_ms"] = round(measure_cpu_ms(model), 1)
    print(f"  [CPU ege_unet] {msum['cpu_ms']:.1f} ms/img | params={n_params:,} ({n_params/1e6:.3f}M)", flush=True)

    sum_path = out_root / "sota_summary.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {}
    summary["ege_unet"] = msum
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"[DONE] Updated {sum_path}", flush=True)


if __name__ == "__main__":
    main()
