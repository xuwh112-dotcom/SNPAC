#!/usr/bin/env python3
"""Evaluate diagnostic Chan-Vese, classical active contours, SN-VCV, ablations, and fixed-budget curves."""
import argparse, json, os, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2lab
from skimage.morphology import disk as morph_disk, closing
import sys
ROOT = Path(os.environ.get("SNVCV_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vendor.chan_vese import chan_vese as upstream_chan_vese
from classical_baselines import otsu_1d, clean_lcc, run_morph_acwe, run_rsf_local_ac, run_adaptive_otsu_cv

def detect_vignette(rgb_f):
    lum = rgb_f @ np.array([0.2125, 0.7154, 0.0721])
    dark = lum < 0.12
    labels, n = ndi.label(dark, structure=np.ones((3, 3), dtype=bool))
    border = np.zeros_like(dark)
    if n > 0:
        H, W = dark.shape
        b_ids = set(np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))) - {0}
        for bid in b_ids:
            comp = (labels == bid)
            cy, cx = np.mean(np.where(comp), axis=1)
            dist_center = np.hypot((cy - H/2)/(H/2), (cx - W/2)/(W/2))
            if dist_center > 0.45 or comp.mean() < 0.35:
                border |= comp
        if border.any():
            border = ndi.binary_dilation(border, iterations=3)
    valid = ~border
    if valid.mean() < 0.40:
        valid = np.ones_like(dark, dtype=bool)
    return valid

def norm01(arr, valid):
    v = arr[valid]
    lo, hi = np.percentile(v, 1), np.percentile(v, 99)
    if hi <= lo + 1e-6: lo, hi = float(v.min()), float(v.max())
    if hi <= lo + 1e-6: return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)

def compute_lesion_saliency(rgb_f, valid):
    H, W, _ = rgb_f.shape
    se = morph_disk(2)
    chans = []
    for c in range(3):
        ch = rgb_f[:, :, c]
        cl = closing(ch, se)
        ch_clean = np.where((cl - ch) > 0.05, cl, ch)
        chans.append(ndi.gaussian_filter(ch_clean, sigma=1.2, mode="reflect"))
    rgb_c = np.stack(chans, axis=-1)
    lab = rgb2lab(np.clip(rgb_c, 0.0, 1.0))

    ring = np.zeros((H, W), dtype=bool)
    bw = max(6, H // 12)
    ring[:bw, :] = ring[-bw:, :] = ring[:, :bw] = ring[:, -bw:] = True
    ring &= valid
    if ring.sum() < 40:
        ring = valid
    L_ring = lab[:, :, 0][ring]
    bright_cut = np.percentile(L_ring, 35)
    skin_pts = lab[ring][L_ring >= bright_cut]
    if len(skin_pts) < 15:
        skin_pts = lab[ring]
    skin_med = np.median(skin_pts, axis=0)
    skin_iqr = np.maximum(np.percentile(skin_pts, 75, axis=0) - np.percentile(skin_pts, 25, axis=0), np.array([6.0, 3.0, 3.0]))

    dL = np.maximum(0.0, skin_med[0] - lab[:, :, 0]) / skin_iqr[0]
    da = (lab[:, :, 1] - skin_med[1]) / skin_iqr[1]
    db = (lab[:, :, 2] - skin_med[2]) / skin_iqr[2]
    blue_skin = np.median(rgb_c[:, :, 2][ring][L_ring >= bright_cut]) if len(skin_pts) >= 15 else np.median(rgb_c[:, :, 2][ring])
    dB = np.maximum(0.0, blue_skin - rgb_c[:, :, 2]) / max(np.std(rgb_c[:, :, 2][valid]), 0.05)

    sal = np.sqrt(1.2 * dL**2 + 0.8 * da**2 + 0.5 * db**2 + 0.8 * dB**2)
    sal = norm01(ndi.gaussian_filter(sal, sigma=1.2, mode="reflect"), valid)
    return lab, sal

def select_best_component(mask, sal, valid):
    m = mask.astype(bool) & valid
    labels, n = ndi.label(m, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return m
    H, W = m.shape
    yy, xx = np.mgrid[:H, :W]
    rad_w = np.exp(-(((yy - H/2)/(0.48*H))**2 + ((xx - W/2)/(0.48*W))**2))
    best_id, best_score = 1, -1.0
    for cid in range(1, n + 1):
        comp = (labels == cid)
        if comp.sum() < 12:
            continue
        sc = float((rad_w[comp] * (0.5 + sal[comp])).sum())
        if sc > best_score:
            best_score = sc
            best_id = cid
    return ndi.binary_fill_holes(labels == best_id)

def snpa_vcv(feats, sal, init_mask, valid, mu=0.35, gamma=0.15, sigma_b=8.0,
             lambda_bg=1.75, beta_center=0.20, dt=1.2, max_iter=120,
             tau_mask=1e-3, patience=3, band_clip=8.0, eps_dirac=1.5,
             stop_mode="mask", rms_tol=1e-3):
    H, W, C = feats.shape
    v = valid.astype(np.float64)
    M0 = (init_mask & valid).astype(np.float64)
    sdf = ndi.distance_transform_edt(init_mask & valid) - ndi.distance_transform_edt(~(init_mask & valid))
    phi = np.clip(sdf, -band_clip, band_clip)
    dist_b = np.abs(sdf)
    w_prior = 1.0 - np.exp(-(dist_b ** 2) / (2.0 * (sigma_b ** 2))) if (sigma_b > 0 and gamma > 0) else np.zeros_like(sdf)

    yy, xx = np.mgrid[:H, :W]
    r2 = ((yy - H/2)/(0.5*H))**2 + ((xx - W/2)/(0.5*W))**2
    b_pen = np.maximum(0.0, r2 - 1.0)

    eta = 1e-16
    stable = 0
    prev_mask = (phi > 0) & valid

    for it in range(1, max_iter + 1):
        old_phi = phi
        P = np.pad(phi, 1, mode="edge")
        phixp = P[1:-1, 2:] - P[1:-1, 1:-1]
        phixn = P[1:-1, 1:-1] - P[1:-1, :-2]
        phix0 = (P[1:-1, 2:] - P[1:-1, :-2]) / 2.0
        phiyp = P[2:, 1:-1] - P[1:-1, 1:-1]
        phiyn = P[1:-1, 1:-1] - P[:-2, 1:-1]
        phiy0 = (P[2:, 1:-1] - P[:-2, 1:-1]) / 2.0

        C1 = 1.0 / np.sqrt(eta + phixp**2 + phiy0**2)
        C2 = 1.0 / np.sqrt(eta + phixn**2 + phiy0**2)
        C3 = 1.0 / np.sqrt(eta + phix0**2 + phiyp**2)
        C4 = 1.0 / np.sqrt(eta + phix0**2 + phiyn**2)
        K = P[1:-1, 2:] * C1 + P[1:-1, :-2] * C2 + P[2:, 1:-1] * C3 + P[:-2, 1:-1] * C4

        Hbin = (phi > 0).astype(np.float64) * v
        Hinv = (1.0 - (phi > 0).astype(np.float64)) * v
        s1 = max(np.sum(Hbin), 1.0)
        s2 = max(np.sum(Hinv), 1.0)

        data_force = np.zeros((H, W), dtype=np.float64)
        for ch in range(C):
            I = feats[:, :, ch]
            c1 = np.sum(I * Hbin) / s1
            c2 = np.sum(I * Hinv) / s2
            data_force += -((I - c1) ** 2) + lambda_bg * ((I - c2) ** 2)
        data_force = (data_force / C) * v

        band = np.abs(phi) <= 2.0 * eps_dirac
        scale = float(np.percentile(np.abs(data_force[band]), 90)) if band.any() else 1.0
        scale = max(scale, 1e-3)
        data_norm = np.clip(data_force / scale, -2.0, 2.0)

        Hreg = 0.5 * (1.0 + (2.0 / np.pi) * np.arctan(phi / eps_dirac))
        delta_norm = (eps_dirac**2) / (eps_dirac**2 + phi**2)
        prior_force = -2.0 * gamma * w_prior * (Hreg - M0) * v
        border_force = -beta_center * b_pen * v

        new_phi = phi + (dt * delta_norm) * (mu * K + data_norm + prior_force + border_force)
        phi = new_phi / (1.0 + mu * dt * delta_norm * (C1 + C2 + C3 + C4))
        phi = np.clip(phi, -band_clip, band_clip)

        cur_mask = (phi > 0) & valid
        if stop_mode == "mask":
            inter = np.count_nonzero(cur_mask & prev_mask)
            denom = np.count_nonzero(cur_mask) + np.count_nonzero(prev_mask)
            delta_mask = 1.0 - (2.0 * inter / denom if denom > 0 else 1.0)
            if it >= 5 and delta_mask <= tau_mask:
                stable += 1
                if stable >= patience:
                    break
            else:
                stable = 0
        elif stop_mode == "rms":
            r_t = float(np.sqrt(np.mean((phi - old_phi) ** 2)))
            if r_t <= rms_tol:
                break
        elif stop_mode == "fixed":
            pass
        prev_mask = cur_mask

    m1 = (phi > 0) & valid
    m2 = (~(phi > 0)) & valid
    mask = m1 if (m1.any() and (not m2.any() or sal[m1].mean() >= sal[m2].mean())) else m2
    return mask, it

def score_pair(pred, gt):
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

def eval_image(task):
    cid, ip, mp, run_budget = task
    rgb256_u8 = np.asarray(Image.open(ip).convert("RGB"))
    gt = np.asarray(Image.open(mp).convert("L")) >= 128
    gt_frac = float(gt.mean())

    def up256(m):
        return np.asarray(Image.fromarray(m.astype(bool)).resize((256, 256), Image.Resampling.NEAREST), dtype=bool)

    row = {"id": cid, "gt_frac": gt_frac, "methods": {}}

    t_pre0 = time.process_time()
    rgb128 = np.asarray(Image.fromarray(rgb256_u8).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0
    blue = ndi.gaussian_filter(rgb128[:, :, 2], sigma=1.0, mode="reflect")
    t_pre = time.process_time() - t_pre0

    t0 = time.process_time()
    m_otsu = blue <= otsu_1d(blue.ravel())
    p_otsu = up256(clean_lcc(m_otsu))
    cpu = (t_pre + time.process_time() - t0) * 1000.0
    d, j, b = score_pair(p_otsu, gt)
    row["methods"]["otsu_blue"] = {"dice": d, "iou": j, "bf2": b, "iter": 0, "cpu_ms": cpu}

    init_otsu_sdf = (ndi.distance_transform_edt(m_otsu) - ndi.distance_transform_edt(~m_otsu)) / 64.0

    for tag, tol in (("def", 1e-3), ("tight", 1e-5)):
        for iname, init_arg in (("check", "checkerboard"), ("disk", "disk"), ("seed", init_otsu_sdf)):
            t0 = time.process_time()
            m, _, e = upstream_chan_vese(blue, mu=0.25, lambda1=1, lambda2=1, tol=tol, max_num_iter=500, dt=0.5, init_level_set=init_arg, extended_output=True)
            if m.any() and (~m).any() and blue[m].mean() > blue[~m].mean(): m = ~m
            p = up256(clean_lcc(m))
            cpu = (t_pre + time.process_time() - t0) * 1000.0
            d, j, b = score_pair(p, gt)
            row["methods"][f"cv_{iname}_{tag}"] = {"dice": d, "iou": j, "bf2": b, "iter": len(e), "cpu_ms": cpu}

    t0 = time.process_time()
    m, it = run_morph_acwe(blue, m_otsu, num_iter=100, smoothing=1)
    p = up256(clean_lcc(m))
    cpu = (t_pre + time.process_time() - t0) * 1000.0
    d, j, b = score_pair(p, gt)
    row["methods"]["morph_acwe"] = {"dice": d, "iou": j, "bf2": b, "iter": it, "cpu_ms": cpu}

    t0 = time.process_time()
    m, it = run_rsf_local_ac(blue, m_otsu, sigma=6.0, mu=0.20, dt=0.2, max_iter=120)
    p = up256(clean_lcc(m))
    cpu = (t_pre + time.process_time() - t0) * 1000.0
    d, j, b = score_pair(p, gt)
    row["methods"]["rsf_local"] = {"dice": d, "iou": j, "bf2": b, "iter": it, "cpu_ms": cpu}

    t0 = time.process_time()
    m, it = run_adaptive_otsu_cv(rgb128, upstream_chan_vese)
    p = up256(clean_lcc(m))
    cpu = (t_pre + time.process_time() - t0) * 1000.0
    d, j, b = score_pair(p, gt)
    row["methods"]["adaptive_otsu_cv"] = {"dice": d, "iou": j, "bf2": b, "iter": it, "cpu_ms": cpu}

    t_sp0 = time.process_time()
    rgb128_s = np.asarray(Image.fromarray(rgb256_u8).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0
    valid = detect_vignette(rgb128_s)
    lab, sal = compute_lesion_saliency(rgb128_s, valid)
    f_sal_lab = np.stack([sal, norm01(lab[:, :, 0], valid), norm01(lab[:, :, 1], valid), norm01(lab[:, :, 2], valid)], axis=-1)
    m_seed = select_best_component((sal >= otsu_1d(sal[valid])) & valid, sal, valid)
    t_sp = time.process_time() - t_sp0

    p_seed = up256(m_seed)
    d, j, b = score_pair(p_seed, gt)
    row["methods"]["snpa_seed_only"] = {"dice": d, "iou": j, "bf2": b, "iter": 0, "cpu_ms": t_sp * 1000.0}

    t0 = time.process_time()
    m, it = snpa_vcv(f_sal_lab, sal, m_seed, valid, mu=0.35, gamma=0.15, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, stop_mode="mask")
    p = up256(select_best_component(m, sal, valid))
    cpu = (t_sp + time.process_time() - t0) * 1000.0
    d, j, b = score_pair(p, gt)
    row["methods"]["snpa_vcv"] = {"dice": d, "iou": j, "bf2": b, "iter": it, "cpu_ms": cpu}

    t0 = time.process_time()
    m, it = snpa_vcv(f_sal_lab, sal, m_seed, valid, mu=0.35, gamma=0.15, sigma_b=8.0, lambda_bg=1.0, beta_center=0.20, stop_mode="mask")
    p = up256(select_best_component(m, sal, valid))
    cpu = (t_sp + time.process_time() - t0) * 1000.0
    d, j, b = score_pair(p, gt)
    row["methods"]["snpa_sym"] = {"dice": d, "iou": j, "bf2": b, "iter": it, "cpu_ms": cpu}

    t0 = time.process_time()
    m, it = snpa_vcv(f_sal_lab, sal, m_seed, valid, mu=0.35, gamma=0.0, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, stop_mode="mask")
    p = up256(select_best_component(m, sal, valid))
    cpu = (t_sp + time.process_time() - t0) * 1000.0
    d, j, b = score_pair(p, gt)
    row["methods"]["snpa_noanc"] = {"dice": d, "iou": j, "bf2": b, "iter": it, "cpu_ms": cpu}

    t0 = time.process_time()
    m, it = snpa_vcv(f_sal_lab, sal, m_seed, valid, mu=0.35, gamma=0.15, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, stop_mode="rms", rms_tol=1e-3)
    p = up256(select_best_component(m, sal, valid))
    cpu = (t_sp + time.process_time() - t0) * 1000.0
    d, j, b = score_pair(p, gt)
    row["methods"]["snpa_rms_stop"] = {"dice": d, "iou": j, "bf2": b, "iter": it, "cpu_ms": cpu}

    yy, xx = np.ogrid[:128, :128]
    disk_m = ((xx - 63)**2 + (yy - 63)**2) <= 40**2
    t0 = time.process_time()
    m, it = snpa_vcv(f_sal_lab, sal, disk_m, valid, mu=0.35, gamma=0.0, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, dt=1.5, stop_mode="mask")
    p = up256(select_best_component(m, sal, valid))
    cpu = (t_sp + time.process_time() - t0) * 1000.0
    d, j, b = score_pair(p, gt)
    row["methods"]["snpa_disk"] = {"dice": d, "iou": j, "bf2": b, "iter": it, "cpu_ms": cpu}

    if run_budget:
        row["budget"] = {}
        for B in (10, 25, 50, 100, 200, 500):
            m_u, _, _ = upstream_chan_vese(blue, mu=0.25, lambda1=1, lambda2=1, tol=0.0, max_num_iter=B, dt=0.5, init_level_set=init_otsu_sdf, extended_output=True)
            if m_u.any() and (~m_u).any() and blue[m_u].mean() > blue[~m_u].mean(): m_u = ~m_u
            du, _, bu = score_pair(up256(clean_lcc(m_u)), gt)
            m_c, _, _ = upstream_chan_vese(blue, mu=0.25, lambda1=1, lambda2=1, tol=0.0, max_num_iter=B, dt=0.5, init_level_set="checkerboard", extended_output=True)
            if m_c.any() and (~m_c).any() and blue[m_c].mean() > blue[~m_c].mean(): m_c = ~m_c
            dc, _, bc = score_pair(up256(clean_lcc(m_c)), gt)
            m_s, _ = snpa_vcv(f_sal_lab, sal, m_seed, valid, mu=0.35, gamma=0.15, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, max_iter=B, stop_mode="fixed")
            ds, _, bs = score_pair(up256(select_best_component(m_s, sal, valid)), gt)
            row["budget"][str(B)] = {"cv_seed_d": du, "cv_seed_bf": bu, "cv_check_d": dc, "cv_check_bf": bc, "snpa_d": ds, "snpa_bf": bs}

    return row

def paired_bootstrap_ci(a, b, n_boot=10000, seed=20261210):
    diff = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def summarize_split(rows):
    methods = list(rows[0]["methods"].keys())
    summary = {"n": len(rows), "methods": {}, "contrasts": {}, "strata": {}}
    for m in methods:
        ds = [r["methods"][m]["dice"] for r in rows]
        js = [r["methods"][m]["iou"] for r in rows]
        bs = [r["methods"][m]["bf2"] for r in rows]
        its = [r["methods"][m]["iter"] for r in rows]
        cpus = [r["methods"][m]["cpu_ms"] for r in rows]
        summary["methods"][m] = {
            "dice": round(float(np.mean(ds)), 4),
            "iou": round(float(np.mean(js)), 4),
            "bf2": round(float(np.mean(bs)), 4),
            "low_dice": int(sum(x < 0.5 for x in ds)),
            "med_iter": round(float(np.median(its)), 1),
            "one_step_pct": round(100.0 * sum(x == 1 for x in its) / len(its), 1),
            "cap_hit_pct": round(100.0 * sum(x >= (120 if m.startswith("snpa") else 500) for x in its) / len(its), 1),
            "med_cpu_ms": round(float(np.median(cpus)), 1),
        }
    for cname, ma, mb in [
        ("cv_seed_vs_check_def", "cv_seed_def", "cv_check_def"),
        ("cv_seed_vs_otsu_def", "cv_seed_def", "otsu_blue"),
        ("snpa_vs_cv_seed_def", "snpa_vcv", "cv_seed_def"),
        ("snpa_vs_otsu_blue", "snpa_vcv", "otsu_blue"),
        ("snpa_vs_own_seed", "snpa_vcv", "snpa_seed_only"),
        ("snpa_vs_morph", "snpa_vcv", "morph_acwe"),
        ("snpa_vs_rsf", "snpa_vcv", "rsf_local"),
        ("snpa_vs_adaptive_otsu", "snpa_vcv", "adaptive_otsu_cv"),
    ]:
        da = [r["methods"][ma]["dice"] for r in rows]
        db = [r["methods"][mb]["dice"] for r in rows]
        ba = [r["methods"][ma]["bf2"] for r in rows]
        bb = [r["methods"][mb]["bf2"] for r in rows]
        dm, dl, dh = paired_bootstrap_ci(da, db)
        bm, bl, bh = paired_bootstrap_ci(ba, bb)
        wins = sum(x > y + 1e-12 for x, y in zip(da, db))
        losses = sum(x < y - 1e-12 for x, y in zip(da, db))
        ties = len(da) - wins - losses
        summary["contrasts"][cname] = {
            "dice_diff": round(dm, 4), "dice_ci": [round(dl, 4), round(dh, 4)],
            "bf2_diff": round(bm, 4), "bf2_ci": [round(bl, 4), round(bh, 4)],
            "wins": wins, "ties": ties, "losses": losses,
        }
    for sname, lo, hi in (("small", 0.0, 0.10), ("medium", 0.10, 0.30), ("large", 0.30, 1.01)):
        sub = [r for r in rows if lo <= r["gt_frac"] < hi]
        summary["strata"][sname] = {"n": len(sub)}
        for m in ("otsu_blue", "cv_check_def", "cv_seed_def", "morph_acwe", "snpa_seed_only", "snpa_vcv"):
            summary["strata"][sname][m] = round(float(np.mean([r["methods"][m]["dice"] for r in sub])), 4) if sub else None
    if "budget" in rows[0]:
        summary["budget"] = {}
        for B in rows[0]["budget"]:
            summary["budget"][B] = {
                k: round(float(np.mean([r["budget"][B][k] for r in rows])), 4)
                for k in rows[0]["budget"][B]
            }
    return summary

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(ROOT / "data/cache_256"))
    ap.add_argument("--out-dir", default=str(ROOT / "results/classical"))
    ap.add_argument("--splits", nargs="+", default=["isic2017_test", "ph2", "isic2018_test"])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_summary = {}

    for split in args.splits:
        sdir = Path(args.cache_dir) / split
        imgs = sorted((sdir / "images").glob("*.png"))
        run_budget = (split == "isic2017_test")
        tasks = [(ip.stem, str(ip), str(sdir / "masks" / ip.name), run_budget) for ip in imgs]
        print(f"\n=== Running {split} (n={len(tasks)}, budget={run_budget}) ===", flush=True)
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=8) as ex:
            rows = list(ex.map(eval_image, tasks))
        dt = time.perf_counter() - t0
        (out_dir / f"{split}_rows.json").write_text(json.dumps(rows))
        sm = summarize_split(rows)
        all_summary[split] = sm
        print(f"Done {split} in {dt:.1f}s")
        print(f"{'Method':20s} | {'Dice':>7s} | {'IoU':>7s} | {'BF2':>7s} | {'Low':>4s} | {'MedIt':>5s} | {'1st%':>5s} | {'CPUms':>6s}")
        print("-" * 78)
        for m, v in sm["methods"].items():
            print(f"{m:20s} | {v['dice']:7.4f} | {v['iou']:7.4f} | {v['bf2']:7.4f} | {v['low_dice']:4d} | {v['med_iter']:5.1f} | {v['one_step_pct']:5.1f} | {v['med_cpu_ms']:6.1f}")
        print("Key contrasts:")
        for ck, cv in sm["contrasts"].items():
            print(f"  {ck:24s}: dDice={cv['dice_diff']:+.4f} {cv['dice_ci']} | dBF2={cv['bf2_diff']:+.4f} | W/T/L={cv['wins']}/{cv['ties']}/{cv['losses']}")
        (out_dir / "classical_summary.json").write_text(json.dumps(all_summary, indent=2))

if __name__ == "__main__":
    main()
