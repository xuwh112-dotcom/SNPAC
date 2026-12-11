#!/usr/bin/env python3
"""Run deduplication, matched-frontend/single-factor controls, plug-in refinement, validation sensitivity, and unified timing."""
import argparse, hashlib, json, os, sys, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(os.environ.get("SNVCV_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))
from run_classical_and_proposed import (
    detect_vignette, compute_lesion_saliency, norm01, select_best_component,
    snpa_vcv, score_pair, paired_bootstrap_ci,
)
from classical_baselines import otsu_1d, clean_lcc, run_morph_acwe, run_rsf_local_ac, run_adaptive_otsu_cv
from vendor.chan_vese import chan_vese as upstream_chan_vese

CACHE = ROOT / "data/cache_256"
RES_SOTA = ROOT / "results/sota"
OUT = ROOT / "results/controls"
OUT.mkdir(parents=True, exist_ok=True)
SPLITS = ("isic2017_test", "ph2", "isic2018_test")


def up256(m):
    return np.asarray(Image.fromarray(m.astype(bool)).resize((256, 256), Image.Resampling.NEAREST), dtype=bool)


def score_full(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    gt_area = int(np.count_nonzero(gt))
    pred_area = int(np.count_nonzero(pred))
    area_bias = (pred_area - gt_area) / max(gt_area, 1)

    bp = pred & ~ndi.binary_erosion(pred, structure=np.ones((3, 3)))
    bg = gt & ~ndi.binary_erosion(gt, structure=np.ones((3, 3)))
    if not bp.any() or not bg.any():
        eq = float(not bp.any() and not bg.any())
        return {
            "dice": dice, "iou": iou,
            "bf1": eq, "bf2": eq, "bf3": eq, "bf5": eq,
            "assd": 0.0 if eq else float("nan"),
            "hd95": 0.0 if eq else float("nan"),
            "area_bias": area_bias,
            "empty_pred": int(pred_area == 0),
        }
    dt_g = ndi.distance_transform_edt(~bg)
    dt_p = ndi.distance_transform_edt(~bp)
    d_p2g = dt_g[bp]
    d_g2p = dt_p[bg]
    bfs = {}
    for t in (1, 2, 3, 5):
        pr = float((d_p2g <= t).mean())
        rc = float((d_g2p <= t).mean())
        bfs[f"bf{t}"] = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
    all_d = np.concatenate([d_p2g, d_g2p])
    assd = float(0.5 * (d_p2g.mean() + d_g2p.mean()))
    hd95 = float(np.percentile(all_d, 95))
    return {
        "dice": dice, "iou": iou, **bfs,
        "assd": assd, "hd95": hd95,
        "area_bias": area_bias,
        "empty_pred": 0,
    }


def snpa_vcv_ext(feats, sal, init_mask, valid, mu=0.35, gamma=0.15, sigma_b=8.0,
                 lambda_bg=1.75, beta_center=0.20, dt=1.2, max_iter=120,
                 tau_mask=1e-3, patience=3, band_clip=8.0, eps_dirac=1.5,
                 stop_mode="mask", rms_tol=1e-3, use_p90_norm=True):
    H, W, C = feats.shape
    v = valid.astype(np.float64)
    M0 = (init_mask & valid).astype(np.float64)
    sdf = ndi.distance_transform_edt(init_mask & valid) - ndi.distance_transform_edt(~(init_mask & valid))
    phi = np.clip(sdf, -band_clip, band_clip)
    dist_b = np.abs(sdf)
    w_prior = 1.0 - np.exp(-(dist_b ** 2) / (2.0 * (sigma_b ** 2))) if (sigma_b > 0 and gamma > 0) else np.zeros_like(sdf)

    yy, xx = np.mgrid[:H, :W]
    r2 = ((yy - H / 2) / (0.5 * H)) ** 2 + ((xx - W / 2) / (0.5 * W)) ** 2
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

        if use_p90_norm:
            band = np.abs(phi) <= 2.0 * eps_dirac
            scale = float(np.percentile(np.abs(data_force[band]), 90)) if band.any() else 1.0
            scale = max(scale, 1e-3)
            data_norm = np.clip(data_force / scale, -2.0, 2.0)
        else:
            data_norm = data_force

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


def upstream_cv_maskstop(image, init_phi, mu=0.25, lambda1=1.0, lambda2=1.0,
                         dt=0.5, max_iter=120, tau_mask=1e-3, patience=3):
    phi = init_phi.astype(np.float64).copy()
    img = image.astype(np.float64)
    img = img - img.min()
    if img.max() > 0:
        img = img / img.max()
    eta = 1e-16
    prev_mask = phi > 0
    stable = 0
    for it in range(1, max_iter + 1):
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

        Hbin = (phi > 0).astype(np.float64)
        c1 = np.sum(img * Hbin) / (np.sum(Hbin) + 1e-8)
        c2 = np.sum(img * (1.0 - Hbin)) / (np.sum(1.0 - Hbin) + 1e-8)
        eta_data = -lambda1 * (img - c1) ** 2 + lambda2 * (img - c2) ** 2
        delta = 1.0 / (np.pi * (1.0 + phi**2))
        new_phi = phi + (dt * delta) * (mu * K + eta_data)
        phi = new_phi / (1.0 + mu * dt * delta * (C1 + C2 + C3 + C4))

        cur_mask = phi > 0
        inter = np.count_nonzero(cur_mask & prev_mask)
        denom = np.count_nonzero(cur_mask) + np.count_nonzero(prev_mask)
        delta_mask = 1.0 - (2.0 * inter / denom if denom > 0 else 1.0)
        if it >= 5 and delta_mask <= tau_mask:
            stable += 1
            if stable >= patience:
                break
        else:
            stable = 0
        prev_mask = cur_mask
    return (phi > 0), it


def compute_dhash(img_path):
    im = Image.open(img_path).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).ravel()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def run_dedup():
    print("\n=== [STAGE 1] Cross-Cohort Deduplication Check ===", flush=True)
    all_splits = ("isic2017_train", "isic2017_val", "isic2017_test", "ph2", "isic2018_test")
    records = {}
    for sp in all_splits:
        recs = []
        for p in sorted((CACHE / sp / "images").glob("*.png")):
            b = p.read_bytes()
            sha = hashlib.sha256(b).hexdigest()
            dh = compute_dhash(p)
            recs.append({"id": p.stem, "path": str(p), "sha": sha, "dhash": dh})
        records[sp] = recs
        print(f"  Indexed {sp}: {len(recs)} images", flush=True)

    report = {"counts": {sp: len(v) for sp, v in records.items()}, "pairs": {}}
    check_pairs = [
        ("isic2017_train", "isic2017_val"),
        ("isic2017_train", "isic2017_test"),
        ("isic2017_train", "isic2018_test"),
        ("isic2017_train", "ph2"),
        ("isic2017_val", "isic2017_test"),
        ("isic2017_val", "isic2018_test"),
        ("isic2017_val", "ph2"),
        ("isic2017_test", "isic2018_test"),
        ("isic2017_test", "ph2"),
        ("isic2018_test", "ph2"),
    ]
    for s1, s2 in check_pairs:
        r1, r2 = records[s1], records[s2]
        ids1 = {x["id"] for x in r1}
        ids2 = {x["id"] for x in r2}
        id_overlap = sorted(ids1 & ids2)

        sha1 = {x["sha"]: x["id"] for x in r1}
        sha_overlap = [(sha1[x["sha"]], x["id"]) for x in r2 if x["sha"] in sha1]

        h1 = np.array([x["dhash"] for x in r1], dtype=np.uint64)
        h2 = np.array([x["dhash"] for x in r2], dtype=np.uint64)
        near_dups = []
        for i, hv in enumerate(h2):
            xor = h1 ^ hv
            x = xor.copy()
            c = np.zeros_like(x, dtype=np.uint8)
            for _ in range(64):
                c += (x & 1).astype(np.uint8)
                x >>= 1
            hits = np.where(c <= 4)[0]
            if len(hits) > 0:
                img2 = np.asarray(Image.open(r2[i]["path"]).convert("RGB"), dtype=np.float32) / 255.0
                for j in hits:
                    img1 = np.asarray(Image.open(r1[j]["path"]).convert("RGB"), dtype=np.float32) / 255.0
                    mae = float(np.mean(np.abs(img1 - img2)))
                    if mae < 0.03:
                        near_dups.append({"a": r1[j]["id"], "b": r2[i]["id"], "hamming": int(c[j]), "mae": round(mae, 5)})
        report["pairs"][f"{s1}_vs_{s2}"] = {
            "id_overlap_n": len(id_overlap),
            "id_overlap_sample": id_overlap[:10],
            "sha_overlap_n": len(sha_overlap),
            "near_dup_n": len(near_dups),
            "near_dups": near_dups[:20],
        }
        print(f"  {s1:15s} vs {s2:15s} | ID={len(id_overlap):3d} | SHA={len(sha_overlap):3d} | NearDup(dHash<=4,MAE<0.03)={len(near_dups):3d}", flush=True)

    (OUT / "dedup_report.json").write_text(json.dumps(report, indent=2))
    return report


def eval_controls_one(task):
    cid, ip, mp, run_budget = task
    rgb256_u8 = np.asarray(Image.open(ip).convert("RGB"))
    gt = np.asarray(Image.open(mp).convert("L")) >= 128

    rgb128 = np.asarray(Image.fromarray(rgb256_u8).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0
    blue = ndi.gaussian_filter(rgb128[:, :, 2], sigma=1.0, mode="reflect")
    m_otsu = blue <= otsu_1d(blue.ravel())

    valid = detect_vignette(rgb128)
    lab, sal = compute_lesion_saliency(rgb128, valid)
    f_sal_lab = np.stack([sal, norm01(lab[:, :, 0], valid), norm01(lab[:, :, 1], valid), norm01(lab[:, :, 2], valid)], axis=-1)
    m_seed = select_best_component((sal >= otsu_1d(sal[valid])) & valid, sal, valid)

    bg_mask = valid & (~m_seed)
    bg_fill = float(np.median(sal[bg_mask])) if bg_mask.any() else float(np.median(sal[valid]))
    sal_v = np.where(valid, sal, bg_fill)
    sdf_seed = ndi.distance_transform_edt(m_seed) - ndi.distance_transform_edt(~m_seed)

    res = {"id": cid, "methods": {}}

    def rec(name, pred256, it):
        d, j, b = score_pair(pred256, gt)
        res["methods"][name] = {"dice": d, "iou": j, "bf2": b, "iter": int(it)}

    m = run_morph_acwe(sal_v, m_seed, num_iter=100, smoothing=1)[0]
    if m.any() and (~m).any() and sal[m & valid].mean() < sal[(~m) & valid].mean():
        m = ~m
    rec("mf_morph_acwe", up256(select_best_component(m, sal, valid)), 100)

    m, it = run_rsf_local_ac(sal_v, m_seed, sigma=6.0, mu=0.20, dt=0.2, max_iter=120)
    if m.any() and (~m).any() and sal[m & valid].mean() < sal[(~m) & valid].mean():
        m = ~m
    rec("mf_rsf_local", up256(select_best_component(m, sal, valid)), it)

    m, _, e = upstream_chan_vese(sal_v, mu=0.25, lambda1=1, lambda2=1, tol=1e-3, max_num_iter=500, dt=0.5, init_level_set=sdf_seed, extended_output=True)
    if m.any() and (~m).any() and sal[m & valid].mean() < sal[(~m) & valid].mean():
        m = ~m
    rec("mf_cv_unit_def", up256(select_best_component(m, sal, valid)), len(e))

    m, it = upstream_cv_maskstop(sal_v, sdf_seed, mu=0.25, lambda1=1, lambda2=1, dt=0.5, max_iter=120)
    if m.any() and (~m).any() and sal[m & valid].mean() < sal[(~m) & valid].mean():
        m = ~m
    rec("mf_cv_unit_maskstop", up256(select_best_component(m, sal, valid)), it)

    sdf_otsu_unit = ndi.distance_transform_edt(m_otsu) - ndi.distance_transform_edt(~m_otsu)
    for tag, tol in (("def", 1e-3), ("tight", 1e-5)):
        m, _, e = upstream_chan_vese(blue, mu=0.25, lambda1=1, lambda2=1, tol=tol, max_num_iter=500, dt=0.5, init_level_set=sdf_otsu_unit, extended_output=True)
        if m.any() and (~m).any() and blue[m].mean() > blue[~m].mean():
            m = ~m
        rec(f"cv_otsu_unitsdf_{tag}", up256(clean_lcc(m)), len(e))

    yy, xx = np.ogrid[:128, :128]
    dist_c = np.sqrt((xx - 63.0)**2 + (yy - 63.0)**2)
    disk_unit_sdf = 40.0 - dist_c
    m, _, e = upstream_chan_vese(blue, mu=0.25, lambda1=1, lambda2=1, tol=1e-3, max_num_iter=500, dt=0.5, init_level_set=disk_unit_sdf, extended_output=True)
    if m.any() and (~m).any() and blue[m].mean() > blue[~m].mean():
        m = ~m
    rec("cv_disk_unitsdf_def", up256(clean_lcc(m)), len(e))

    m, it = snpa_vcv_ext(f_sal_lab, sal, m_seed, valid, mu=0.35, gamma=0.15, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, stop_mode="mask", use_p90_norm=False)
    rec("snpa_no_p90", up256(select_best_component(m, sal, valid)), it)

    disk_m = dist_c <= 40.0
    m, it = snpa_vcv_ext(f_sal_lab, sal, disk_m, valid, mu=0.35, gamma=0.0, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, dt=1.5, stop_mode="rms", rms_tol=1e-3)
    rec("snpa_disk_rms", up256(select_best_component(m, sal, valid)), it)

    m_snpa, it_snpa = snpa_vcv(f_sal_lab, sal, m_seed, valid, mu=0.35, gamma=0.15, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, stop_mode="mask")
    p_snpa = up256(select_best_component(m_snpa, sal, valid))
    p_seed = up256(m_seed)
    res["full_metrics"] = {
        "snpa_seed": score_full(p_seed, gt),
        "snpa_vcv": score_full(p_snpa, gt),
    }

    if run_budget:
        res["budget_noanc"] = {}
        for B in (10, 25, 50, 100, 200, 500):
            m_na, _ = snpa_vcv(f_sal_lab, sal, m_seed, valid, mu=0.35, gamma=0.0, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, max_iter=B, stop_mode="fixed")
            dna, _, bna = score_pair(up256(select_best_component(m_na, sal, valid)), gt)
            m_fu, _ = snpa_vcv(f_sal_lab, sal, m_seed, valid, mu=0.35, gamma=0.15, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, max_iter=B, stop_mode="fixed")
            dfu, _, bfu = score_pair(up256(select_best_component(m_fu, sal, valid)), gt)
            res["budget_noanc"][str(B)] = {"noanc_d": dna, "noanc_bf": bna, "full_d": dfu, "full_bf": bfu}

    return res


def agg_full_metrics(ms_list):
    out = {}
    for k in ("dice", "iou", "bf1", "bf2", "bf3", "bf5", "area_bias"):
        out[k] = round(float(np.mean([m[k] for m in ms_list])), 4)
    for k in ("assd", "hd95"):
        vals = [m[k] for m in ms_list if not np.isnan(m[k])]
        out[k] = round(float(np.mean(vals)), 2) if vals else None
    out["low_dice"] = int(sum(m["dice"] < 0.5 for m in ms_list))
    out["empty_n"] = int(sum(m["empty_pred"] for m in ms_list))
    return out


def run_controls():
    print("\n=== [STAGE 2] Matched-Frontend, Single-Factor D1/D2, Long-Budget NoAnchor & Boundary Metrics ===", flush=True)
    summary = {}
    for split in SPLITS:
        sdir = CACHE / split
        imgs = sorted((sdir / "images").glob("*.png"))
        run_budget = (split == "isic2017_test")
        tasks = [(ip.stem, str(ip), str(sdir / "masks" / ip.name), run_budget) for ip in imgs]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=8) as ex:
            rows = list(ex.map(eval_controls_one, tasks))
        dt = time.perf_counter() - t0
        sm = {"n": len(rows), "methods": {}, "contrasts_vs_snpa": {}, "full_metrics": {}}
        snpa_ds = [r["full_metrics"]["snpa_vcv"]["dice"] for r in rows]
        snpa_bs = [r["full_metrics"]["snpa_vcv"]["bf2"] for r in rows]

        for m in rows[0]["methods"]:
            ds = [r["methods"][m]["dice"] for r in rows]
            js = [r["methods"][m]["iou"] for r in rows]
            bs = [r["methods"][m]["bf2"] for r in rows]
            its = [r["methods"][m]["iter"] for r in rows]
            cap_val = 120 if (m.startswith("snpa") or m.endswith("maskstop") or m == "mf_rsf_local") else (100 if m == "mf_morph_acwe" else 500)
            sm["methods"][m] = {
                "dice": round(float(np.mean(ds)), 4),
                "iou": round(float(np.mean(js)), 4),
                "bf2": round(float(np.mean(bs)), 4),
                "low_dice": int(sum(x < 0.5 for x in ds)),
                "med_iter": round(float(np.median(its)), 1),
                "one_step_pct": round(100.0 * sum(x == 1 for x in its) / len(its), 1),
                "cap_hit_pct": round(100.0 * sum(x >= cap_val for x in its) / len(its), 1),
            }
            dm, dl, dh = paired_bootstrap_ci(snpa_ds, ds)
            bm, bl, bh = paired_bootstrap_ci(snpa_bs, bs)
            sm["contrasts_vs_snpa"][m] = {
                "dice_diff": round(dm, 4), "dice_ci": [round(dl, 4), round(dh, 4)],
                "bf2_diff": round(bm, 4), "bf2_ci": [round(bl, 4), round(bh, 4)],
            }
        for fk in ("snpa_seed", "snpa_vcv"):
            sm["full_metrics"][fk] = agg_full_metrics([r["full_metrics"][fk] for r in rows])

        if run_budget:
            sm["budget_noanc"] = {}
            for B in rows[0]["budget_noanc"]:
                sm["budget_noanc"][B] = {
                    k: round(float(np.mean([r["budget_noanc"][B][k] for r in rows])), 4)
                    for k in rows[0]["budget_noanc"][B]
                }
        summary[split] = sm
        print(f"\n  [{split}] done in {dt:.1f}s (SNPA-VCV Dice={sm['full_metrics']['snpa_vcv']['dice']:.4f}, BF2={sm['full_metrics']['snpa_vcv']['bf2']:.4f}, HD95={sm['full_metrics']['snpa_vcv']['hd95']}, ASSD={sm['full_metrics']['snpa_vcv']['assd']}, Bias={sm['full_metrics']['snpa_vcv']['area_bias']:+.4f})", flush=True)
        for m, v in sm["methods"].items():
            c = sm["contrasts_vs_snpa"][m]
            print(f"    {m:22s} | Dice={v['dice']:.4f} (SNPA {c['dice_diff']:+.4f} {c['dice_ci']}) | BF2={v['bf2']:.4f} | Low={v['low_dice']:3d} | MedIt={v['med_iter']:5.1f} | 1st={v['one_step_pct']:5.1f}%", flush=True)
        if run_budget:
            print("    Long-budget NoAnchor vs Full (ISIC 2017):", flush=True)
            for B, bv in sm["budget_noanc"].items():
                print(f"      B={int(B):3d}: Full Dice={bv['full_d']:.4f} BF2={bv['full_bf']:.4f} | NoAnc Dice={bv['noanc_d']:.4f} BF2={bv['noanc_bf']:.4f} | Diff(Full-NoAnc)={bv['full_d']-bv['noanc_d']:+.4f}", flush=True)

    (OUT / "controls_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def plugin_one(task):
    split, model, cid = task
    ip = CACHE / split / "images" / f"{cid}.png"
    mp = CACHE / split / "masks" / f"{cid}.png"
    pp = RES_SOTA / "probs" / model / split / f"{cid}.png"
    rgb256 = np.asarray(Image.open(ip).convert("RGB"))
    gt = np.asarray(Image.open(mp).convert("L")) >= 128
    pr256 = np.asarray(Image.open(pp).convert("L")) >= 128

    t0 = time.perf_counter()
    rgb128 = np.asarray(Image.fromarray(rgb256).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0
    m0 = np.asarray(Image.fromarray(pr256).resize((128, 128), Image.Resampling.NEAREST), dtype=bool)
    valid = detect_vignette(rgb128)
    lab, sal = compute_lesion_saliency(rgb128, valid)
    f_sal_lab = np.stack([sal, norm01(lab[:, :, 0], valid), norm01(lab[:, :, 1], valid), norm01(lab[:, :, 2], valid)], axis=-1)
    t_pre = time.perf_counter() - t0

    p_pp = up256(select_best_component(m0, sal, valid))

    t1 = time.perf_counter()
    m_ref, it_ref = snpa_vcv(f_sal_lab, sal, m0, valid, mu=0.25, gamma=0.50, sigma_b=4.0, lambda_bg=1.5, beta_center=0.0, max_iter=30, stop_mode="mask")
    p_ref = up256(select_best_component(m_ref, sal, valid))
    t_ev = time.perf_counter() - t1

    m_na, it_na = snpa_vcv(f_sal_lab, sal, m0, valid, mu=0.25, gamma=0.0, sigma_b=4.0, lambda_bg=1.5, beta_center=0.0, max_iter=30, stop_mode="mask")
    p_na = up256(select_best_component(m_na, sal, valid))

    return {
        "base_raw": score_full(pr256, gt),
        "base_pp": score_full(p_pp, gt),
        "ref_full": score_full(p_ref, gt),
        "ref_noanc": score_full(p_na, gt),
        "it_ref": int(it_ref),
        "it_na": int(it_na),
        "pre_ms": t_pre * 1000.0,
        "ev_ms": t_ev * 1000.0,
    }


def run_plugin_full():
    print("\n=== [STAGE 3] Full 5-Model Plug-in Rigor (Matched PP + NoAnchor + Multi-Tol BF/HD95/ASSD) ===", flush=True)
    models = ["ege_unet", "unet", "deeplabv3_r50", "convnext_unet", "swin_unet"]
    out = {}
    for model in models:
        if not (RES_SOTA / "probs" / model / "isic2017_test").exists():
            print(f"  [SKIP] {model} probs not found", flush=True)
            continue
        out[model] = {}
        for split in SPLITS:
            cids = sorted(p.stem for p in (RES_SOTA / "probs" / model / split).glob("*.png"))
            with ProcessPoolExecutor(max_workers=8) as ex:
                rows = list(ex.map(plugin_one, [(split, model, c) for c in cids]))
            entry = {}
            for k in ("base_raw", "base_pp", "ref_full", "ref_noanc"):
                entry[k] = agg_full_metrics([r[k] for r in rows])
            def add_c(cname, ka, kb):
                da = [r[ka]["dice"] for r in rows]; db = [r[kb]["dice"] for r in rows]
                ba = [r[ka]["bf2"] for r in rows]; bb = [r[kb]["bf2"] for r in rows]
                dm, dl, dh = paired_bootstrap_ci(da, db)
                bm, bl, bh = paired_bootstrap_ci(ba, bb)
                entry[cname] = {
                    "d_dice": round(dm, 4), "d_dice_ci": [round(dl, 4), round(dh, 4)],
                    "d_bf2": round(bm, 4), "d_bf2_ci": [round(bl, 4), round(bh, 4)],
                }
            add_c("ref_vs_raw", "ref_full", "base_raw")
            add_c("ref_vs_pp", "ref_full", "base_pp")
            add_c("ref_vs_noanc", "ref_full", "ref_noanc")
            add_c("pp_vs_raw", "base_pp", "base_raw")
            entry["med_iter_ref"] = round(float(np.median([r["it_ref"] for r in rows])), 1)
            entry["med_iter_noanc"] = round(float(np.median([r["it_na"] for r in rows])), 1)
            out[model][split] = entry
            r_raw = entry["base_raw"]; r_pp = entry["base_pp"]; r_fu = entry["ref_full"]; r_na = entry["ref_noanc"]
            print(
                f"  {model:13s} | {split:13s} | Dice: raw={r_raw['dice']:.4f} pp={r_pp['dice']:.4f} ref={r_fu['dice']:.4f} noAnc={r_na['dice']:.4f} (Full-NoAnc={entry['ref_vs_noanc']['d_dice']:+.4f}) "
                f"| BF2: raw={r_raw['bf2']:.4f} pp={r_pp['bf2']:.4f} ref={r_fu['bf2']:.4f} noAnc={r_na['bf2']:.4f} "
                f"| HD95: {r_raw['hd95']}->{r_fu['hd95']} | Bias: {r_raw['area_bias']:+.3f}->{r_fu['area_bias']:+.3f}",
                flush=True,
            )
    (OUT / "plugin_full_summary.json").write_text(json.dumps(out, indent=2))
    return out


def eval_val_cfg(task):
    cid, ip, mp, kw = task
    rgb256 = np.asarray(Image.open(ip).convert("RGB"))
    gt = np.asarray(Image.open(mp).convert("L")) >= 128
    rgb128 = np.asarray(Image.fromarray(rgb256).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0
    valid = detect_vignette(rgb128)
    lab, sal = compute_lesion_saliency(rgb128, valid)
    f_sal_lab = np.stack([sal, norm01(lab[:, :, 0], valid), norm01(lab[:, :, 1], valid), norm01(lab[:, :, 2], valid)], axis=-1)
    m_seed = select_best_component((sal >= otsu_1d(sal[valid])) & valid, sal, valid)
    m, it = snpa_vcv(f_sal_lab, sal, m_seed, valid, **kw)
    d, j, b = score_pair(up256(select_best_component(m, sal, valid)), gt)
    return d, j, b, it


def run_val_sensitivity():
    print("\n=== [STAGE 4] ISIC 2017 Val (n=150) 1D Hyperparameter Sensitivity ===", flush=True)
    sdir = CACHE / "isic2017_val"
    imgs = sorted((sdir / "images").glob("*.png"))
    base_kw = dict(mu=0.35, gamma=0.15, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, tau_mask=1e-3, stop_mode="mask")
    sweeps = {
        "mu": [0.15, 0.25, 0.35, 0.50],
        "lambda_bg": [1.0, 1.5, 1.75, 2.0],
        "gamma": [0.0, 0.15, 0.30, 0.50],
        "tau_mask": [5e-4, 1e-3, 2e-3, 5e-3],
    }
    out = {}
    for pname, vals in sweeps.items():
        out[pname] = []
        for v in vals:
            kw = dict(base_kw); kw[pname] = v
            tasks = [(ip.stem, str(ip), str(sdir / "masks" / ip.name), kw) for ip in imgs]
            with ProcessPoolExecutor(max_workers=8) as ex:
                res = list(ex.map(eval_val_cfg, tasks))
            rec = {
                "value": v,
                "dice": round(float(np.mean([x[0] for x in res])), 4),
                "iou": round(float(np.mean([x[1] for x in res])), 4),
                "bf2": round(float(np.mean([x[2] for x in res])), 4),
                "med_iter": round(float(np.median([x[3] for x in res])), 1),
            }
            out[pname].append(rec)
            print(f"  {pname:10s}={str(v):6s} -> Val Dice={rec['dice']:.4f} BF2={rec['bf2']:.4f} MedIt={rec['med_iter']:.1f}", flush=True)
    (OUT / "val_sensitivity.json").write_text(json.dumps(out, indent=2))
    return out


def med_iqr(arr):
    a = np.asarray(arr, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(a)), 2),
        "q25_ms": round(float(np.percentile(a, 25)), 2),
        "q75_ms": round(float(np.percentile(a, 75)), 2),
        "iqr_ms": round(float(np.percentile(a, 75) - np.percentile(a, 25)), 2),
        "mean_ms": round(float(np.mean(a)), 2),
    }


def run_timing():
    print("\n=== [STAGE 5] Unified Single-Threaded Wall-Clock CPU & Pure GPU Timing ===", flush=True)
    import torch
    from train_sota_models import build_model, MEAN, STD
    from train_egeunet import EGEUNet

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    timing = {"host": "Intel Xeon E5-2686 v4 + NVIDIA RTX 2080 Ti", "threads": 1, "n_images": 100, "classical": {}, "deep_cpu": {}, "deep_gpu": {}}

    for sp in ("isic2017_test", "isic2018_test"):
        imgs_all = sorted((CACHE / sp / "images").glob("*.png"))
        idx = np.linspace(0, len(imgs_all) - 1, 100, dtype=int)
        sample_imgs = [np.asarray(Image.open(imgs_all[i]).convert("RGB")) for i in idx]
        for rgb in sample_imgs[:3]:
            r128 = np.asarray(Image.fromarray(rgb).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0
            _ = detect_vignette(r128)

        times = {k: [] for k in (
            "otsu_blue", "cv_check_def", "cv_disk_def", "cv_seed_def", "cv_seed_tight",
            "morph_acwe", "rsf_local", "adaptive_otsu_cv",
            "snpa_seed_only", "snpa_vcv", "snpa_rms_stop", "plugin_snpa_total", "plugin_snpa_evo_only"
        )}
        prob_dir = RES_SOTA / "probs" / "swin_unet" / sp
        sample_prs = [np.asarray(Image.open(prob_dir / f"{imgs_all[i].stem}.png").convert("L")) >= 128 for i in idx]

        for rgb, pr256 in zip(sample_imgs, sample_prs):
            t0 = time.perf_counter()
            rgb128 = np.asarray(Image.fromarray(rgb).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0
            blue = ndi.gaussian_filter(rgb128[:, :, 2], sigma=1.0, mode="reflect")
            t_blue = time.perf_counter() - t0

            t0 = time.perf_counter()
            m_otsu = blue <= otsu_1d(blue.ravel())
            _ = up256(clean_lcc(m_otsu))
            times["otsu_blue"].append((t_blue + time.perf_counter() - t0) * 1000.0)

            init_otsu_sdf = (ndi.distance_transform_edt(m_otsu) - ndi.distance_transform_edt(~m_otsu)) / 64.0

            for kname, iarg, tol in (
                ("cv_check_def", "checkerboard", 1e-3),
                ("cv_disk_def", "disk", 1e-3),
                ("cv_seed_def", init_otsu_sdf, 1e-3),
                ("cv_seed_tight", init_otsu_sdf, 1e-5),
            ):
                t0 = time.perf_counter()
                m, _, _ = upstream_chan_vese(blue, mu=0.25, lambda1=1, lambda2=1, tol=tol, max_num_iter=500, dt=0.5, init_level_set=iarg, extended_output=True)
                if m.any() and (~m).any() and blue[m].mean() > blue[~m].mean(): m = ~m
                _ = up256(clean_lcc(m))
                times[kname].append((t_blue + time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            m, _ = run_morph_acwe(blue, m_otsu, num_iter=100, smoothing=1)
            _ = up256(clean_lcc(m))
            times["morph_acwe"].append((t_blue + time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            m, _ = run_rsf_local_ac(blue, m_otsu, sigma=6.0, mu=0.20, dt=0.2, max_iter=120)
            _ = up256(clean_lcc(m))
            times["rsf_local"].append((t_blue + time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            m, _ = run_adaptive_otsu_cv(rgb128, upstream_chan_vese)
            _ = up256(clean_lcc(m))
            times["adaptive_otsu_cv"].append((t_blue + time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            rgb128_s = np.asarray(Image.fromarray(rgb).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0
            valid = detect_vignette(rgb128_s)
            lab, sal = compute_lesion_saliency(rgb128_s, valid)
            f_sal_lab = np.stack([sal, norm01(lab[:, :, 0], valid), norm01(lab[:, :, 1], valid), norm01(lab[:, :, 2], valid)], axis=-1)
            m_seed = select_best_component((sal >= otsu_1d(sal[valid])) & valid, sal, valid)
            t_sp = time.perf_counter() - t0
            _ = up256(m_seed)
            times["snpa_seed_only"].append(t_sp * 1000.0)

            t0 = time.perf_counter()
            m, _ = snpa_vcv(f_sal_lab, sal, m_seed, valid, mu=0.35, gamma=0.15, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, stop_mode="mask")
            _ = up256(select_best_component(m, sal, valid))
            times["snpa_vcv"].append((t_sp + time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            m, _ = snpa_vcv(f_sal_lab, sal, m_seed, valid, mu=0.35, gamma=0.15, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, stop_mode="rms", rms_tol=1e-3)
            _ = up256(select_best_component(m, sal, valid))
            times["snpa_rms_stop"].append((t_sp + time.perf_counter() - t0) * 1000.0)

            t_p0 = time.perf_counter()
            rgb128_p = np.asarray(Image.fromarray(rgb).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0
            m0_p = np.asarray(Image.fromarray(pr256).resize((128, 128), Image.Resampling.NEAREST), dtype=bool)
            valid_p = detect_vignette(rgb128_p)
            lab_p, sal_p = compute_lesion_saliency(rgb128_p, valid_p)
            f_p = np.stack([sal_p, norm01(lab_p[:, :, 0], valid_p), norm01(lab_p[:, :, 1], valid_p), norm01(lab_p[:, :, 2], valid_p)], axis=-1)
            t_e0 = time.perf_counter()
            m_r, _ = snpa_vcv(f_p, sal_p, m0_p, valid_p, mu=0.25, gamma=0.50, sigma_b=4.0, lambda_bg=1.5, beta_center=0.0, max_iter=30, stop_mode="mask")
            _ = up256(select_best_component(m_r, sal_p, valid_p))
            t_e1 = time.perf_counter()
            times["plugin_snpa_total"].append((t_e1 - t_p0) * 1000.0)
            times["plugin_snpa_evo_only"].append((t_e1 - t_e0) * 1000.0)

        timing["classical"][sp] = {k: med_iqr(v) for k, v in times.items()}
        print(f"\n  [CPU 1-thread wall-clock | {sp}]", flush=True)
        for k, v in timing["classical"][sp].items():
            print(f"    {k:22s}: median={v['median_ms']:7.2f} ms (IQR {v['q25_ms']:.2f}-{v['q75_ms']:.2f})", flush=True)

    imgs_17 = sorted((CACHE / "isic2017_test/images").glob("*.png"))
    idx30 = np.linspace(0, len(imgs_17) - 1, 30, dtype=int)
    real_imgs_30 = [np.asarray(Image.open(imgs_17[i]).convert("RGB")) for i in idx30]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for mname in ("ege_unet", "unet", "deeplabv3_r50", "convnext_unet", "swin_unet"):
        ckpt = RES_SOTA / f"{mname}_best.pt"
        if not ckpt.exists():
            continue
        model = EGEUNet(num_classes=1, input_channels=3, c_list=(8, 16, 24, 32, 48, 64), gt_ds=True) if mname == "ege_unet" else build_model(mname)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model.eval()

        with torch.no_grad():
            for rgb in real_imgs_30[:3]:
                x = torch.from_numpy(((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None])
                _ = (torch.sigmoid(model(x)) >= 0.5)
            cpu_ms_list = []
            for rgb in real_imgs_30:
                t0 = time.perf_counter()
                x = torch.from_numpy(((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None])
                _ = (torch.sigmoid(model(x)) >= 0.5).squeeze().numpy()
                cpu_ms_list.append((time.perf_counter() - t0) * 1000.0)
        timing["deep_cpu"][mname] = med_iqr(cpu_ms_list)

        model_gpu = model.to(device).eval()
        x1 = torch.randn(1, 3, 256, 256, device=device)
        x32 = torch.randn(32, 3, 256, 256, device=device)
        with torch.no_grad():
            for _ in range(10):
                with torch.cuda.amp.autocast():
                    _ = torch.sigmoid(model_gpu(x1))
            torch.cuda.synchronize()
            g1 = []
            for _ in range(50):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.cuda.amp.autocast():
                    _ = torch.sigmoid(model_gpu(x1))
                torch.cuda.synchronize()
                g1.append((time.perf_counter() - t0) * 1000.0)

            for _ in range(5):
                with torch.cuda.amp.autocast():
                    _ = torch.sigmoid(model_gpu(x32))
            torch.cuda.synchronize()
            g32 = []
            for _ in range(30):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.cuda.amp.autocast():
                    _ = torch.sigmoid(model_gpu(x32))
                torch.cuda.synchronize()
                g32.append((time.perf_counter() - t0) * 1000.0 / 32.0)

        timing["deep_gpu"][mname] = {"batch1": med_iqr(g1), "batch32_per_img": med_iqr(g32)}
        print(
            f"  [DEEP {mname:13s}] 1-thread CPU={timing['deep_cpu'][mname]['median_ms']:7.2f} ms (IQR {timing['deep_cpu'][mname]['q25_ms']:.1f}-{timing['deep_cpu'][mname]['q75_ms']:.1f}) "
            f"| GPU b1={timing['deep_gpu'][mname]['batch1']['median_ms']:5.2f} ms | GPU b32/img={timing['deep_gpu'][mname]['batch32_per_img']['median_ms']:5.2f} ms",
            flush=True,
        )
        del model_gpu, model
        torch.cuda.empty_cache()

    (OUT / "timing_unified.json").write_text(json.dumps(timing, indent=2))
    return timing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["dedup", "controls", "plugin", "val", "timing"])
    args = ap.parse_args()
    for st in args.stages:
        if st == "dedup": run_dedup()
        elif st == "controls": run_controls()
        elif st == "plugin": run_plugin_full()
        elif st == "val": run_val_sensitivity()
        elif st == "timing": run_timing()
        else: raise ValueError(st)


if __name__ == "__main__":
    main()
