#!/usr/bin/env python3
"""Generate LaTeX result macros and paper figures from saved JSON summaries."""
import argparse, json, os, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
from matplotlib.transforms import Bbox

ROOT = Path(os.environ.get("SNVCV_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "src"))


CACHE = ROOT / "data/cache_256"
RES_DIR = ROOT / "results"
RES_CLS = RES_DIR / "classical" if (RES_DIR / "classical").exists() else RES_DIR
RES_SOTA = RES_DIR / "sota" if (RES_DIR / "sota").exists() else RES_DIR
RES_CTRL = RES_DIR / "controls" if (RES_DIR / "controls").exists() else RES_DIR
OUT_ART = RES_DIR
OUT_FIG = OUT_ART / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)

C_SNPA, C_SNPA_LIGHT = "#059669", "#6EE7B7"
C_CV, C_CV_LIGHT, C_CV_DARK = "#DC2626", "#F87171", "#991B1B"
C_GRAY, C_SLATE = "#6B7280", "#475569"
C_BLUE, C_BLUE_DARK, C_BLUE_LIGHT = "#0EA5E9", "#0284C7", "#7DD3FC"
C_DEEP = "#6D28D9"
C_DEEP_SHADES = ["#C4B5FD", "#A78BFA", "#8B5CF6", "#6D28D9", "#4C1D95"]
K_GT, K_OTSU, K_CV, K_MORPH, K_SNPA, K_SWIN = "#06B6D4", "#F97316", "#EF4444", "#3B82F6", "#22C55E", "#A855F7"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 11.5,
    "axes.titlesize": 12.2,
    "axes.labelsize": 11.5,
    "legend.fontsize": 10.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SPLITS = ("isic2017_test", "ph2", "isic2018_test")


def f3(v, signed=False):
    q = Decimal(str(round(float(v), 6))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return f"{q:+}" if signed else f"{q}"


def fmt_signed(v, digits=4):
    s = f"{abs(v):.{digits}f}"
    return f"\\ensuremath{{-{s}}}" if v < 0 else f"+{s}"


def fmt_ci(ci, digits=4):
    lo = f"\\ensuremath{{-{abs(ci[0]):.{digits}f}}}" if ci[0] < 0 else f"{ci[0]:.{digits}f}"
    hi = f"\\ensuremath{{-{abs(ci[1]):.{digits}f}}}" if ci[1] < 0 else f"{ci[1]:.{digits}f}"
    return f"[{lo}, {hi}]"


def fmt_int_comma(n):
    return f"{int(n):,}".replace(",", "{,}")


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def line_handle(color, label, lw=2.2, ls="-"):
    return Line2D([], [], color=color, lw=lw, ls=ls, label=label)


def load_all_json():
    cls_sum = json.loads((RES_CLS / "classical_summary.json").read_text())
    sota_sum = json.loads((RES_SOTA / "sota_summary.json").read_text())
    ctrl_sum = json.loads((RES_CTRL / "controls_summary.json").read_text())
    plug_sum = json.loads((RES_CTRL / "plugin_full_summary.json").read_text())
    tim_sum = json.loads((RES_CTRL / "timing_unified.json").read_text())
    dedup_sum = json.loads((RES_CTRL / "dedup_report.json").read_text())
    val_sum = json.loads((RES_CTRL / "val_sensitivity.json").read_text())
    return cls_sum, sota_sum, ctrl_sum, plug_sum, tim_sum, dedup_sum, val_sum


def write_macros(cls_sum, sota_sum, ctrl_sum, plug_sum, tim_sum, dedup_sum, val_sum):
    lines = ["% Auto-generated from saved experiment summaries."]
    split_tag = {"isic2017_test": "ISICSev", "ph2": "PHTwo", "isic2018_test": "ISICEight"}
    meth_tag = {
        "otsu_blue": "Otsu", "cv_check_def": "CVCheckDef", "cv_disk_def": "CVDiskDef", "cv_seed_def": "CVSeedDef",
        "cv_check_tight": "CVCheckTight", "cv_disk_tight": "CVDiskTight", "cv_seed_tight": "CVSeedTight",
        "morph_acwe": "Morph", "rsf_local": "RSF", "adaptive_otsu_cv": "AdaptOtsu", "snpa_seed_only": "SNPASeed",
        "snpa_vcv": "SNPA", "snpa_sym": "SNPASym", "snpa_noanc": "SNPANoAnc", "snpa_rms_stop": "SNPARMS", "snpa_disk": "SNPADisk",
    }

    total_test = sum(cls_sum[sp]["n"] for sp in SPLITS)
    lines.append(f"\\newcommand{{\\NTotalTest}}{{{fmt_int_comma(total_test)}}}")
    lines.append(f"\\newcommand{{\\NTrain}}{{{fmt_int_comma(dedup_sum['counts']['isic2017_train'])}}}")
    lines.append(f"\\newcommand{{\\NVal}}{{{fmt_int_comma(dedup_sum['counts']['isic2017_val'])}}}")

    for sp, stag in split_tag.items():
        sm = cls_sum[sp]
        lines.append(f"\\newcommand{{\\N{stag}}}{{{fmt_int_comma(sm['n'])}}}")
        for m, mtag in meth_tag.items():
            v = sm["methods"][m]
            lines.append(f"\\newcommand{{\\{stag}{mtag}Dice}}{{{v['dice']:.4f}}}")
            lines.append(f"\\newcommand{{\\{stag}{mtag}IoU}}{{{v['iou']:.4f}}}")
            lines.append(f"\\newcommand{{\\{stag}{mtag}BF}}{{{v['bf2']:.4f}}}")
            lines.append(f"\\newcommand{{\\{stag}{mtag}Low}}{{{v['low_dice']}}}")
            it_str = f"{int(round(v['med_iter']))}" if abs(v['med_iter'] - round(v['med_iter'])) < 0.05 else f"{v['med_iter']:.1f}"
            lines.append(f"\\newcommand{{\\{stag}{mtag}Iter}}{{{it_str}}}")
            lines.append(f"\\newcommand{{\\{stag}{mtag}OnePct}}{{{v['one_step_pct']:.1f}}}")
            lines.append(f"\\newcommand{{\\{stag}{mtag}CapPct}}{{{v['cap_hit_pct']:.1f}}}")
            lines.append(f"\\newcommand{{\\{stag}{mtag}CPU}}{{{v['med_cpu_ms']:.1f}}}")

        ctag_map = {
            "cv_seed_vs_check_def": "CVSeedCheck", "cv_seed_vs_otsu_def": "CVSeedOtsu", "snpa_vs_cv_seed_def": "SNPAVsCVSeed",
            "snpa_vs_otsu_blue": "SNPAVsOtsu", "snpa_vs_own_seed": "SNPAVsOwnSeed", "snpa_vs_morph": "SNPAVsMorph",
            "snpa_vs_rsf": "SNPAVsRSF", "snpa_vs_adaptive_otsu": "SNPAVsAdapt",
        }
        for ck, ctag in ctag_map.items():
            cv = sm["contrasts"][ck]
            lines.append(f"\\newcommand{{\\{stag}{ctag}DDice}}{{{fmt_signed(cv['dice_diff'])}}}")
            lines.append(f"\\newcommand{{\\{stag}{ctag}DDiceCI}}{{{fmt_ci(cv['dice_ci'])}}}")
            lines.append(f"\\newcommand{{\\{stag}{ctag}DBF}}{{{fmt_signed(cv['bf2_diff'])}}}")
            lines.append(f"\\newcommand{{\\{stag}{ctag}DBFCI}}{{{fmt_ci(cv['bf2_ci'])}}}")
            lines.append(f"\\newcommand{{\\{stag}{ctag}Wins}}{{{cv['wins']}}}")
            lines.append(f"\\newcommand{{\\{stag}{ctag}Ties}}{{{cv['ties']}}}")
            lines.append(f"\\newcommand{{\\{stag}{ctag}Losses}}{{{cv['losses']}}}")

        for st_name, st_tag in (("small", "Small"), ("medium", "Med"), ("large", "Large")):
            st = sm["strata"][st_name]
            lines.append(f"\\newcommand{{\\{stag}Strata{st_tag}N}}{{{st['n']}}}")
            for mk, mtag in (("otsu_blue", "Otsu"), ("cv_check_def", "CVCheck"), ("cv_seed_def", "CVSeed"), ("morph_acwe", "Morph"), ("snpa_seed_only", "SNPASeed"), ("snpa_vcv", "SNPA")):
                lines.append(f"\\newcommand{{\\{stag}Strata{st_tag}{mtag}}}{{{st[mk]:.4f}}}")

        m_snpa = sm["methods"]["snpa_vcv"]
        m_cvs = sm["methods"]["cv_seed_def"]
        m_cvd = sm["methods"]["cv_disk_def"]
        m_snd = sm["methods"]["snpa_disk"]
        m_sym = sm["methods"]["snpa_sym"]
        m_rms = sm["methods"]["snpa_rms_stop"]
        low_drop = 100.0 * (m_cvs["low_dice"] - m_snpa["low_dice"]) / max(m_cvs["low_dice"], 1)
        lines.append(f"\\newcommand{{\\{stag}LowDropPct}}{{{low_drop:.1f}}}")
        lines.append(f"\\newcommand{{\\{stag}DiskGain}}{{{fmt_signed(m_snd['dice'] - m_cvd['dice'])}}}")
        lines.append(f"\\newcommand{{\\{stag}SymDropD}}{{{fmt_signed(m_sym['dice'] - m_snpa['dice'])}}}")
        lines.append(f"\\newcommand{{\\{stag}SymDropBF}}{{{fmt_signed(m_sym['bf2'] - m_snpa['bf2'])}}}")
        lines.append(f"\\newcommand{{\\{stag}SNPAOfRMSPct}}{{{100.0 * m_snpa['dice'] / m_rms['dice']:.1f}}}")
        lines.append(f"\\newcommand{{\\{stag}SmallGainCV}}{{{fmt_signed(sm['strata']['small']['snpa_vcv'] - sm['strata']['small']['cv_seed_def'])}}}")
        lines.append(f"\\newcommand{{\\{stag}LargeGainSeed}}{{{fmt_signed(sm['strata']['large']['snpa_vcv'] - sm['strata']['large']['snpa_seed_only'])}}}")
        lines.append(f"\\newcommand{{\\{stag}SmallGainSeed}}{{{fmt_signed(sm['strata']['small']['snpa_vcv'] - sm['strata']['small']['snpa_seed_only'])}}}")

        cs = ctrl_sum[sp]
        ctrl_tag = {
            "mf_morph_acwe": "MFMorph", "mf_rsf_local": "MFRSF",
            "mf_cv_unit_def": "MFCVUnitDef", "mf_cv_unit_maskstop": "MFCVUnitMask",
            "cv_otsu_unitsdf_def": "CVOtsuUnitDef", "cv_otsu_unitsdf_tight": "CVOtsuUnitTight",
            "cv_disk_unitsdf_def": "CVDiskUnitDef", "snpa_no_p90": "SNNoP", "snpa_disk_rms": "SNDiskRMS",
        }
        for cm, ctag in ctrl_tag.items():
            v = cs["methods"][cm]
            c = cs["contrasts_vs_snpa"][cm]
            lines.append(f"\\newcommand{{\\{stag}{ctag}Dice}}{{{v['dice']:.4f}}}")
            lines.append(f"\\newcommand{{\\{stag}{ctag}IoU}}{{{v['iou']:.4f}}}")
            lines.append(f"\\newcommand{{\\{stag}{ctag}BF}}{{{v['bf2']:.4f}}}")
            lines.append(f"\\newcommand{{\\{stag}{ctag}Low}}{{{v['low_dice']}}}")
            it_str = f"{int(round(v['med_iter']))}" if abs(v['med_iter'] - round(v['med_iter'])) < 0.05 else f"{v['med_iter']:.1f}"
            lines.append(f"\\newcommand{{\\{stag}{ctag}Iter}}{{{it_str}}}")
            lines.append(f"\\newcommand{{\\{stag}{ctag}OnePct}}{{{v['one_step_pct']:.1f}}}")
            lines.append(f"\\newcommand{{\\{stag}{ctag}CapPct}}{{{v['cap_hit_pct']:.1f}}}")
            lines.append(f"\\newcommand{{\\{stag}SNPAVs{ctag}DDice}}{{{fmt_signed(c['dice_diff'])}}}")
            lines.append(f"\\newcommand{{\\{stag}SNPAVs{ctag}DDiceCI}}{{{fmt_ci(c['dice_ci'])}}}")
            lines.append(f"\\newcommand{{\\{stag}SNPAVs{ctag}DBF}}{{{fmt_signed(c['bf2_diff'])}}}")
            lines.append(f"\\newcommand{{\\{stag}SNPAVs{ctag}DBFCI}}{{{fmt_ci(c['bf2_ci'])}}}")
        fm = cs["full_metrics"]["snpa_vcv"]
        lines.append(f"\\newcommand{{\\{stag}SNPAASSD}}{{{fm['assd']:.2f}}}")
        lines.append(f"\\newcommand{{\\{stag}SNPAHD}}{{{fm['hd95']:.2f}}}")
        lines.append(f"\\newcommand{{\\{stag}SNPABias}}{{{fmt_signed(fm['area_bias']*100.0, 1)}}}")

    tot_own_wins = sum(cls_sum[sp]["contrasts"]["snpa_vs_own_seed"]["wins"] for sp in SPLITS)
    tot_own_losses = sum(cls_sum[sp]["contrasts"]["snpa_vs_own_seed"]["losses"] for sp in SPLITS)
    lines.append(f"\\newcommand{{\\TotOwnSeedWins}}{{{fmt_int_comma(tot_own_wins)}}}")
    lines.append(f"\\newcommand{{\\TotOwnSeedLosses}}{{{fmt_int_comma(tot_own_losses)}}}")

    btag_map = {"10": "Ten", "25": "TwoFive", "50": "Fifty", "100": "OneHun", "200": "TwoHun", "500": "FiveHun"}
    for bstr, btag in btag_map.items():
        bv = cls_sum["isic2017_test"]["budget"][bstr]
        na = ctrl_sum["isic2017_test"]["budget_noanc"][bstr]
        lines.append(f"\\newcommand{{\\Bud{btag}CVCheckD}}{{{bv['cv_check_d']:.4f}}}")
        lines.append(f"\\newcommand{{\\Bud{btag}CVSeedD}}{{{bv['cv_seed_d']:.4f}}}")
        lines.append(f"\\newcommand{{\\Bud{btag}CVSeedBF}}{{{bv['cv_seed_bf']:.4f}}}")
        lines.append(f"\\newcommand{{\\Bud{btag}SNPAD}}{{{bv['snpa_d']:.4f}}}")
        lines.append(f"\\newcommand{{\\Bud{btag}SNPABF}}{{{bv['snpa_bf']:.4f}}}")
        lines.append(f"\\newcommand{{\\Bud{btag}NoAncD}}{{{na['noanc_d']:.4f}}}")
        lines.append(f"\\newcommand{{\\Bud{btag}NoAncBF}}{{{na['noanc_bf']:.4f}}}")

    t17 = tim_sum["classical"]["isic2017_test"]
    t18 = tim_sum["classical"]["isic2018_test"]
    t_cls_map = {
        "otsu_blue": "Otsu", "cv_check_def": "CVCheckDef", "cv_disk_def": "CVDiskDef",
        "cv_seed_def": "CVSeedDef", "cv_seed_tight": "CVSeedTight",
        "morph_acwe": "Morph", "rsf_local": "RSF", "adaptive_otsu_cv": "AdaptOtsu",
        "snpa_seed_only": "SNPASeed", "snpa_vcv": "SNPA", "snpa_rms_stop": "SNPARMS",
        "plugin_snpa_total": "PlugTotal", "plugin_snpa_evo_only": "PlugEvo",
    }
    for tk, ttag in t_cls_map.items():
        lines.append(f"\\newcommand{{\\UCPUSev{ttag}}}{{{t17[tk]['median_ms']:.1f}}}")
        lines.append(f"\\newcommand{{\\UCPUSev{ttag}IQR}}{{{t17[tk]['q25_ms']:.1f}--{t17[tk]['q75_ms']:.1f}}}")
        lines.append(f"\\newcommand{{\\UCPUEight{ttag}}}{{{t18[tk]['median_ms']:.1f}}}")
        lines.append(f"\\newcommand{{\\UCPUEight{ttag}IQR}}{{{t18[tk]['q25_ms']:.1f}--{t18[tk]['q75_ms']:.1f}}}")

    sota_tag = {
        "ege_unet": "EGE", "unet": "UNet", "deeplabv3_r50": "DeepLab",
        "convnext_unet": "ConvNeXt", "swin_unet": "Swin",
    }
    for m, mtag in sota_tag.items():
        sv = sota_sum[m]
        p_str = f"{sv['params']/1e6:.3f}" if sv['params'] < 1e6 else f"{sv['params']/1e6:.2f}"
        lines.append(f"\\newcommand{{\\SOTA{mtag}Params}}{{{p_str}}}")
        lines.append(f"\\newcommand{{\\SOTA{mtag}ParamsK}}{{{sv['params']/1e3:.1f}}}")
        dc = tim_sum["deep_cpu"][m]
        dg = tim_sum["deep_gpu"][m]
        lines.append(f"\\newcommand{{\\SOTA{mtag}CPU}}{{{dc['median_ms']:.1f}}}")
        lines.append(f"\\newcommand{{\\SOTA{mtag}CPUIQR}}{{{dc['q25_ms']:.1f}--{dc['q75_ms']:.1f}}}")
        lines.append(f"\\newcommand{{\\SOTA{mtag}GPUBOne}}{{{dg['batch1']['median_ms']:.1f}}}")
        lines.append(f"\\newcommand{{\\SOTA{mtag}GPU}}{{{dg['batch32_per_img']['median_ms']:.2f}}}")
        for sp, stag in split_tag.items():
            ss = sv["splits"][sp]
            lines.append(f"\\newcommand{{\\{stag}{mtag}Dice}}{{{ss['dice']:.4f}}}")
            lines.append(f"\\newcommand{{\\{stag}{mtag}IoU}}{{{ss['iou']:.4f}}}")
            lines.append(f"\\newcommand{{\\{stag}{mtag}BF}}{{{ss['bf2']:.4f}}}")
            lines.append(f"\\newcommand{{\\{stag}{mtag}Low}}{{{ss['low_dice']}}}")

    for sp, stag in split_tag.items():
        sn_d = cls_sum[sp]["methods"]["snpa_vcv"]["dice"]
        un_d = sota_sum["unet"]["splits"][sp]["dice"]
        lines.append(f"\\newcommand{{\\{stag}SNPAOfUNetPct}}{{{100.0 * sn_d / un_d:.1f}}}")
    bf18_sn = cls_sum["isic2018_test"]["methods"]["snpa_vcv"]["bf2"]
    bf18_deeps = [sota_sum[m]["splits"]["isic2018_test"]["bf2"] for m in sota_tag]
    lines.append(f"\\newcommand{{\\ISICEightSNPABFGapMin}}{{{fmt_signed(bf18_sn - max(bf18_deeps))}}}")
    lines.append(f"\\newcommand{{\\ISICEightSNPABFGapMax}}{{{fmt_signed(bf18_sn - min(bf18_deeps))}}}")

    c17 = t17["snpa_vcv"]["median_ms"]
    c18 = t18["snpa_vcv"]["median_ms"]
    lines.append(f"\\newcommand{{\\RatioCVToSNPA}}{{{t17['cv_seed_def']['median_ms']/c17:.1f}}}")
    lines.append(f"\\newcommand{{\\RatioRSFToSNPA}}{{{t17['rsf_local']['median_ms']/c17:.1f}}}")
    lines.append(f"\\newcommand{{\\RatioMorphToSNPA}}{{{t17['morph_acwe']['median_ms']/c17:.1f}}}")
    lines.append(f"\\newcommand{{\\RatioRMSToSNPA}}{{{t17['snpa_rms_stop']['median_ms']/c17:.1f}}}")
    for m, mtag in sota_tag.items():
        dcm = tim_sum["deep_cpu"][m]["median_ms"]
        lines.append(f"\\newcommand{{\\Ratio{mtag}ToSNPA}}{{{dcm/c17:.1f}}}")
        lines.append(f"\\newcommand{{\\RatioEight{mtag}ToSNPA}}{{{dcm/c18:.1f}}}")
    ege_plug_cpu18 = tim_sum["deep_cpu"]["ege_unet"]["median_ms"] + t18["plugin_snpa_total"]["median_ms"]
    lines.append(f"\\newcommand{{\\EGEPlugEightCPU}}{{{ege_plug_cpu18:.1f}}}")

    for m, mtag in sota_tag.items():
        for sp, stag in split_tag.items():
            pv = plug_sum[m][sp]
            br, bp, rf, na = pv["base_raw"], pv["base_pp"], pv["ref_full"], pv["ref_noanc"]
            cr, cp, cn = pv["ref_vs_raw"], pv["ref_vs_pp"], pv["ref_vs_noanc"]
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}BaseDice}}{{{br['dice']:.4f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}BaseBF}}{{{br['bf2']:.4f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}PPDice}}{{{bp['dice']:.4f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}PPBF}}{{{bp['bf2']:.4f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}RefDice}}{{{rf['dice']:.4f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}RefBF}}{{{rf['bf2']:.4f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}NoAncDice}}{{{na['dice']:.4f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}NoAncBF}}{{{na['bf2']:.4f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}DDice}}{{{fmt_signed(cr['d_dice'])}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}DDiceCI}}{{{fmt_ci(cr['d_dice_ci'])}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}DBF}}{{{fmt_signed(cr['d_bf2'])}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}DBFCI}}{{{fmt_ci(cr['d_bf2_ci'])}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}PPDBF}}{{{fmt_signed(cp['d_bf2'])}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}PPDBFCI}}{{{fmt_ci(cp['d_bf2_ci'])}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}NoAncDDice}}{{{fmt_signed(cn['d_dice'])}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}MedIter}}{{{int(round(pv['med_iter_ref']))}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}BaseBias}}{{{fmt_signed(br['area_bias']*100.0, 1)}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}RefBias}}{{{fmt_signed(rf['area_bias']*100.0, 1)}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}BaseHD}}{{{br['hd95']:.2f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}RefHD}}{{{rf['hd95']:.2f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}BaseASSD}}{{{br['assd']:.2f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}RefASSD}}{{{rf['assd']:.2f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}BaseBFOne}}{{{br['bf1']:.3f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}RefBFOne}}{{{rf['bf1']:.3f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}BaseBFFive}}{{{br['bf5']:.3f}}}")
            lines.append(f"\\newcommand{{\\Plug{stag}{mtag}RefBFFive}}{{{rf['bf5']:.3f}}}")

    dp = dedup_sum["pairs"]
    lines.append(f"\\newcommand{{\\DedupTrainValNear}}{{{dp['isic2017_train_vs_isic2017_val']['near_dup_n']}}}")
    lines.append(f"\\newcommand{{\\DedupTrainTestSevNear}}{{{dp['isic2017_train_vs_isic2017_test']['near_dup_n']}}}")
    lines.append(f"\\newcommand{{\\DedupTrainTestEightNear}}{{{dp['isic2017_train_vs_isic2018_test']['near_dup_n']}}}")
    lines.append(f"\\newcommand{{\\DedupValTestSevNear}}{{{dp['isic2017_val_vs_isic2017_test']['near_dup_n']}}}")

    val_lbg = {str(r["value"]): r for r in val_sum["lambda_bg"]}
    val_gam = {str(r["value"]): r for r in val_sum["gamma"]}
    val_tau = {str(r["value"]): r for r in val_sum["tau_mask"]}
    lines.append(f"\\newcommand{{\\ValLbgOneDice}}{{{val_lbg['1.0']['dice']:.4f}}}")
    lines.append(f"\\newcommand{{\\ValLbgDefDice}}{{{val_lbg['1.75']['dice']:.4f}}}")
    lines.append(f"\\newcommand{{\\ValLbgOneBF}}{{{val_lbg['1.0']['bf2']:.4f}}}")
    lines.append(f"\\newcommand{{\\ValLbgDefBF}}{{{val_lbg['1.75']['bf2']:.4f}}}")
    lines.append(f"\\newcommand{{\\ValGamZeroDice}}{{{val_gam['0.0']['dice']:.4f}}}")
    lines.append(f"\\newcommand{{\\ValGamDefDice}}{{{val_gam['0.15']['dice']:.4f}}}")
    lines.append(f"\\newcommand{{\\ValTauHalfIter}}{{{val_tau['0.0005']['med_iter']:.1f}}}")
    lines.append(f"\\newcommand{{\\ValTauDefIter}}{{{val_tau['0.001']['med_iter']:.1f}}}")

    rows17_path = RES_CLS / "isic2017_test_rows.json"
    if rows17_path.exists():
        c544 = {r["id"]: r for r in json.loads(rows17_path.read_text())}["ISIC_0015544"]["methods"]
    else:
        c544 = cls_sum["isic2017_test"].get("diagnostic_case_ISIC_0015544")
    if c544:
        lines.append(f"\\newcommand{{\\CaseDiagCVDice}}{{{c544['cv_seed_def']['dice']:.3f}}}")
        lines.append(f"\\newcommand{{\\CaseDiagCVIter}}{{{c544['cv_seed_def']['iter']}}}")
        lines.append(f"\\newcommand{{\\CaseDiagSNPADice}}{{{c544['snpa_vcv']['dice']:.3f}}}")
        lines.append(f"\\newcommand{{\\CaseDiagSNPAIter}}{{{c544['snpa_vcv']['iter']}}}")

    (OUT_ART / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"[MACROS] Wrote {len(lines)} lines to {OUT_ART / 'numbers.tex'}")


def make_fig2_diagnostic(case_id="ISIC_0015544"):
    from run_classical_and_proposed import (
        detect_vignette, compute_lesion_saliency, norm01, snpa_vcv,
        select_best_component, score_pair,
    )
    from classical_baselines import otsu_1d, clean_lcc, run_morph_acwe
    from vendor.chan_vese import chan_vese as upstream_chan_vese
    cid = case_id
    rgb256 = np.asarray(Image.open(CACHE / "isic2017_test/images" / f"{cid}.png").convert("RGB"))
    gt = np.asarray(Image.open(CACHE / "isic2017_test/masks" / f"{cid}.png").convert("L")) >= 128
    rgb128 = np.asarray(Image.fromarray(rgb256).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0
    valid = detect_vignette(rgb128)
    lab, sal = compute_lesion_saliency(rgb128, valid)
    f_sal_lab = np.stack([sal, norm01(lab[:, :, 0], valid), norm01(lab[:, :, 1], valid), norm01(lab[:, :, 2], valid)], axis=-1)
    m_seed = select_best_component((sal >= otsu_1d(sal[valid])) & valid, sal, valid)
    sdf = ndi.distance_transform_edt(m_seed) - ndi.distance_transform_edt(~m_seed)
    phi_band = np.clip(sdf, -8.0, 8.0)
    w_prior = 1.0 - np.exp(-(np.abs(sdf) ** 2) / (2.0 * 8.0 ** 2))
    m_snpa, it_snpa = snpa_vcv(f_sal_lab, sal, m_seed, valid, mu=0.35, gamma=0.15, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, stop_mode="mask")
    p_snpa = np.asarray(Image.fromarray(select_best_component(m_snpa, sal, valid)).resize((256, 256), Image.Resampling.NEAREST), dtype=bool)
    d_snpa, _, _ = score_pair(p_snpa, gt)

    blue = ndi.gaussian_filter(rgb128[:, :, 2], sigma=1.0, mode="reflect")
    m_otsu = blue <= otsu_1d(blue.ravel())
    init_u = (ndi.distance_transform_edt(m_otsu) - ndi.distance_transform_edt(~m_otsu)) / 64.0
    m_cv, _, e_cv = upstream_chan_vese(blue, mu=0.25, lambda1=1, lambda2=1, tol=1e-3, max_num_iter=500, dt=0.5, init_level_set=init_u, extended_output=True)
    if m_cv.any() and (~m_cv).any() and blue[m_cv].mean() > blue[~m_cv].mean():
        m_cv = ~m_cv
    p_cv = np.asarray(Image.fromarray(clean_lcc(m_cv)).resize((256, 256), Image.Resampling.NEAREST), dtype=bool)
    d_cv, _, _ = score_pair(p_cv, gt)

    fig, axes = plt.subplots(2, 4, figsize=(10.0, 5.6), dpi=300)
    ts = 10.6
    axes[0, 0].imshow(rgb256); axes[0, 0].set_title(f"(a) Input ({cid})", fontweight="bold", fontsize=ts)
    axes[0, 1].imshow(blue, cmap="gray"); axes[0, 1].set_title("(b) Smoothed blue channel", fontsize=ts)
    axes[0, 2].imshow(init_u, cmap="RdBu_r"); axes[0, 2].contour(init_u, levels=[0], colors="k", linewidths=1.0)
    axes[0, 2].set_title(r"(c) Scaled $\phi_0$ ($|\nabla\phi_0|\approx 1/64$)", fontsize=ts)
    axes[0, 3].imshow(rgb256)
    axes[0, 3].contour(gt, levels=[0.5], colors=K_GT, linewidths=1.7)
    axes[0, 3].contour(p_cv, levels=[0.5], colors=K_OTSU, linewidths=1.7)
    axes[0, 3].set_title(f"(d) Std. CV-Otsu ({len(e_cv)} it, D={d_cv:.3f})", fontsize=ts)

    axes[1, 0].imshow(np.where(valid, sal, 0.0), cmap="magma"); axes[1, 0].set_title("(e) Masked Lab+B saliency", fontsize=ts)
    axes[1, 1].imshow(phi_band, cmap="RdBu_r", vmin=-8, vmax=8); axes[1, 1].contour(phi_band, levels=[0], colors="k", linewidths=1.0)
    axes[1, 1].set_title(r"(f) Unit-grad SDF $\phi_0 \in [-8,8]$", fontsize=ts)
    axes[1, 2].imshow(w_prior, cmap="viridis", vmin=0, vmax=1); axes[1, 2].contour(m_seed, levels=[0.5], colors="w", linewidths=1.1, linestyles="--")
    axes[1, 2].set_title(r"(g) Optional anchor $w(x)$", fontsize=ts)
    axes[1, 3].imshow(rgb256)
    axes[1, 3].contour(gt, levels=[0.5], colors=K_GT, linewidths=1.7)
    axes[1, 3].contour(p_snpa, levels=[0.5], colors=K_SNPA, linewidths=1.7)
    axes[1, 3].set_title(f"(h) SN-VCV ({it_snpa} it, D={d_snpa:.3f})", fontweight="bold", color=C_SNPA, fontsize=ts)
    for ax in axes.ravel():
        ax.axis("off")
    fig.text(0.012, 0.70, "Standard\nChan–Vese", va="center", ha="left", fontsize=11.0, fontweight="bold", color=C_CV, rotation=90)
    fig.text(0.012, 0.27, "Proposed\nSN-VCV", va="center", ha="left", fontsize=11.0, fontweight="bold", color=C_SNPA, rotation=90)
    handles = [line_handle(K_GT, "Cyan: Ground Truth", 2.4), line_handle(K_OTSU, "Orange: Std. CV-Otsu", 2.4), line_handle(K_SNPA, "Green: SN-VCV", 2.4)]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=11.0, handlelength=2.2, columnspacing=2.4, bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout(rect=[0.04, 0, 1, 0.935], w_pad=0.5, h_pad=1.8)
    fig.savefig(OUT_FIG / "Figure_2.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG 2] {cid}: Std. CV-Otsu {d_cv:.3f} ({len(e_cv)} it) -> SN-VCV {d_snpa:.3f} ({it_snpa} it)")


def make_fig4_multidataset(cls_sum, sota_sum):
    splits = [("isic2017_test", "ISIC 2017 Test (n = 600)"),
              ("ph2", "PH$^2$ Independent (n = 200)"),
              ("isic2018_test", "ISIC 2018 Test (n = 1,000)")]
    methods = [
        ("cv_disk_def", "Std. CV-Disk", C_CV_DARK, "cls"),
        ("cv_check_def", "Std. CV-Check", C_CV_LIGHT, "cls"),
        ("cv_seed_def", "Std. CV-Otsu", C_CV, "cls"),
        ("otsu_blue", "Otsu only", C_GRAY, "cls"),
        ("morph_acwe", "MorphACWE", C_BLUE, "cls"),
        ("rsf_local", "RSF Local AC", C_BLUE_DARK, "cls"),
        ("adaptive_otsu_cv", "Adapt-Otsu CV", C_BLUE_LIGHT, "cls"),
        ("snpa_seed_only", "SN-Seed only", C_SNPA_LIGHT, "cls"),
        ("snpa_vcv", "SN-VCV (Ours)", C_SNPA, "cls"),
        ("ege_unet", "EGE-UNet", C_DEEP_SHADES[0], "sota"),
        ("unet", "U-Net", C_DEEP_SHADES[1], "sota"),
        ("deeplabv3_r50", "DeepLabV3-R50", C_DEEP_SHADES[2], "sota"),
        ("convnext_unet", "ConvNeXt-T", C_DEEP_SHADES[3], "sota"),
        ("swin_unet", "Swin-T-UNet", C_DEEP_SHADES[4], "sota"),
    ]
    i_snpa = [m[0] for m in methods].index("snpa_vcv")
    n_free = i_snpa + 1
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4), dpi=300, sharex=True)
    x = np.arange(len(methods))
    metric_cfg = [("dice", "Mean Dice", (0.0, 1.18), 0.015), ("bf2", "Mean $\\mathrm{BF}_2$", (0.0, 0.72), 0.012)]
    for col, (sp, stitle) in enumerate(splits):
        for row_i, (metric, ylabel, ylim, pad) in enumerate(metric_cfg):
            ax = axes[row_i, col]
            vals = [cls_sum[sp]["methods"][mk][metric] if kind == "cls" else sota_sum[mk]["splits"][sp][metric] for mk, _, _, kind in methods]
            bars = ax.bar(x, vals, color=[m[2] for m in methods], edgecolor="#1F2937", linewidth=0.55, width=0.76, zorder=3)
            bars[i_snpa].set_edgecolor("#064E3B"); bars[i_snpa].set_linewidth(1.5)
            ax.axvline(n_free - 0.5, color="#374151", linestyle="--", linewidth=0.95, zorder=2)
            top_sup = max(range(n_free, len(methods)), key=lambda idx: vals[idx])
            key_idxs = {i_snpa, top_sup}
            if metric == "bf2":
                key_idxs.add(3)
                key_idxs.add(9)
            else:
                key_idxs.add(2)
                key_idxs.add(9)
            for idx in sorted(key_idxs):
                v = vals[idx]
                ax.text(x[idx], v + pad, f"{v:.2f}", ha="center", va="bottom", rotation=90, fontsize=9.8,
                        fontweight="bold" if idx == i_snpa else "normal",
                        color="#065F46" if idx == i_snpa else "#1F2937", zorder=4)
            ax.set_ylim(*ylim)
            ax.set_xlim(-0.7, len(methods) - 0.3)
            ax.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
            ax.tick_params(axis="y", labelsize=10.5)
            clean_axes(ax)
            if row_i == 0:
                ax.set_title(stitle, fontweight="bold", fontsize=11.5, pad=6)
                ytxt = ylim[1] - 0.06
                ax.text((n_free - 1) / 2.0, ytxt, "Training-free", ha="center", va="center", fontsize=10.2, color="#065F46", fontweight="bold")
                ax.text(n_free + (len(methods) - n_free - 1) / 2.0, ytxt, "Supervised", ha="center", va="center", fontsize=10.2, color=C_DEEP, fontweight="bold")
            if col == 0:
                ax.set_ylabel(ylabel, fontweight="bold", fontsize=11.5)
            if row_i == 1:
                ax.set_xticks(x)
                ax.set_xticklabels([m[1] for m in methods], rotation=52, ha="right", fontsize=10.0)
                for t in ax.get_xticklabels():
                    if "SN-VCV" in t.get_text():
                        t.set_fontweight("bold"); t.set_color("#065F46")
    plt.tight_layout(w_pad=0.6, h_pad=0.6)
    fig.savefig(OUT_FIG / "Figure_4.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG 4] Rendered 14-method print-ready bar chart (9 training-free + 5 supervised)")


def make_fig5_budget_stability(cls_sum, ctrl_sum):
    bud = cls_sum["isic2017_test"]["budget"]
    bna = ctrl_sum["isic2017_test"]["budget_noanc"]
    Bs = [10, 25, 50, 100, 200, 500]
    g = lambda key: [bud[str(b)][key] for b in Bs]
    cv_c_d, cv_s_d, snpa_d = g("cv_check_d"), g("cv_seed_d"), g("snpa_d")
    cv_c_bf, cv_s_bf, snpa_bf = g("cv_check_bf"), g("cv_seed_bf"), g("snpa_bf")
    noanc_d = [bna[str(b)]["noanc_d"] for b in Bs]
    noanc_bf = [bna[str(b)]["noanc_bf"] for b in Bs]
    m17 = cls_sum["isic2017_test"]["methods"]
    otsu_d, otsu_bf = m17["otsu_blue"]["dice"], m17["otsu_blue"]["bf2"]
    seed_d, seed_bf = m17["snpa_seed_only"]["dice"], m17["snpa_seed_only"]["bf2"]
    med_it = int(round(m17["snpa_vcv"]["med_iter"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.3), dpi=300)
    panels = [
        (ax1, snpa_d, noanc_d, cv_s_d, cv_c_d, otsu_d, seed_d, "Mean Dice", "(a) Overlap vs. fixed budget"),
        (ax2, snpa_bf, noanc_bf, cv_s_bf, cv_c_bf, otsu_bf, seed_bf, "Mean $\\mathrm{BF}_2$", "(b) Boundary F1 vs. fixed budget"),
    ]
    cv_text_pos = {0: (0.97, 0.06, "bottom"), 1: (0.97, 0.45, "top")}
    for p_idx, (ax, y_sn, y_na, y_cvs, y_cvc, ref_otsu, ref_seed, ylabel, title) in enumerate(panels):
        ax.plot(Bs, y_sn, color=C_SNPA, marker="o", lw=2.3, markersize=6, zorder=5)
        ax.plot(Bs, y_na, color="#065F46", marker="x", lw=1.4, ls=":", markersize=6, zorder=6)
        ax.axhline(ref_seed, color=C_SNPA_LIGHT, ls=":", lw=1.6, zorder=2)
        ax.plot(Bs, y_cvs, color=C_CV, marker="s", lw=2.0, ls="--", markersize=5.5, zorder=4)
        ax.axhline(ref_otsu, color=C_GRAY, ls=":", lw=1.5, zorder=2)
        ax.plot(Bs, y_cvc, color=C_CV_LIGHT, marker="^", lw=1.6, ls="-.", markersize=5.5, zorder=3)
        ax.axvline(med_it, color=C_SNPA, ls="--", alpha=0.45, lw=1.2)
        ax.set_xscale("log")
        ax.set_xticks(Bs)
        ax.get_xaxis().set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
        ax.set_xlabel("Iteration budget $T_{\\mathrm{bud}}$ (stopping disabled)", fontweight="bold", fontsize=11.0)
        ax.set_ylabel(ylabel, fontweight="bold", fontsize=11.0)
        ax.set_title(title, fontweight="bold", fontsize=11.5)
        ax.grid(True, ls=":", alpha=0.55)
        clean_axes(ax)
        lo = min(min(y_sn), min(y_cvs), min(y_cvc), ref_otsu, ref_seed)
        hi = max(max(y_sn), max(y_cvs), max(y_cvc), ref_otsu, ref_seed)
        span = hi - lo
        ax.set_ylim(lo - 0.12 * span, hi + 0.34 * span)
        ax.annotate(f"SN-VCV: {f3(y_sn[0])} → {f3(y_sn[-1])}\n(coincides with $\\gamma=0$)",
                    xy=(Bs[-2], y_sn[-2]), xycoords="data", xytext=(0.97, 0.96), textcoords="axes fraction",
                    ha="right", va="top", fontsize=9.8, color="#065F46", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.2, shrinkB=4), zorder=8)
        ax.annotate(f"Std. CV-Otsu: {f3(y_cvs[0])} → {f3(y_cvs[-1])}\n(monotonic decay)",
                    xy=(Bs[-2], y_cvs[-2]), xycoords="data", xytext=cv_text_pos[p_idx][:2], textcoords="axes fraction",
                    ha="right", va=cv_text_pos[p_idx][2], fontsize=9.8, color="#B91C1C", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.2, shrinkB=4), zorder=8)
        ax.text(med_it * 1.07, ax.get_ylim()[0] + 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0]), f"auto stop\n({med_it} it.)",
                fontsize=9.5, color=C_SNPA, va="bottom", ha="left")
    handles = [
        line_handle(C_SNPA, "SN-VCV", 2.3),
        Line2D([], [], color="#065F46", lw=1.4, ls=":", marker="x", markersize=6, label="SN-NoAnchor ($\\gamma=0$)"),
        line_handle(C_SNPA_LIGHT, "SN-Seed (0 it.)", 1.6, ":"),
        line_handle(C_CV, "Std. CV-Otsu", 2.0, "--"),
        line_handle(C_GRAY, "Otsu (0 it.)", 1.5, ":"),
        line_handle(C_CV_LIGHT, "Std. CV-Check", 1.6, "-."),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10.0, columnspacing=1.5, handlelength=2.2, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(w_pad=1.2, rect=[0, 0.11, 1, 1])
    fig.savefig(OUT_FIG / "Figure_5.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[FIG 5] Saved print-ready fixed-budget stability figure (incl. NoAnchor curve)")


def make_fig6_size_strata(cls_sum):
    splits = [("isic2017_test", "ISIC 2017 Test"), ("ph2", "PH$^2$"), ("isic2018_test", "ISIC 2018 Test")]
    strata = [("small", "<10%"), ("medium", "10–30%"), ("large", ">30%")]
    series = [
        ("cv_check_def", "Std. CV-Check", C_CV_LIGHT, "^", ":"),
        ("cv_seed_def", "Std. CV-Otsu", C_CV, "s", "--"),
        ("otsu_blue", "Otsu only", C_GRAY, "D", "-."),
        ("morph_acwe", "MorphACWE", C_BLUE_DARK, "v", "--"),
        ("snpa_seed_only", "SN-Seed only", C_SNPA_LIGHT, "P", ":"),
        ("snpa_vcv", "SN-VCV (Ours)", C_SNPA, "o", "-"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 4.1), dpi=300, sharey=True)
    x = np.arange(3)
    for ax, (sp, title) in zip(axes, splits):
        st = cls_sum[sp]["strata"]
        for mk, lbl, col, mkr, ls in series:
            ys = [st[s[0]][mk] for s in strata]
            ax.plot(x, ys, color=col, marker=mkr, linestyle=ls, linewidth=2.5 if mk == "snpa_vcv" else 1.6, markersize=6.5, label=lbl, zorder=5 if mk == "snpa_vcv" else 3)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lbl}\n(n={st[k]['n']})" for k, lbl in strata], fontsize=10.2)
        ax.set_xlim(-0.85, 2.25)
        ax.set_title(title, fontweight="bold", fontsize=11.5)
        ax.set_ylim(0.10, 0.98)
        ax.grid(True, ls=":", alpha=0.55)
        clean_axes(ax)
        if sp in ("isic2017_test", "isic2018_test"):
            y_cv, y_sn = st["small"]["cv_seed_def"], st["small"]["snpa_vcv"]
            xa = -0.28
            ax.annotate("", xy=(xa, y_sn), xytext=(xa, y_cv), arrowprops=dict(arrowstyle="<->", color=C_SNPA, lw=1.7, shrinkA=0, shrinkB=0), zorder=6)
            ax.text(xa - 0.05, 0.5 * (y_cv + y_sn), f3(y_sn - y_cv, signed=True), ha="right", va="center", fontsize=10.5, fontweight="bold", color="#065F46",
                    bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.9), zorder=7)
    axes[0].set_ylabel("Mean Dice", fontweight="bold", fontsize=11.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=10.2, columnspacing=1.6, handlelength=2.2, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(w_pad=0.8, rect=[0, 0.12, 1, 1])
    fig.savefig(OUT_FIG / "Figure_6.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[FIG 6] Saved print-ready size-strata figure")


def make_fig7_qualitative():
    from run_classical_and_proposed import (
        detect_vignette, compute_lesion_saliency, norm01, snpa_vcv,
        select_best_component, score_pair,
    )
    from classical_baselines import otsu_1d, clean_lcc, run_morph_acwe
    from vendor.chan_vese import chan_vese as upstream_chan_vese
    chosen = []
    for sp, label in [("isic2017_test", "ISIC 17"), ("ph2", "PH$^2$"), ("isic2018_test", "ISIC 18")]:
        rows = json.loads((RES_CLS / f"{sp}_rows.json").read_text())
        rows_sorted = sorted(rows, key=lambda r: r["methods"]["snpa_vcv"]["dice"] - r["methods"]["cv_seed_def"]["dice"])
        chosen.append((sp, label, rows_sorted[int(0.88 * len(rows_sorted))]["id"]))
        chosen.append((sp, label, rows_sorted[int(0.55 * len(rows_sorted))]["id"]))

    fig, axes = plt.subplots(len(chosen), 6, figsize=(9.6, 9.8), dpi=180)
    col_titles = ["Input + Ref.", "Otsu only", "Std. CV-Otsu", "MorphACWE", "SN-VCV (Ours)", "Swin-T-UNet"]
    colors = [None, K_OTSU, K_CV, K_MORPH, K_SNPA, K_SWIN]
    for r_idx, (sp, lbl, cid) in enumerate(chosen):
        rgb256 = np.asarray(Image.open(CACHE / sp / "images" / f"{cid}.png").convert("RGB"))
        gt = np.asarray(Image.open(CACHE / sp / "masks" / f"{cid}.png").convert("L")) >= 128
        rgb128 = np.asarray(Image.fromarray(rgb256).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float64) / 255.0
        blue = ndi.gaussian_filter(rgb128[:, :, 2], sigma=1.0, mode="reflect")
        m_otsu = blue <= otsu_1d(blue.ravel())
        up = lambda m: np.asarray(Image.fromarray(m).resize((256, 256), Image.Resampling.NEAREST), dtype=bool)
        p_otsu = up(clean_lcc(m_otsu))

        init_u = (ndi.distance_transform_edt(m_otsu) - ndi.distance_transform_edt(~m_otsu)) / 64.0
        m_cv, _, _ = upstream_chan_vese(blue, mu=0.25, lambda1=1, lambda2=1, tol=1e-3, max_num_iter=500, dt=0.5, init_level_set=init_u, extended_output=True)
        if m_cv.any() and (~m_cv).any() and blue[m_cv].mean() > blue[~m_cv].mean():
            m_cv = ~m_cv
        p_cv = up(clean_lcc(m_cv))
        m_mo, _ = run_morph_acwe(blue, m_otsu, num_iter=100, smoothing=1)
        p_mo = up(clean_lcc(m_mo))

        valid = detect_vignette(rgb128)
        lab, sal = compute_lesion_saliency(rgb128, valid)
        f_sal_lab = np.stack([sal, norm01(lab[:, :, 0], valid), norm01(lab[:, :, 1], valid), norm01(lab[:, :, 2], valid)], axis=-1)
        m_seed = select_best_component((sal >= otsu_1d(sal[valid])) & valid, sal, valid)
        m_snpa, _ = snpa_vcv(f_sal_lab, sal, m_seed, valid, mu=0.35, gamma=0.15, sigma_b=8.0, lambda_bg=1.75, beta_center=0.20, stop_mode="mask")
        p_snpa = up(select_best_component(m_snpa, sal, valid))
        p_swin = np.asarray(Image.open(RES_SOTA / "probs/swin_unet" / sp / f"{cid}.png").convert("L")) >= 128

        preds = [None, p_otsu, p_cv, p_mo, p_snpa, p_swin]
        for c_idx in range(6):
            ax = axes[r_idx, c_idx]
            ax.imshow(rgb256)
            ax.contour(gt, levels=[0.5], colors=K_GT, linewidths=1.5)
            if preds[c_idx] is not None:
                ax.contour(preds[c_idx], levels=[0.5], colors=colors[c_idx], linewidths=1.6)
                d, _, b = score_pair(preds[c_idx], gt)
                ax.text(5, 244, f"D={d:.2f} B={b:.2f}", color="white", fontsize=9.5, fontweight="bold",
                        bbox=dict(facecolor="black", alpha=0.65, pad=1.4, edgecolor="none"))
            else:
                short_id = cid.replace("ISIC_00", "ISIC_")
                ax.text(5, 244, f"{lbl}: {short_id}", color="white", fontsize=9.2, fontweight="bold",
                        bbox=dict(facecolor="black", alpha=0.65, pad=1.4, edgecolor="none"))
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontweight="bold", fontsize=11.0, pad=5)
            ax.axis("off")
    handles = [
        line_handle(K_GT, "Cyan: GT", 2.2), line_handle(K_OTSU, "Orange: Otsu", 2.2),
        line_handle(K_CV, "Red: Std. CV-Otsu", 2.2), line_handle(K_MORPH, "Blue: MorphACWE", 2.2),
        line_handle(K_SNPA, "Green: SN-VCV", 2.2), line_handle(K_SWIN, "Purple: Swin-T-UNet", 2.2),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10.5, handlelength=2.0, columnspacing=1.8, bbox_to_anchor=(0.5, 1.0))
    plt.tight_layout(w_pad=0.3, h_pad=0.3, rect=[0, 0, 1, 0.945])
    fig.savefig(OUT_FIG / "Figure_7.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[FIG 7] Saved print-ready 6x6 qualitative grid:", [c[2] for c in chosen])


def pareto_front(points):
    front, best = [], -np.inf
    for xv, yv in sorted(points):
        if yv > best:
            front.append((xv, yv))
            best = yv
    return front


def make_fig8_pareto(cls_sum, sota_sum, plug_sum, tim_sum):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 5.1), dpi=300)
    sp = "isic2018_test"
    t18 = tim_sum["classical"][sp]
    tdeep = tim_sum["deep_cpu"]
    plug_add = t18["plugin_snpa_total"]["median_ms"]

    pts_cls = [
        ("otsu_blue", "Otsu", C_GRAY, "D"),
        ("cv_check_def", "CV-Check", C_CV_LIGHT, "^"),
        ("cv_seed_def", "CV-Otsu", C_CV, "s"),
        ("morph_acwe", "MorphACWE", C_BLUE, "v"),
        ("rsf_local", "RSF", C_BLUE_DARK, "<"),
        ("adaptive_otsu_cv", "Adapt-Otsu", C_BLUE_LIGHT, ">"),
        ("snpa_seed_only", "SN-Seed", C_SNPA_LIGHT, "P"),
        ("snpa_vcv", "SN-VCV (Ours)", C_SNPA, "o"),
    ]
    pts_sota = [
        ("ege_unet", "EGE-UNet (0.05M)", C_DEEP_SHADES[0], "*"),
        ("unet", "U-Net (7.9M)", C_DEEP_SHADES[1], "*"),
        ("convnext_unet", "ConvNeXt-T (29M)", C_DEEP_SHADES[3], "*"),
        ("swin_unet", "Swin-T (29M)", C_DEEP_SHADES[4], "*"),
        ("deeplabv3_r50", "DeepLabV3 (42M)", C_DEEP_SHADES[2], "*"),
    ]

    pos_a = {
        "otsu_blue": (5.5, 0.678, "left"),
        "cv_check_def": (260, 0.616, "center"),
        "cv_seed_def": (180, 0.660, "right"),
        "morph_acwe": (160, 0.710, "right"),
        "rsf_local": (1250, 0.665, "center"),
        "adaptive_otsu_cv": (430, 0.744, "center"),
        "snpa_seed_only": (28, 0.788, "left"),
        "snpa_vcv": (68, 0.856, "right"),
        "ege_unet": (22, 0.916, "center"),
        "unet": (390, 0.822, "right"),
        "convnext_unet": (265, 0.900, "center"),
        "swin_unet": (1050, 0.922, "center"),
        "deeplabv3_r50": (1750, 0.838, "center"),
    }
    pos_b = {
        "otsu_blue": (6.0, 0.365, "left"),
        "cv_check_def": (150, 0.275, "center"),
        "cv_seed_def": (195, 0.348, "right"),
        "morph_acwe": (125, 0.410, "right"),
        "rsf_local": (1550, 0.398, "center"),
        "adaptive_otsu_cv": (350, 0.456, "center"),
        "snpa_seed_only": (19, 0.448, "center"),
        "snpa_vcv": (58, 0.526, "right"),
        "ege_unet": (36, 0.332, "center"),
        "unet": (690, 0.440, "center"),
        "convnext_unet": (400, 0.268, "center"),
        "swin_unet": (1220, 0.272, "center"),
        "deeplabv3_r50": (1950, 0.312, "center"),
    }

    for ax, metric, ylabel, title, pos_map in [
        (ax1, "dice", "Mean Dice (ISIC 2018, n=1,000)", "(a) Overlap vs. 1-thread CPU latency", pos_a),
        (ax2, "bf2", "Mean $\\mathrm{BF}_2$ (ISIC 2018, n=1,000)", "(b) Boundary F1 vs. 1-thread CPU latency", pos_b),
    ]:
        allpts = []
        for mk, lbl, col, mkr in pts_cls:
            xv = t18[mk]["median_ms"]
            yv = cls_sum[sp]["methods"][mk][metric]
            allpts.append((xv, yv))
            is_ours = (mk == "snpa_vcv")
            ax.scatter(xv, yv, c=col, marker=mkr, s=115 if is_ours else 60, edgecolors="#111827", linewidths=0.85, zorder=5)
            tx, ty, ha = pos_map[mk]
            ax.annotate(lbl, xy=(xv, yv), xytext=(tx, ty), ha=ha, va="center",
                        fontsize=9.6 if not is_ours else 10.2, fontweight="bold" if is_ours else "normal",
                        color="#065F46" if is_ours else "#1F2937",
                        arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.65, shrinkA=1, shrinkB=4), zorder=6)
        for mk, lbl, col, mkr in pts_sota:
            xv = tdeep[mk]["median_ms"]
            yv = sota_sum[mk]["splits"][sp][metric]
            allpts.append((xv, yv))
            ax.scatter(xv, yv, c=col, marker=mkr, s=140, edgecolors="#111827", linewidths=0.75, zorder=5)
            tx, ty, ha = pos_map[mk]
            short_lbl = lbl if metric == "dice" else lbl.split(" (")[0]
            ax.annotate(short_lbl, xy=(xv, yv), xytext=(tx, ty), ha=ha, va="center",
                        fontsize=9.5, color="#4C1D95",
                        arrowprops=dict(arrowstyle="-", color="#C4B5FD", lw=0.7, shrinkA=1, shrinkB=4), zorder=6)

        if metric == "bf2":
            plug_specs = [
                ("ege_unet", "EGE+Plug-in", (105, 0.596), "center"),
                ("unet", "U-Net+Plug-in", (520, 0.594), "center"),
                ("swin_unet", "Swin+Plug-in", (1850, 0.588), "center"),
            ]
            for mk, plbl, (tx, ty), ha in plug_specs:
                pv = plug_sum[mk][sp]
                x0, y0 = tdeep[mk]["median_ms"], pv["base_raw"]["bf2"]
                x1, y1 = x0 + plug_add, pv["ref_full"]["bf2"]
                allpts.append((x1, y1))
                ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                            arrowprops=dict(arrowstyle="-|>", linestyle="--", color=C_SNPA, lw=1.7, shrinkA=5, shrinkB=3, mutation_scale=13), zorder=7)
                ax.scatter(x1, y1, marker="*", s=175, facecolors="white", edgecolors=C_SNPA, linewidths=1.6, zorder=8)
                ax.annotate(f"{plbl}\n({y1:.3f})", xy=(x1, y1), xytext=(tx, ty), ha=ha, va="center",
                            fontsize=9.2, fontweight="bold", color="#065F46",
                            arrowprops=dict(arrowstyle="-", color=C_SNPA, lw=0.7, shrinkA=1, shrinkB=4), zorder=8)

        fx, fy = zip(*pareto_front(allpts))
        ax.plot(fx, fy, color="#374151", ls="--", lw=1.35, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(2.5, 3600)
        ax.set_xlabel("Median 1-thread CPU time (ms/img, log scale)", fontweight="bold", fontsize=10.8)
        ax.set_ylabel(ylabel, fontweight="bold", fontsize=10.8)
        ax.set_title(title, fontweight="bold", fontsize=11.5)
        ax.grid(True, which="both", ls=":", alpha=0.5)
        clean_axes(ax)
    ax1.set_ylim(0.59, 0.945)
    ax2.set_ylim(0.25, 0.625)

    handles = [
        Line2D([], [], marker="o", color="w", markerfacecolor=C_SNPA, markeredgecolor="#111827", markersize=8.5, label="Training-free (0 train labels)"),
        Line2D([], [], marker="*", color="w", markerfacecolor=C_DEEP, markeredgecolor="#111827", markersize=12, label="Supervised (2,000 labels)"),
        line_handle("#374151", "Pareto envelope (all points)", 1.35, "--"),
        Line2D([], [], color=C_SNPA, lw=1.7, ls="--", marker="*", markerfacecolor="white", markeredgecolor=C_SNPA, markersize=10.5, label="Plug-in SN-VCV (b)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=10.2, columnspacing=2.0, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(w_pad=1.0, rect=[0, 0.11, 1, 1])
    fig.savefig(OUT_FIG / "Figure_8.pdf", bbox_inches="tight")
    plt.close(fig)
    print("[FIG 8] Saved print-ready Pareto efficiency figure (unified 1-thread CPU + EGE-UNet + full Pareto envelope)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated figure numbers: 2,4,5,6,7,8")
    ap.add_argument("--macros", action="store_true", help="regenerate numbers.tex")
    args = ap.parse_args()
    only = {int(s) for s in args.only.split(",") if s.strip()}
    want = lambda k: not only or k in only

    cls_sum, sota_sum, ctrl_sum, plug_sum, tim_sum, dedup_sum, val_sum = load_all_json()
    if args.macros:
        write_macros(cls_sum, sota_sum, ctrl_sum, plug_sum, tim_sum, dedup_sum, val_sum)
    if want(2): make_fig2_diagnostic()
    if want(4): make_fig4_multidataset(cls_sum, sota_sum)
    if want(5): make_fig5_budget_stability(cls_sum, ctrl_sum)
    if want(6): make_fig6_size_strata(cls_sum)
    if want(7): make_fig7_qualitative()
    if want(8): make_fig8_pareto(cls_sum, sota_sum, plug_sum, tim_sum)
    print("[ALL ARTIFACTS BUILT]")


if __name__ == "__main__":
    main()
