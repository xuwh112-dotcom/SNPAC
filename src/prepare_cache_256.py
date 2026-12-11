"""Resize ISIC 2017, PH2, and ISIC 2018 splits to 256x256 PNG caches."""
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("SNVCV_ROOT", Path(__file__).resolve().parents[1]))
BASE = ROOT / "data"
OUT = BASE / "cache_256"

def collect():
    tasks = []
    for split, idir, mdir in [
        ("isic2017_train", BASE/"isic2017/ISIC-2017_Training_Data", BASE/"isic2017/ISIC-2017_Training_Part1_GroundTruth"),
        ("isic2017_val",   BASE/"isic2017/ISIC-2017_Validation_Data", BASE/"isic2017/ISIC-2017_Validation_Part1_GroundTruth"),
        ("isic2017_test",  BASE/"isic2017/ISIC-2017_Test_v2_Data", BASE/"isic2017/ISIC-2017_Test_v2_Part1_GroundTruth"),
        ("isic2018_test",  BASE/"isic2018/ISIC2018_Task1-2_Test_Input", BASE/"isic2018/ISIC2018_Task1_Test_GroundTruth"),
    ]:
        if not idir.exists() or not mdir.exists():
            print(f"[SKIP] {split} not extracted yet")
            continue
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "masks").mkdir(parents=True, exist_ok=True)
        n = 0
        for mp in sorted(mdir.glob("*_segmentation.png")):
            cid = mp.name.replace("_segmentation.png", "")
            ip = idir / f"{cid}.jpg"
            if ip.exists():
                tasks.append((cid, str(ip), str(mp), split))
                n += 1
        print(f"[FOUND] {split}: {n} pairs")
    ph2_root = BASE / "ph2/ph2/holdout"
    if ph2_root.exists():
        (OUT / "ph2" / "images").mkdir(parents=True, exist_ok=True)
        (OUT / "ph2" / "masks").mkdir(parents=True, exist_ok=True)
        n = 0
        for sub in ("train", "val", "test"):
            for ip in sorted((ph2_root / sub / "images").glob("*.png")):
                mp = ph2_root / sub / "masks" / ip.name
                if mp.exists():
                    tasks.append((ip.stem, str(ip), str(mp), "ph2"))
                    n += 1
        print(f"[FOUND] ph2: {n} pairs")
    return tasks

def convert_one_safe(task):
    cid, ip, mp, split = task
    di = OUT / split / "images"
    dm = OUT / split / "masks"
    oi = di / f"{cid}.png"
    om = dm / f"{cid}.png"
    if oi.exists() and om.exists():
        return cid
    img = Image.open(ip).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    msk_raw = np.asarray(Image.open(mp).convert("L"))
    thresh = 1 if msk_raw.max() <= 1 else 128
    msk_bin_orig = (msk_raw >= thresh).astype(np.uint8) * 255
    msk_256 = Image.fromarray(msk_bin_orig).resize((256, 256), Image.Resampling.NEAREST)
    img.save(oi)
    msk_256.save(om)
    return cid

if __name__ == "__main__":
    tasks = collect()
    with ProcessPoolExecutor(max_workers=8) as ex:
        list(ex.map(convert_one_safe, tasks))
    print(f"[DONE] Cached {len(tasks)} total pairs in {OUT}")
