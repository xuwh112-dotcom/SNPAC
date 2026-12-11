# SN-VCV: Scale-Normalized Vector Chan–Vese Segmentation

Official implementation of **Scale-Normalized Vector Chan–Vese (SN-VCV)** with mask-stability stopping for standalone dermoscopic segmentation and plug-in neural boundary refinement.

## Structure

- `src/run_classical_and_proposed.py`: SN-VCV, ablations, fixed-budget curves, and classical baselines.
- `src/classical_baselines.py`: Otsu, MorphACWE, RSF, and adaptive-Otsu active contours.
- `src/train_sota_models.py`: U-Net, DeepLabV3-ResNet50, ConvNeXt-Tiny-UNet, and Swin-Tiny-UNet training/evaluation.
- `src/train_egeunet.py`: Lightweight EGE-UNet training/evaluation.
- `src/run_controls_and_timing.py`: Deduplication check, matched-frontend/single-factor controls, 5-model plug-in refinement, validation sensitivity, and unified CPU/GPU timing.
- `src/prepare_cache_256.py`: Dataset resizing to 256×256 PNG caches.
- `src/build_all_artifacts.py`: Generates `results/numbers.tex` and paper figures from saved summaries.
- `src/vendor/`: Reference `scikit-image` 0.25.2 Chan–Vese implementation (BSD-3-Clause).
- `results/`: Saved JSON evaluation summaries and generated LaTeX macros.

## Installation

```bash
pip install -r requirements.txt
```

## Datasets

Download the public datasets and place them under `data/`:

- **ISIC 2017 Task 1** (Train / Val / Test v2) and **ISIC 2018 Task 1** (Test): <https://challenge.isic-archive.com/data/>
- **PH²** (200 images): Mendonça et al., IEEE EMBC 2013

Build the 256×256 caches:

```bash
python src/prepare_cache_256.py
```

## Usage

```bash
# 1. Classical baselines, SN-VCV, ablations, and fixed-budget stability
python src/run_classical_and_proposed.py

# 2. Supervised deep baselines (ISIC 2017 Train -> ISIC 2017 / PH2 / ISIC 2018)
python src/train_sota_models.py --epochs 30 --batch-size 16
python src/train_egeunet.py --epochs 30 --batch-size 16

# 3. Controls, plug-in refinement, validation sensitivity, and unified timing
python src/run_controls_and_timing.py

# 4. Regenerate LaTeX macros and figures from saved JSON summaries
python src/build_all_artifacts.py --macros
```

Set `SNVCV_ROOT` if running from another directory.

## License

Released under the MIT License (`LICENSE`). Files in `src/vendor/` follow the upstream `scikit-image` BSD-3-Clause License.
