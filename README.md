# PIC-Gamut

Code for the paper **"PIC-Gamut: Physics-Informed Local Colour Rendering Reconstruction with Explicit Gamut Constraints"** (submitted to *Scientific Reports*).

PIC-Gamut converts sRGB images to Adobe RGB (1998). A compact U-Net predicts five bounded per-pixel fields (an EOTF exponent *e*, a chroma curvature *κ*, and an OKLab lightness offset *ℓ*, log-chroma gain *g* and hue rotation *φ*). An explicit, differentiable colour pipeline (sRGB → XYZ → OKLab → per-pixel Adobe RGB gamut boundary by bisection → soft chroma compression → Adobe RGB) uses these fields, so every output colour lies inside the target gamut.

This repository contains everything used to produce the results in the paper: the model, training, the baselines (EOTF strategies of Liu et al., colorimetric conversion, classical OKLab gamut expansion, parameter-matched Direct U-Net), the single evaluation script that scores every method, and the figure scripts. The trained checkpoints are included.

## Names used in the code

| Paper | Code |
|---|---|
| PIC-Gamut (five fields) | architecture `pic_v2`, checkpoint `outputs/pic_v2/best.pt`, outputs `outputs/comparison/pic_v2/` |
| PIC-Gamut, *e* and *κ* only (two-field version) | architecture `pic`, checkpoint `outputs/best.pt`, outputs `outputs/comparison/generated/` |
| Direct U-Net | architecture `direct_unet`, checkpoint `outputs/direct_unet/best.pt` |

## Installation

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

A GPU is optional; all results in the paper were produced on a CPU.

## Data

The experiments use the 100 image pairs of the colour gamut mapping dataset of Le et al. (Canon EOS-1Ds Mark III, rendered from the NUS raw images): an 8-bit sRGB JPEG and a 16-bit Adobe RGB (1998) TIFF per image, both 5616×3744.
Download the sRGB and Adobe RGB archives from <https://github.com/hminle/Improving-Color-Space-Conversion-for-Camera-Captured-Images-via-Wide-Gamut-Metadata> (research use only, see that page), extract them, and arrange the split used in the paper (80 train / 10 validation / 10 test, listed in `splits/`):

```bash
python prepare_dataset.py --srgb <folder with the sRGB JPEGs> --adobe <folder with the Adobe RGB TIFFs>
python validate_dataset.py          # checks pairing, sizes, ICC profiles and bit depth
```

## Quick check without the images

```bash
pytest tests                                                     # colour-pipeline unit tests
python evaluate_fair_comparison.py --stats-only                   # paired statistics from the included per-image results
```

The second command recomputes the paired Wilcoxon tests and Hodges–Lehmann confidence intervals of the paper from `outputs/comparison/fair_comparison/per_image.csv` and writes `table.md` and `summary.json` next to it.

## Reproducing the paper

Run from the repository root. Full-resolution steps take minutes to hours on a CPU.

**1. Train** (or use the included checkpoints and skip this step)

```bash
python train.py                                                                   # two-field version -> outputs/best.pt
python train.py --architecture pic_v2 --init-from outputs/best.pt --output-dir outputs/pic_v2 --epochs 40   # PIC-Gamut
python train.py --architecture direct_unet --output-dir outputs/direct_unet       # Direct U-Net (from scratch)
```

All runs use `config.yaml` (256×256 crops, batch size 2, Adam 2×10⁻⁴, early stopping with patience 6).

**2. Generate full-resolution test outputs of every method** (8-bit Adobe RGB PNGs, tiled inference)

```bash
python export_comparison.py           # inputs, targets and two-field outputs -> outputs/comparison/{input,target,generated}
python evaluate_oog_before_clipping.py
python generate_pic_v2.py             # PIC-Gamut -> outputs/comparison/pic_v2
python generate_direct_unet.py        # Direct U-Net -> outputs/comparison/direct_unet
python generate_eotf_baselines.py     # EOTF strategies 1 and 2 (BT.2020 and Adobe RGB primaries) and colorimetric
python classical_gma.py tune          # classical OKLab expansion: grid search on train+val
python classical_gma.py generate
```

**3. Score every method with the same code** (Table 1, Table 2, paired statistics)

```bash
python evaluate_fair_comparison.py    # CIEDE2000, hue error, PSNR, SSIM, LDR-FLIP, OOG at full resolution
```

**4. Further analyses**

```bash
python measure_oog_tolerance.py       # out-of-gamut rate of the learned models, strict and with a 1e-3 threshold
python evaluate.py --checkpoint outputs/pic_v2/best.pt --output outputs/pic_v2/test_evaluation   # 256x256 crop ablation
python evaluate.py --checkpoint outputs/best.pt --output outputs/comparison/evaluation_256        # trajectory ablation (Table 3, upper part)
python field_ablation_v2.py           # inference-time field ablation (Table 3, lower part)
python reproduce_liu_experiment.py    # numerical EOTF experiment of Liu et al. (Methods)
```

**Global baselines, final boundary projection and seeds** (revision)

```bash
python generate_pic.py --checkpoint outputs/pic_v2/best.pt --out outputs/comparison/pic_v2_proj --label pic_v2   # PIC-Gamut with the final boundary projection
python fit_global_baseline.py         # one global chroma scale fitted on train+val -> outputs/global/global_chroma.json
python fit_global_fields_nm.py        # five global constants (Nelder-Mead) -> outputs/global/global_fields.json
python generate_pic.py --global-json outputs/global/global_fields.json --out outputs/comparison/global_fields --label global_fields
bash outputs/seeds/run_all.sh         # PIC-Gamut from scratch (seeds 17-19) and Direct U-Net (seeds 18-19)
bash outputs/seeds/score_seeds.sh     # full-resolution outputs and scores -> outputs/comparison/seeds
python score_quick.py <folder>        # mean CIEDE2000 of any output folder
```

**Training stability and four-field model** (second revision)

Non-finite gradients had two sources, both fixed: the square roots of the CIEDE2000 rotation term at exactly neutral pixels (`delta_e_2000(..., stable=True)`, used in the loss only when `loss.stable_de: true`; evaluation uses the unmodified formula), and the infinite derivative of the Adobe RGB encoding at zero for pure black pixels (`models/display_model.py` floors the linear output at 1e-10, which leaves 8-bit outputs unchanged).

```bash
python skipped_batches_analysis.py outputs/stable/skipped_by_image.json <training logs>   # which images the skipped batches contained
bash outputs/stable/run2.sh           # five-field and four-field (no hue) PIC-Gamut, seed 17, both fixes -> outputs/stable, scores -> outputs/comparison/stable2
```

**Cross-camera test without retraining** (Table 4)

Download the RAW images (first archive part per camera) and `*_gt.mat` files of the NUS 8-camera dataset (Cheng et al. 2014), extract the RAWs to `outputs/nus/raw/<camera>/` and place the ground-truth files as `outputs/nus/zips/<camera>_gt.mat`. Requires `rawpy`.

```bash
# main test: sRGB inputs with the simulated Camera Raw edit, unedited Adobe RGB references
python nus_eval.py --pipelines B --out outputs/nus/results_B --threads 4
python nus_summary.py B               # per-camera means, medians, P95 and Wilcoxon tests -> outputs/nus/summary_B.json

# control: the same images without the edit
python nus_eval.py --pipelines A --out outputs/nus/results --threads 4
python nus_summary.py A               # -> outputs/nus/summary.json
```

**5. Figures**

```bash
python build_architecture_figure.py   # Figure 1
python build_comparison_figures.py    # Figure 2 (qualitative) and Figure 3 (FLIP maps)
python build_paper_figures.py         # Figure 4 (gamut plots)
python build_training_figure.py       # training curves (not shown in the paper)
python generate_flip_pdfs.py          # full-resolution FLIP maps of all test images (optional)
```

## Included results

* `outputs/comparison/fair_comparison/per_image.csv` – per-image metrics of all methods (the source of Tables 1 and 2).
* `results/oog_tolerance_*.csv` – out-of-gamut measurements of the learned models.
* `results/field_ablation.json` – lower part of Table 3 and the field statistics.
* `results/flip_means.csv` – mean FLIP per image for the FLIP maps.
* `results/training_*.jsonl` – training logs of the three learned models.
* `outputs/global/*.json` – fitted global baselines (chroma scale; five constants).
* `outputs/seeds/*/best.pt` – checkpoints of the seed study; `outputs/comparison/seeds/*/quick_scores.json` – their per-image scores.
* `outputs/stable/{fix2_s17,nohue2_s17}/` – five- and four-field models retrained with both numerical fixes (checkpoint, training log with zero skipped batches); `outputs/comparison/stable2/*/quick_scores.json` – their full-resolution per-image scores; `outputs/stable/skipped_by_image.json` – skipped-batch analysis.
* `results/nus/nus_results.jsonl` – per-image cross-camera results with edited inputs (360 images, 7 methods); `results/nus/nus_summary.json` – their summary. Table 4 is the `new7` entry (302 images, seven unseen cameras); the Canon EOS-1Ds Mark III images are included for reference only, because the training data were rendered from that camera's images.
* `results/nus/control_unedited/` – the same files for the control without the edit, in which the colorimetric conversion is the most accurate method.
* `outputs/comparison/fair_comparison/summary*.json`, `table*.md` – paired statistics, including the comparison against PIC-Gamut with the final boundary projection.

## Citation

See `CITATION.cff`. Please also cite the dataset of Le et al. and the FLIP metric (Andersson et al.) when you use them.

## License

MIT, see `LICENSE`. The image data are not included and are subject to the terms of their original distribution.
