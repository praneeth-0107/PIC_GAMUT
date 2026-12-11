# Fair comparison (identical protocol for all methods)

- **resolution:** native 5616x3744, every pixel, no resizing
- **targets:** outputs/comparison/target (16-bit Adobe RGB TIFF, stored precision)
- **outputs:** 8-bit Adobe RGB PNG, clipped, for every method
- **metric_code:** evaluate_full_resolution.evaluate_pair + windowed SSIM (11x11 box) + LDR-FLIP 67 ppd, identical for all methods
- **oog:** pre-clip linear Adobe RGB, full resolution, from each method's own pipeline
- **statistics:** paired per-image two-sided exact Wilcoxon signed-rank; Hodges-Lehmann median difference with exact 95% CI from inverting the same Wilcoxon test

| Method | ΔE00 ↓ | PSNR dB ↑ | SSIM (11×11) ↑ | SSIM (global) ↑ | FLIP ↓ | Hue err ° ↓ | OOG pre-clip % ↓ |
|---|---|---|---|---|---|---|---|
| PIC-Gamut (ours) | 3.139 | 30.08 | 0.9189 | 0.9857 | 0.1371 | 9.15 | 0.033 |
| Colorimetric sRGB->Adobe RGB | 3.185 | 30.02 | 0.9206 | 0.9860 | 0.1418 | 9.15 | 0.000 |
| EOTF Strategy 1 (BT.2020, as published) | 6.439 | 23.26 | 0.8083 | 0.9253 | 0.2174 | 13.62 | 32.601 |
| EOTF Strategy 2 (BT.2020, as published) | 11.187 | 20.59 | 0.7100 | 0.8774 | 0.3164 | 33.05 | 44.195 |
| EOTF Strategy 1 (Adobe RGB primaries) | 4.922 | 25.87 | 0.8689 | 0.9650 | 0.1911 | 10.74 | 0.000 |
| EOTF Strategy 2 (Adobe RGB primaries) | 9.508 | 22.60 | 0.7914 | 0.9253 | 0.2734 | 30.26 | 0.000 |
| Classical OKLab linear expansion | 3.227 | 29.79 | 0.9199 | 0.9854 | 0.1435 | 9.15 | 0.000 |
| Classical OKLab cusp expansion | 3.206 | 29.81 | 0.9198 | 0.9853 | 0.1424 | 9.13 | 0.000 |
| Direct U-Net (parameter-matched) | 2.661 | 31.06 | 0.9229 | 0.9898 | 0.1185 | 9.71 | 0.349 |
| PIC-Gamut v2 | 2.369 | 31.72 | 0.9265 | 0.9920 | 0.1113 | 9.24 | 0.788 |
| PIC-Gamut v2 (final projection) | 2.369 | 31.72 | 0.9265 | 0.9920 | 0.1113 | 9.24 | 0.000 |
| Global chroma scale (fitted) | 2.735 | 30.21 | 0.9192 | 0.9878 | 0.1191 | 9.29 | 0.000 |
| Global five fields (fitted) | 2.663 | 30.67 | 0.9229 | 0.9891 | 0.1175 | 9.50 | 0.000 |

## Paired tests: PIC-Gamut (ours) minus baseline (per image, n = 10)

| Baseline | Metric | Mean diff | HL median diff | 95% CI (HL) | Wilcoxon p | Images PIC better |
|---|---|---|---|---|---|---|
| Colorimetric sRGB->Adobe RGB | delta_e00 | -0.0466 | -0.0436 | [-0.1061, +0.0078] | 0.1309 | 7/10 |
| Colorimetric sRGB->Adobe RGB | ssim_windowed | -0.0017 | -0.0016 | [-0.0032, -0.0001] | 0.0371 | 3/10 |
| Colorimetric sRGB->Adobe RGB | flip | -0.0047 | -0.0048 | [-0.0085, -0.0013] | 0.0195 | 8/10 |
| Colorimetric sRGB->Adobe RGB | psnr | +0.0609 | +0.0782 | [-0.2581, +0.3570] | 0.7695 | 5/10 |
| Colorimetric sRGB->Adobe RGB | hue_error_degrees | -0.0084 | -0.0107 | [-0.0617, +0.0559] | 0.4922 | 6/10 |
| EOTF Strategy 1 (BT.2020, as published) | delta_e00 | -3.3007 | -3.3340 | [-3.8680, -2.7832] | 0.0020 | 10/10 |
| EOTF Strategy 1 (BT.2020, as published) | ssim_windowed | +0.1106 | +0.1028 | [+0.0684, +0.1613] | 0.0020 | 10/10 |
| EOTF Strategy 1 (BT.2020, as published) | flip | -0.0802 | -0.0794 | [-0.0972, -0.0644] | 0.0020 | 10/10 |
| EOTF Strategy 1 (BT.2020, as published) | psnr | +6.8205 | +6.9420 | [+5.1583, +8.5750] | 0.0020 | 10/10 |
| EOTF Strategy 1 (BT.2020, as published) | hue_error_degrees | -4.4789 | -4.0425 | [-5.2223, -3.6824] | 0.0020 | 10/10 |
| EOTF Strategy 2 (BT.2020, as published) | delta_e00 | -8.0478 | -8.1535 | [-9.2568, -6.9965] | 0.0020 | 10/10 |
| EOTF Strategy 2 (BT.2020, as published) | ssim_windowed | +0.2089 | +0.1942 | [+0.1477, +0.2713] | 0.0020 | 10/10 |
| EOTF Strategy 2 (BT.2020, as published) | flip | -0.1793 | -0.1871 | [-0.2301, -0.1264] | 0.0020 | 10/10 |
| EOTF Strategy 2 (BT.2020, as published) | psnr | +9.4848 | +9.5569 | [+7.4813, +11.5038] | 0.0020 | 10/10 |
| EOTF Strategy 2 (BT.2020, as published) | hue_error_degrees | -23.9072 | -23.0437 | [-32.1475, -17.1331] | 0.0020 | 10/10 |
| EOTF Strategy 1 (Adobe RGB primaries) | delta_e00 | -1.7838 | -1.7656 | [-2.1176, -1.4582] | 0.0020 | 10/10 |
| EOTF Strategy 1 (Adobe RGB primaries) | ssim_windowed | +0.0500 | +0.0493 | [+0.0324, +0.0687] | 0.0020 | 10/10 |
| EOTF Strategy 1 (Adobe RGB primaries) | flip | -0.0539 | -0.0556 | [-0.0677, -0.0409] | 0.0020 | 10/10 |
| EOTF Strategy 1 (Adobe RGB primaries) | psnr | +4.2086 | +4.4639 | [+2.9386, +5.3403] | 0.0020 | 10/10 |
| EOTF Strategy 1 (Adobe RGB primaries) | hue_error_degrees | -1.5920 | -1.6494 | [-2.8453, -0.4139] | 0.0488 | 9/10 |
| EOTF Strategy 2 (Adobe RGB primaries) | delta_e00 | -6.3695 | -6.4184 | [-7.0807, -5.7258] | 0.0020 | 10/10 |
| EOTF Strategy 2 (Adobe RGB primaries) | ssim_windowed | +0.1276 | +0.1285 | [+0.0881, +0.1692] | 0.0020 | 10/10 |
| EOTF Strategy 2 (Adobe RGB primaries) | flip | -0.1362 | -0.1384 | [-0.1777, -0.0951] | 0.0020 | 10/10 |
| EOTF Strategy 2 (Adobe RGB primaries) | psnr | +7.4843 | +7.8339 | [+5.3840, +9.0224] | 0.0020 | 10/10 |
| EOTF Strategy 2 (Adobe RGB primaries) | hue_error_degrees | -21.1144 | -19.5428 | [-29.0748, -14.2947] | 0.0020 | 10/10 |
| Classical OKLab linear expansion | delta_e00 | -0.0879 | -0.0845 | [-0.1698, -0.0092] | 0.0273 | 8/10 |
| Classical OKLab linear expansion | ssim_windowed | -0.0010 | -0.0008 | [-0.0030, +0.0010] | 0.4922 | 5/10 |
| Classical OKLab linear expansion | flip | -0.0063 | -0.0063 | [-0.0108, -0.0016] | 0.0195 | 8/10 |
| Classical OKLab linear expansion | psnr | +0.2877 | +0.2505 | [-0.2296, +0.7898] | 0.3223 | 6/10 |
| Classical OKLab linear expansion | hue_error_degrees | -0.0080 | -0.0130 | [-0.0544, +0.0453] | 0.5566 | 6/10 |
| Classical OKLab cusp expansion | delta_e00 | -0.0673 | -0.0704 | [-0.1211, -0.0148] | 0.0273 | 8/10 |
| Classical OKLab cusp expansion | ssim_windowed | -0.0008 | -0.0005 | [-0.0026, +0.0012] | 0.6953 | 5/10 |
| Classical OKLab cusp expansion | flip | -0.0053 | -0.0053 | [-0.0087, -0.0017] | 0.0137 | 9/10 |
| Classical OKLab cusp expansion | psnr | +0.2727 | +0.2461 | [-0.2987, +0.8045] | 0.2754 | 6/10 |
| Classical OKLab cusp expansion | hue_error_degrees | +0.0153 | +0.0178 | [-0.0450, +0.0662] | 0.3223 | 4/10 |
| Direct U-Net (parameter-matched) | delta_e00 | +0.4778 | +0.4897 | [+0.2849, +0.6694] | 0.0020 | 0/10 |
| Direct U-Net (parameter-matched) | ssim_windowed | -0.0040 | -0.0039 | [-0.0053, -0.0025] | 0.0020 | 0/10 |
| Direct U-Net (parameter-matched) | flip | +0.0186 | +0.0181 | [+0.0094, +0.0283] | 0.0020 | 0/10 |
| Direct U-Net (parameter-matched) | psnr | -0.9789 | -0.9521 | [-1.4318, -0.4127] | 0.0039 | 1/10 |
| Direct U-Net (parameter-matched) | hue_error_degrees | -0.5653 | -0.3509 | [-1.7906, +0.5241] | 0.4922 | 6/10 |
| PIC-Gamut v2 | delta_e00 | +0.7696 | +0.7652 | [+0.6049, +0.9773] | 0.0020 | 0/10 |
| PIC-Gamut v2 | ssim_windowed | -0.0076 | -0.0076 | [-0.0101, -0.0049] | 0.0020 | 0/10 |
| PIC-Gamut v2 | flip | +0.0259 | +0.0249 | [+0.0141, +0.0382] | 0.0039 | 1/10 |
| PIC-Gamut v2 | psnr | -1.6398 | -1.5255 | [-2.0707, -1.2279] | 0.0020 | 0/10 |
| PIC-Gamut v2 | hue_error_degrees | -0.0920 | -0.0873 | [-0.2664, +0.0668] | 0.0645 | 9/10 |
| PIC-Gamut v2 (final projection) | delta_e00 | +0.7696 | +0.7652 | [+0.6049, +0.9773] | 0.0020 | 0/10 |
| PIC-Gamut v2 (final projection) | ssim_windowed | -0.0076 | -0.0076 | [-0.0101, -0.0049] | 0.0020 | 0/10 |
| PIC-Gamut v2 (final projection) | flip | +0.0259 | +0.0249 | [+0.0141, +0.0382] | 0.0039 | 1/10 |
| PIC-Gamut v2 (final projection) | psnr | -1.6398 | -1.5255 | [-2.0707, -1.2279] | 0.0020 | 0/10 |
| PIC-Gamut v2 (final projection) | hue_error_degrees | -0.0920 | -0.0873 | [-0.2664, +0.0668] | 0.0645 | 9/10 |
| Global chroma scale (fitted) | delta_e00 | +0.4034 | +0.4332 | [+0.1051, +0.6802] | 0.0195 | 2/10 |
| Global chroma scale (fitted) | ssim_windowed | -0.0003 | -0.0008 | [-0.0027, +0.0024] | 0.6953 | 3/10 |
| Global chroma scale (fitted) | flip | +0.0180 | +0.0170 | [+0.0095, +0.0293] | 0.0020 | 0/10 |
| Global chroma scale (fitted) | psnr | -0.1259 | -0.1639 | [-1.0600, +0.9155] | 0.8457 | 5/10 |
| Global chroma scale (fitted) | hue_error_degrees | -0.1466 | -0.1393 | [-0.2770, -0.0091] | 0.0273 | 8/10 |
| Global five fields (fitted) | delta_e00 | +0.4761 | +0.5276 | [+0.1316, +0.7756] | 0.0137 | 2/10 |
| Global five fields (fitted) | ssim_windowed | -0.0039 | -0.0037 | [-0.0061, -0.0019] | 0.0059 | 1/10 |
| Global five fields (fitted) | flip | +0.0196 | +0.0182 | [+0.0068, +0.0302] | 0.0020 | 0/10 |
| Global five fields (fitted) | psnr | -0.5872 | -0.5753 | [-1.5138, +0.3646] | 0.1309 | 3/10 |
| Global five fields (fitted) | hue_error_degrees | -0.3573 | -0.3119 | [-0.6024, -0.1713] | 0.0039 | 9/10 |
