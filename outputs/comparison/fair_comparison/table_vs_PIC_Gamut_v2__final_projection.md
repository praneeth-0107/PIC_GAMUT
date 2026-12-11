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

## Paired tests: PIC-Gamut v2 (final projection) minus baseline (per image, n = 10)

| Baseline | Metric | Mean diff | HL median diff | 95% CI (HL) | Wilcoxon p | Images PIC better |
|---|---|---|---|---|---|---|
| PIC-Gamut (ours) | delta_e00 | -0.7696 | -0.7652 | [-0.9773, -0.6049] | 0.0020 | 10/10 |
| PIC-Gamut (ours) | ssim_windowed | +0.0076 | +0.0076 | [+0.0049, +0.0101] | 0.0020 | 10/10 |
| PIC-Gamut (ours) | flip | -0.0259 | -0.0249 | [-0.0382, -0.0141] | 0.0039 | 9/10 |
| PIC-Gamut (ours) | psnr | +1.6398 | +1.5255 | [+1.2279, +2.0707] | 0.0020 | 10/10 |
| PIC-Gamut (ours) | hue_error_degrees | +0.0920 | +0.0873 | [-0.0668, +0.2664] | 0.0645 | 1/10 |
| Colorimetric sRGB->Adobe RGB | delta_e00 | -0.8162 | -0.8176 | [-1.0635, -0.6048] | 0.0020 | 10/10 |
| Colorimetric sRGB->Adobe RGB | ssim_windowed | +0.0059 | +0.0057 | [+0.0043, +0.0075] | 0.0020 | 10/10 |
| Colorimetric sRGB->Adobe RGB | flip | -0.0306 | -0.0300 | [-0.0456, -0.0163] | 0.0039 | 9/10 |
| Colorimetric sRGB->Adobe RGB | psnr | +1.7006 | +1.6589 | [+1.0917, +2.3320] | 0.0020 | 10/10 |
| Colorimetric sRGB->Adobe RGB | hue_error_degrees | +0.0836 | +0.0882 | [-0.1105, +0.2800] | 0.0645 | 1/10 |
| EOTF Strategy 1 (BT.2020, as published) | delta_e00 | -4.0703 | -4.0144 | [-4.5684, -3.5247] | 0.0020 | 10/10 |
| EOTF Strategy 1 (BT.2020, as published) | ssim_windowed | +0.1182 | +0.1079 | [+0.0752, +0.1723] | 0.0020 | 10/10 |
| EOTF Strategy 1 (BT.2020, as published) | flip | -0.1061 | -0.1059 | [-0.1259, -0.0866] | 0.0020 | 10/10 |
| EOTF Strategy 1 (BT.2020, as published) | psnr | +8.4602 | +8.5668 | [+6.1534, +10.8612] | 0.0020 | 10/10 |
| EOTF Strategy 1 (BT.2020, as published) | hue_error_degrees | -4.3869 | -4.2386 | [-5.1453, -3.5535] | 0.0020 | 10/10 |
| EOTF Strategy 2 (BT.2020, as published) | delta_e00 | -8.8174 | -8.9487 | [-9.8459, -7.8515] | 0.0020 | 10/10 |
| EOTF Strategy 2 (BT.2020, as published) | ssim_windowed | +0.2165 | +0.2044 | [+0.1548, +0.2793] | 0.0020 | 10/10 |
| EOTF Strategy 2 (BT.2020, as published) | flip | -0.2052 | -0.2097 | [-0.2492, -0.1585] | 0.0020 | 10/10 |
| EOTF Strategy 2 (BT.2020, as published) | psnr | +11.1246 | +11.2899 | [+8.7348, +13.4226] | 0.0020 | 10/10 |
| EOTF Strategy 2 (BT.2020, as published) | hue_error_degrees | -23.8152 | -22.9419 | [-32.0425, -17.3192] | 0.0020 | 10/10 |
| EOTF Strategy 1 (Adobe RGB primaries) | delta_e00 | -2.5533 | -2.5518 | [-2.9696, -2.1216] | 0.0020 | 10/10 |
| EOTF Strategy 1 (Adobe RGB primaries) | ssim_windowed | +0.0576 | +0.0559 | [+0.0367, +0.0780] | 0.0020 | 10/10 |
| EOTF Strategy 1 (Adobe RGB primaries) | flip | -0.0798 | -0.0780 | [-0.0978, -0.0643] | 0.0020 | 10/10 |
| EOTF Strategy 1 (Adobe RGB primaries) | psnr | +5.8483 | +5.9925 | [+4.1773, +7.3210] | 0.0020 | 10/10 |
| EOTF Strategy 1 (Adobe RGB primaries) | hue_error_degrees | -1.5000 | -1.4559 | [-2.7666, -0.5825] | 0.0488 | 9/10 |
| EOTF Strategy 2 (Adobe RGB primaries) | delta_e00 | -7.1390 | -7.2206 | [-7.8521, -6.4910] | 0.0020 | 10/10 |
| EOTF Strategy 2 (Adobe RGB primaries) | ssim_windowed | +0.1352 | +0.1367 | [+0.0922, +0.1785] | 0.0020 | 10/10 |
| EOTF Strategy 2 (Adobe RGB primaries) | flip | -0.1621 | -0.1636 | [-0.2004, -0.1229] | 0.0020 | 10/10 |
| EOTF Strategy 2 (Adobe RGB primaries) | psnr | +9.1241 | +9.5530 | [+6.8334, +10.9366] | 0.0020 | 10/10 |
| EOTF Strategy 2 (Adobe RGB primaries) | hue_error_degrees | -21.0224 | -19.2850 | [-28.9930, -14.2470] | 0.0020 | 10/10 |
| Classical OKLab linear expansion | delta_e00 | -0.8574 | -0.8549 | [-1.0908, -0.6183] | 0.0020 | 10/10 |
| Classical OKLab linear expansion | ssim_windowed | +0.0066 | +0.0066 | [+0.0047, +0.0085] | 0.0020 | 10/10 |
| Classical OKLab linear expansion | flip | -0.0322 | -0.0328 | [-0.0476, -0.0169] | 0.0039 | 9/10 |
| Classical OKLab linear expansion | psnr | +1.9275 | +1.8966 | [+1.0779, +2.6477] | 0.0020 | 10/10 |
| Classical OKLab linear expansion | hue_error_degrees | +0.0840 | +0.0919 | [-0.1231, +0.2854] | 0.0645 | 1/10 |
| Classical OKLab cusp expansion | delta_e00 | -0.8369 | -0.8154 | [-1.0611, -0.6211] | 0.0020 | 10/10 |
| Classical OKLab cusp expansion | ssim_windowed | +0.0068 | +0.0069 | [+0.0049, +0.0083] | 0.0020 | 10/10 |
| Classical OKLab cusp expansion | flip | -0.0312 | -0.0317 | [-0.0456, -0.0180] | 0.0039 | 9/10 |
| Classical OKLab cusp expansion | psnr | +1.9125 | +1.8509 | [+1.0718, +2.7343] | 0.0020 | 10/10 |
| Classical OKLab cusp expansion | hue_error_degrees | +0.1073 | +0.1103 | [-0.0945, +0.2905] | 0.0645 | 1/10 |
| Direct U-Net (parameter-matched) | delta_e00 | -0.2918 | -0.2950 | [-0.3845, -0.2006] | 0.0020 | 10/10 |
| Direct U-Net (parameter-matched) | ssim_windowed | +0.0036 | +0.0036 | [+0.0017, +0.0057] | 0.0020 | 10/10 |
| Direct U-Net (parameter-matched) | flip | -0.0073 | -0.0072 | [-0.0124, -0.0030] | 0.0195 | 8/10 |
| Direct U-Net (parameter-matched) | psnr | +0.6609 | +0.6777 | [+0.2436, +1.0472] | 0.0059 | 9/10 |
| Direct U-Net (parameter-matched) | hue_error_degrees | -0.4733 | -0.4440 | [-1.6296, +0.6088] | 0.4922 | 6/10 |
| PIC-Gamut v2 | delta_e00 | -0.0000 | -0.0000 | [-0.0000, +0.0000] | 0.6250 | 6/10 |
| PIC-Gamut v2 | ssim_windowed | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0391 | 7/10 |
| PIC-Gamut v2 | flip | -0.0000 | -0.0000 | [-0.0000, +0.0000] | 0.3125 | 4/10 |
| PIC-Gamut v2 | psnr | +0.0000 | +0.0000 | [+0.0000, +0.0000] | 0.0273 | 8/10 |
| PIC-Gamut v2 | hue_error_degrees | -0.0000 | -0.0000 | [-0.0000, +0.0000] | 0.0645 | 8/10 |
| Global chroma scale (fitted) | delta_e00 | -0.3662 | -0.3509 | [-0.5283, -0.1734] | 0.0020 | 10/10 |
| Global chroma scale (fitted) | ssim_windowed | +0.0073 | +0.0070 | [+0.0024, +0.0125] | 0.0020 | 10/10 |
| Global chroma scale (fitted) | flip | -0.0078 | -0.0081 | [-0.0138, -0.0028] | 0.0195 | 8/10 |
| Global chroma scale (fitted) | psnr | +1.5139 | +1.4611 | [+0.6645, +2.2620] | 0.0039 | 9/10 |
| Global chroma scale (fitted) | hue_error_degrees | -0.0546 | -0.0845 | [-0.2951, +0.1873] | 0.6953 | 6/10 |
| Global five fields (fitted) | delta_e00 | -0.2935 | -0.2427 | [-0.4368, -0.1428] | 0.0020 | 10/10 |
| Global five fields (fitted) | ssim_windowed | +0.0037 | +0.0031 | [+0.0012, +0.0061] | 0.0020 | 10/10 |
| Global five fields (fitted) | flip | -0.0063 | -0.0051 | [-0.0131, +0.0006] | 0.0840 | 7/10 |
| Global five fields (fitted) | psnr | +1.0526 | +1.0637 | [+0.4401, +1.7018] | 0.0059 | 9/10 |
| Global five fields (fitted) | hue_error_degrees | -0.2653 | -0.2333 | [-0.7444, +0.0669] | 0.1055 | 8/10 |
