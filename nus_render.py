"""Open RAW rendering of the NUS 8-camera dataset for the cross-camera test.

Each RAW file is demosaiced once by LibRaw (rawpy, half size, camera orientation applied as in the dataset's own images) to linear CIE XYZ
(D65), white-balanced with the dataset's ground-truth illuminant, and exposed so that the
99th percentile of luminance maps to 1. From this single scene-referred image two renderings
are made that differ only where the pipeline says so:

* target: the XYZ image encoded in Adobe RGB (1998), clipped to the Adobe RGB gamut.
* input, pipeline A ("neutral"): the same XYZ image encoded in sRGB, clipped to the sRGB gamut
  and quantised to 8 bits. Input and target differ only in the output colour space.
* input, pipeline B ("edited"): pipeline A followed by an approximation of the Adobe Camera Raw
  edits that are present in the sRGB inputs, but not in the Adobe RGB targets, of the training
  data (Contrast +20, Saturation +10, Vibrance +40), applied in OKLab.

The colour-checker box of every image (CC_coords in the ground-truth file, rows y1:y2, columns
x1:x2 in half-resolution pixels) is returned as a boolean mask at the rendered size.
"""
from __future__ import annotations

import numpy as np
import rawpy
import scipy.io as sio

XYZ_TO_SRGB = np.linalg.inv(np.array([[0.4124564, 0.3575761, 0.1804375],
                                      [0.2126729, 0.7151522, 0.0721750],
                                      [0.0193339, 0.1191920, 0.9503041]]))
ADOBE_TO_XYZ = np.array([[0.5767309, 0.1855540, 0.1881852],
                         [0.2973769, 0.6273491, 0.0752741],
                         [0.0270343, 0.0706872, 0.9911085]])
XYZ_TO_ADOBE = np.linalg.inv(ADOBE_TO_XYZ)
ADOBE_GAMMA = 563 / 256

# OKLab (Ottosson), from linear sRGB
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def srgb_encode(lin):
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def srgb_decode(v):
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))


def lin_srgb_to_oklab(x):
    lms = np.cbrt(np.maximum(x @ _M1.T, 0))
    return lms @ _M2.T


def oklab_to_lin_srgb(lab):
    lms = (lab @ np.linalg.inv(_M2).T) ** 3
    return lms @ np.linalg.inv(_M1).T


def load_gt(mat_path):
    m = sio.loadmat(mat_path)
    names = [str(n[0][0]) for n in m["all_image_names"]]
    return {n: (m["groundtruth_illuminants"][i].astype(np.float64), m["CC_coords"][i].astype(int))
            for i, n in enumerate(names)}


def render_xyz(raw_path, illuminant):
    """Linear XYZ (D65), white-balanced with the ground-truth illuminant, exposure-normalised."""
    wb = illuminant[1] / illuminant
    with rawpy.imread(str(raw_path)) as r:
        full_h, full_w = r.sizes.height, r.sizes.width
        xyz = r.postprocess(half_size=True, output_color=rawpy.ColorSpace.XYZ,
                            gamma=(1, 1), no_auto_bright=True, output_bps=16,
                            user_wb=[wb[0], wb[1], wb[2], wb[1]],
                            highlight_mode=rawpy.HighlightMode.Clip)
    xyz = xyz.astype(np.float64) / 65535.0
    y99 = np.percentile(xyz[..., 1], 99)
    xyz *= 1.0 / max(y99, 1e-6)
    return xyz, (full_h, full_w)


def chart_mask(cc, full_hw, shape, pad=0.05, div=2):
    y1, y2, x1, x2 = cc
    # CC_coords are given in 1/div-resolution pixels of the upright image (div = 2; 3 for the
    # Fujifilm X-Trans camera), checked visually on every camera
    if (shape[0] > shape[1]) != (full_hw[0] > full_hw[1]):
        full_hw = full_hw[::-1]
    sy, sx = shape[0] / (full_hw[0] / div), shape[1] / (full_hw[1] / div)
    py, px = pad * (y2 - y1), pad * (x2 - x1)
    m = np.zeros(shape[:2], bool)
    m[max(0, int((y1 - py) * sy)):int(np.ceil((y2 + py) * sy)),
      max(0, int((x1 - px) * sx)):int(np.ceil((x2 + px) * sx))] = True
    return m


def acr_like_edit(srgb8):
    """Approximate Contrast +20, Saturation +10, Vibrance +40 on an 8-bit sRGB image (OKLab)."""
    lab = lin_srgb_to_oklab(srgb_decode(srgb8.astype(np.float64) / 255.0))
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    L2 = L + 0.20 * (L - 0.5) * 4 * L * (1 - L)                       # contrast: mild S-curve
    C = np.hypot(a, b)
    gain = 1.10 * (1 + 0.40 * np.clip(1 - C / 0.20, 0, 1) * 0.6)       # saturation x vibrance
    lab2 = np.stack([L2, a * gain, b * gain], -1)
    out = srgb_encode(oklab_to_lin_srgb(lab2))
    return np.round(out * 255).astype(np.uint8)


def render_pair(raw_path, illuminant, cc):
    """Return (sRGB input A uint8, sRGB input B uint8, Adobe RGB target float encoded, mask)."""
    xyz, full_hw = render_xyz(raw_path, illuminant)
    lin_s = xyz @ XYZ_TO_SRGB.T
    inp_a = np.round(srgb_encode(lin_s) * 255).astype(np.uint8)
    inp_b = acr_like_edit(inp_a)
    lin_a = np.clip(xyz @ XYZ_TO_ADOBE.T, 0, 1)
    target = np.round(np.power(lin_a, 1 / ADOBE_GAMMA) * 65535) / 65535  # 16-bit target
    wide = ((lin_s < -1e-4) | (lin_s > 1 + 1e-4)).any(-1) & (xyz[..., 1] < 1)  # outside sRGB, not clipped white
    return inp_a, inp_b, target.astype(np.float32), chart_mask(cc, full_hw, xyz.shape, div=3 if 'Fujifilm' in str(raw_path) else 2), wide
