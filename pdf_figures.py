"""PDF figure writer shared by the figure scripts (comparison sheets and
gamut-spreading sheets with CIE 1931 xy chromaticity plots)."""
from __future__ import annotations

import math
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from PIL import Image, ImageCms  # noqa: E402

# ---------------------------------------------------------------- style ----
PAGE_BG = "#edf0f4"
CARD_BG = "#ffffff"
CARD_EDGE = "#c5ccd6"
TITLE_COLOR = "#202632"
SUB_COLOR = "#596373"
SRGB_COLOR = "#1677ff"
ADOBE_COLOR = "#f12c93"
PANEL_W_IN = 6.0          # width of one panel column in inches
IMAGE_H_IN = 4.0          # height of the image row in inches
CHART_H_IN = 5.4          # height of the chromaticity row in inches
HEADER_IN = 0.75          # space for panel titles
POINT_DPI = 300
MAX_PANEL_PX = 1600       # longest side of an embedded panel image
CHROMA_SAMPLE = 256       # images are resampled to this square for xy points

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,  # embed TrueType so text stays selectable/editable
    "axes.edgecolor": "#8c96a5",
})

SRGB_TO_XYZ = np.array([[.4124564, .3575761, .1804375],
                        [.2126729, .7151522, .0721750],
                        [.0193339, .1191920, .9503041]])
ADOBE_TO_XYZ = np.array([[.5767309, .1855540, .1881852],
                         [.2973769, .6273491, .0752741],
                         [.0270343, .0706872, .9911085]])
SRGB_PRIMARIES = ((.640, .330), (.300, .600), (.150, .060))
ADOBE_PRIMARIES = ((.640, .330), (.210, .710), (.150, .060))
# CIE 1931 2-degree spectrum locus, sampled every 10 nm.
LOCUS = [
    (380, .1741, .0050), (390, .1738, .0049), (400, .1736, .0049),
    (410, .1726, .0048), (420, .1714, .0051), (430, .1689, .0069),
    (440, .1644, .0109), (450, .1566, .0177), (460, .1440, .0297),
    (470, .1241, .0578), (480, .0913, .1327), (490, .0454, .2950),
    (500, .0082, .5384), (510, .0139, .7502), (520, .0743, .8338),
    (530, .1547, .8059), (540, .2296, .7543), (550, .3016, .6923),
    (560, .3731, .6245), (570, .4441, .5547), (580, .5125, .4866),
    (590, .5752, .4242), (600, .6270, .3725), (610, .6658, .3340),
    (620, .6915, .3083), (630, .7100, .2900), (640, .7210, .2790),
    (650, .7290, .2710), (660, .7350, .2650), (670, .7400, .2600),
    (680, .7440, .2560), (690, .7490, .2510), (700, .7550, .2450),
]
_LOCUS_STOPS = [380, 420, 450, 470, 490, 500, 520, 540, 560, 580, 600, 630, 700]
_LOCUS_HEX = ["#7800ff", "#493dff", "#005dff", "#009eff", "#00cfff", "#00e8bc",
              "#00d94b", "#52e000", "#a8e000", "#ead100", "#ff9b00", "#ff4c00",
              "#f00020"]
_SRGB_PROFILE = ImageCms.createProfile("sRGB")


# -------------------------------------------------------------- helpers ----
def load_rgb(source):
    """Return ``(raw, display)`` PIL images.

    ``raw`` holds the encoded RGB values as stored in the file (used for
    chromaticity and metrics). ``display`` is converted to sRGB through the
    embedded ICC profile when there is one, so panels look correct on screen.
    """
    if isinstance(source, Image.Image):
        raw = source.convert("RGB")
        return raw, raw.copy()
    with Image.open(source) as opened:
        profile = opened.info.get("icc_profile")
        raw = opened.convert("RGB")
    display = raw.copy()
    if profile:
        try:
            display = ImageCms.profileToProfile(
                raw, ImageCms.ImageCmsProfile(BytesIO(profile)), _SRGB_PROFILE,
                outputMode="RGB")
        except (ImageCms.PyCMSError, OSError):
            display = raw.copy()
    return raw, display


def _limit(image: Image.Image, max_px: int | None = None) -> Image.Image:
    max_px = MAX_PANEL_PX if max_px is None else max_px  # read at call time; callers may lower it
    if max(image.size) <= max_px:
        return image
    image = image.copy()
    image.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
    return image


def psnr(a, b) -> float:
    """PSNR in dB between two RGB images (resized to ``a``'s size if needed)."""
    a = a.convert("RGB")
    b = b.convert("RGB")
    if a.size != b.size:
        b = b.resize(a.size, Image.Resampling.LANCZOS)
    delta = np.asarray(a, np.float64) / 255.0 - np.asarray(b, np.float64) / 255.0
    mse = float(np.mean(delta * delta))
    return math.inf if mse == 0 else -10.0 * math.log10(mse)


def rgb_to_xy(encoded: np.ndarray, color_space: str):
    """Encoded sRGB / Adobe RGB (1998) uint8 values -> CIE 1931 x, y, valid."""
    rgb = np.asarray(encoded, np.float64) / 255.0
    if color_space == "srgb":
        linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        xyz = linear @ SRGB_TO_XYZ.T
    elif color_space == "adobe":
        xyz = np.clip(rgb, 0, 1) ** (563.0 / 256.0) @ ADOBE_TO_XYZ.T
    else:
        raise ValueError(f"Unknown color space: {color_space!r}")
    total = xyz.sum(axis=-1)
    safe = np.maximum(total, 1e-12)
    return xyz[..., 0] / safe, xyz[..., 1] / safe, total > 1e-10


def _locus_color(wavelength: float):
    for i in range(len(_LOCUS_STOPS) - 1):
        if wavelength <= _LOCUS_STOPS[i + 1]:
            f = (wavelength - _LOCUS_STOPS[i]) / (_LOCUS_STOPS[i + 1] - _LOCUS_STOPS[i])
            a = matplotlib.colors.to_rgb(_LOCUS_HEX[i])
            b = matplotlib.colors.to_rgb(_LOCUS_HEX[i + 1])
            return tuple(a[c] * (1 - f) + b[c] * f for c in range(3))
    return matplotlib.colors.to_rgb(_LOCUS_HEX[-1])


def _new_page(columns: int, rows_h: float):
    fig = plt.figure(figsize=(PANEL_W_IN * columns + 0.6, rows_h + 0.4),
                     facecolor=PAGE_BG)
    return fig


def _card(fig, left, bottom, width, height):
    """Draw a white rounded card in figure-fraction coordinates."""
    from matplotlib.patches import FancyBboxPatch
    fig.patches.append(FancyBboxPatch(
        (left, bottom), width, height, boxstyle="round,pad=0,rounding_size=0.006",
        transform=fig.transFigure, facecolor=CARD_BG, edgecolor=CARD_EDGE,
        linewidth=0.8, zorder=-10))


def _image_axes(fig, image, title, subtitle, col, columns, row_bottom_in, row_h_in):
    W, H = fig.get_size_inches()
    x_in = 0.3 + col * PANEL_W_IN
    _card(fig, (x_in + 0.06) / W, row_bottom_in / H, (PANEL_W_IN - 0.12) / W, row_h_in / H)
    fig.text((x_in + 0.22) / W, (row_bottom_in + row_h_in - 0.18) / H, title,
             fontsize=14, fontweight="bold", color=TITLE_COLOR, va="top")
    if subtitle:
        fig.text((x_in + 0.22) / W, (row_bottom_in + row_h_in - 0.45) / H, subtitle,
                 fontsize=10, color=SUB_COLOR, va="top")
    ax = fig.add_axes(((x_in + 0.2) / W, (row_bottom_in + 0.15) / H,
                       (PANEL_W_IN - 0.4) / W, (row_h_in - HEADER_IN - 0.15) / H))
    ax.imshow(np.asarray(image), interpolation="none")
    ax.set_axis_off()
    return ax


# -------------------------------------------------------------- figures ----
def save_comparison_pdf(path, panels, title: str | None = None):
    """Write a one-row comparison PDF.

    ``panels`` is a list of ``(label, image_or_path)`` or
    ``(label, image_or_path, subtitle)`` tuples.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = len(panels)
    title_in = 0.55 if title else 0.0
    fig = _new_page(columns, IMAGE_H_IN + HEADER_IN + title_in)
    W, H = fig.get_size_inches()
    if title:
        fig.text(0.3 / W, (H - 0.2) / H, title, fontsize=16, fontweight="bold",
                 color=TITLE_COLOR, va="top")
    for col, panel in enumerate(panels):
        label, source = panel[0], panel[1]
        subtitle = panel[2] if len(panel) > 2 else None
        _, display = load_rgb(source)
        _image_axes(fig, _limit(display), label, subtitle, col, columns,
                    0.2, IMAGE_H_IN + HEADER_IN)
    fig.savefig(path, format="pdf", facecolor=PAGE_BG)
    plt.close(fig)
    return path


def _chromaticity_axes(fig, raw, display, color_space, title, col):
    W, H = fig.get_size_inches()
    x_in = 0.3 + col * PANEL_W_IN
    bottom_in = 0.2
    _card(fig, (x_in + 0.06) / W, bottom_in / H, (PANEL_W_IN - 0.12) / W, CHART_H_IN / H)
    fig.text((x_in + 0.22) / W, (bottom_in + CHART_H_IN - 0.18) / H, title,
             fontsize=14, fontweight="bold", color=TITLE_COLOR, va="top")
    fig.text((x_in + 0.22) / W, (bottom_in + CHART_H_IN - 0.45) / H,
             "CIE 1931 xy chromaticity occupancy", fontsize=10, color=SUB_COLOR, va="top")
    plot_h = CHART_H_IN - HEADER_IN - 0.85
    plot_w = plot_h * 0.8 / 0.9          # equal x/y scale
    ax = fig.add_axes(((x_in + (PANEL_W_IN - plot_w) / 2 + 0.1) / W,
                       (bottom_in + 0.65) / H, plot_w / W, plot_h / H))
    ax.set_facecolor("#f8f9fb")
    ax.set_xlim(0, .8)
    ax.set_ylim(0, .9)
    ax.set_xticks(np.arange(0, .81, .1))
    ax.set_yticks(np.arange(0, .91, .1))
    ax.tick_params(labelsize=8, colors="#333333")
    ax.grid(color="#e1e1e1", linewidth=.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("x", fontsize=10, fontweight="bold")
    ax.set_ylabel("y", fontsize=10, fontweight="bold")

    size = (CHROMA_SAMPLE, CHROMA_SAMPLE)
    enc = np.asarray(raw.resize(size, Image.Resampling.BILINEAR), np.uint8)
    shown = np.asarray(display.resize(size, Image.Resampling.BILINEAR), np.uint8)
    xx, yy, ok = rgb_to_xy(enc, color_space)
    ok = ok.ravel()
    ax.scatter(xx.ravel()[ok], yy.ravel()[ok], c=shown.reshape(-1, 3)[ok] / 255.0,
               s=.6, marker=".", linewidths=0, rasterized=True, zorder=2)

    segs = [((a[1], a[2]), (b[1], b[2])) for a, b in zip(LOCUS[:-1], LOCUS[1:])]
    cols = [_locus_color((a[0] + b[0]) / 2) for a, b in zip(LOCUS[:-1], LOCUS[1:])]
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=2.2, zorder=3))
    ax.plot([LOCUS[-1][1], LOCUS[0][1]], [LOCUS[-1][2], LOCUS[0][2]],
            color="#8d24bd", linewidth=1.6, zorder=3)
    for prim, color, name in ((SRGB_PRIMARIES, SRGB_COLOR, "sRGB"),
                              (ADOBE_PRIMARIES, ADOBE_COLOR, "Adobe RGB")):
        pts = np.array([*prim, prim[0]])
        ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=1.8, label=name, zorder=4)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    return ax


def save_gamut_pdf(path, specs, title: str | None = None):
    """Write a gamut-spreading PDF.

    ``specs`` is a list of ``(label, image_or_path, color_space)`` or
    ``(label, image_or_path, color_space, subtitle)`` tuples, where
    ``color_space`` is ``'srgb'`` or ``'adobe'`` and describes how the stored
    encoded values are interpreted for the chromaticity plot.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = len(specs)
    title_in = 0.55 if title else 0.0
    image_row = IMAGE_H_IN + HEADER_IN
    fig = _new_page(columns, image_row + CHART_H_IN + 0.2 + title_in)
    W, H = fig.get_size_inches()
    if title:
        fig.text(0.3 / W, (H - 0.2) / H, title, fontsize=16, fontweight="bold",
                 color=TITLE_COLOR, va="top")
    for col, spec in enumerate(specs):
        label, source, color_space = spec[:3]
        subtitle = spec[3] if len(spec) > 3 else None
        raw, display = load_rgb(source)
        _image_axes(fig, _limit(display), label, subtitle, col, columns,
                    0.2 + CHART_H_IN + 0.2, image_row)
        _chromaticity_axes(fig, raw, display, color_space, label, col)
    fig.savefig(path, format="pdf", facecolor=PAGE_BG, dpi=POINT_DPI)
    plt.close(fig)
    return path


def save_grid_pdf(path, column_labels, rows, row_labels=None, title: str | None = None):
    """Write a grid of image panels (e.g. several test images x several methods).

    ``column_labels`` names each column (shown once, above the first row).
    ``rows`` is a list of rows; each row is a list of images/paths, one per column.
    ``row_labels`` optionally names each row (shown at the left).
    Uses the same colors, fonts and cards as the other figure types.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_cols, n_rows = len(column_labels), len(rows)
    first = load_rgb(rows[0][0])[1]
    aspect = first.height / first.width
    cell_w = 3.2
    cell_h = cell_w * aspect
    label_w = 0.45 if row_labels else 0.0
    head_h = 0.45
    title_h = 0.5 if title else 0.0
    gap = 0.08
    W = 0.3 * 2 + label_w + n_cols * cell_w + (n_cols - 1) * gap
    H = 0.25 * 2 + title_h + head_h + n_rows * cell_h + (n_rows - 1) * gap
    fig = plt.figure(figsize=(W, H), facecolor=PAGE_BG)
    if title:
        fig.text(0.3 / W, (H - 0.2) / H, title, fontsize=16, fontweight="bold",
                 color=TITLE_COLOR, va="top")
    grid_top = H - 0.25 - title_h - head_h
    _card(fig, 0.2 / W, 0.15 / H, (W - 0.4) / W, (H - 0.3 - title_h) / H)
    for c, label in enumerate(column_labels):
        x = 0.3 + label_w + c * (cell_w + gap)
        fig.text((x + cell_w / 2) / W, (grid_top + head_h / 2) / H, label, fontsize=13,
                 fontweight="bold", color=TITLE_COLOR, ha="center", va="center")
    for r, row in enumerate(rows):
        y = grid_top - (r + 1) * cell_h - r * gap
        if row_labels:
            fig.text((0.3 + label_w / 2) / W, (y + cell_h / 2) / H, row_labels[r], fontsize=11,
                     color=SUB_COLOR, ha="center", va="center", rotation=90)
        for c, source in enumerate(row):
            x = 0.3 + label_w + c * (cell_w + gap)
            ax = fig.add_axes((x / W, y / H, cell_w / W, cell_h / H))
            ax.imshow(np.asarray(_limit(load_rgb(source)[1], min(MAX_PANEL_PX, 800))), interpolation="none")
            ax.set_axis_off()
    fig.savefig(path, format="pdf", facecolor=PAGE_BG)
    plt.close(fig)
    return path
