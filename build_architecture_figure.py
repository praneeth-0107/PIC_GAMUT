"""Draw the PIC-Gamut architecture diagram as a vector PDF for the paper.

All blocks share one colour, and every arrow has the same colour, width and
head size. Arrows are straight or right-angled, start on one block edge and end
with their head touching the next block edge. Text is centred in each block and
checked to fit inside it with a margin.

Writes research_paper/figures/pic_gamut_architecture.pdf and a PNG preview.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Path as MplPath

OUT = Path(__file__).resolve().parent / "research_paper" / "figures"

BOX_FACE = "#EAF1F8"
BOX_EDGE = "#4A6A8A"
TEXT = "#1F2A36"
ARROW = "#3B4B5C"
ARROW_WIDTH = 1.2
HEAD = "-|>,head_length=0.6,head_width=0.3"
HEAD_SCALE = 10
TITLE_SIZE, BODY_SIZE = 9, 8   # printed size: the figure is drawn at the text width
TITLE_STEP, LINE_STEP = 0.56, 0.48   # vertical space per title / body line (data units)
MARGIN = 0.10                       # minimum gap between text and box edge (data units)

# name: (x, y, width, height, title, lines)
BLOCKS = {
    "input": (0.1, 3.75, 3.1, 2.3, "Input image", ["sRGB JPEG", "3 colour channels"]),
    "cnn": (4.3, 7.1, 4.5, 2.3, "PIC-Gamut CNN", ["U-Net-like predictor", "2 down / 2 up stages", "972,421 parameters"]),
    "fields": (10.0, 7.1, 4.5, 2.3, "Control fields", ["Exponent, curvature,", "lightness, chroma, hue", "Bounded, per pixel"]),
    "transform": (4.3, 3.75, 4.5, 2.3, "Colour transform", ["sRGB linearisation", "D65 XYZ conversion", "OKLab (L, C, h)"]),
    "mapper": (10.0, 3.75, 4.5, 2.3, "Gamut mapper", ["OKLab field adjustment", "12-step boundary search", "Compression + bend"]),
    "output": (15.7, 3.75, 3.8, 2.3, "Output image", ["Linear Adobe RGB", "Adobe RGB encoding", "Clamp to [0, 1]"]),
    "target": (4.3, 0.6, 4.5, 1.9, "Reference target", ["Adobe RGB (1998)", "16-bit TIFF"]),
    "loss": (10.0, 0.6, 4.5, 1.9, "Training objective", ["RGB, CIEDE2000, XYZ", "Rotation, smoothness"]),
}


def edge(name: str, side: str, frac: float = 0.5) -> tuple[float, float]:
    """Point on one side of a block; frac runs left-to-right or bottom-to-top."""
    x, y, w, h = BLOCKS[name][:4]
    return {"left": (x, y + h * frac), "right": (x + w, y + h * frac),
            "top": (x + w * frac, y + h), "bottom": (x + w * frac, y)}[side]


# Data flow of the method (Sec. 3): the CNN sees the sRGB input and predicts two fields.
# The exponent field e drives the adaptive linearisation in the colour transform, the
# curvature field kappa drives the gamut mapper. Each arrow is a list of points; the head is
# drawn at the last point, touching the receiving block.
in_top, cnn_left = edge("input", "top"), edge("cnn", "left")
e_out, kappa_out = edge("fields", "bottom", 0.25), edge("fields", "bottom", 0.75)
tr_top = edge("transform", "top")
ROW_GAP_Y = (BLOCKS["transform"][1] + BLOCKS["transform"][3] + BLOCKS["cnn"][1]) / 2
out_bottom, loss_right = edge("output", "bottom"), edge("loss", "right")
ARROWS = [
    [edge("input", "right"), edge("transform", "left")],
    [in_top, (in_top[0], cnn_left[1]), cnn_left],
    [edge("cnn", "right"), edge("fields", "left")],
    [e_out, (e_out[0], ROW_GAP_Y), (tr_top[0], ROW_GAP_Y), tr_top],
    [kappa_out, (kappa_out[0], BLOCKS["mapper"][1] + BLOCKS["mapper"][3])],
    [edge("transform", "right"), edge("mapper", "left")],
    [edge("mapper", "right"), edge("output", "left")],
    [out_bottom, (out_bottom[0], loss_right[1]), loss_right],
    [edge("target", "right"), edge("loss", "left")],
]
# Labels naming what each field arrow carries: (x, y, text, ha, va)
LABELS = [
    (e_out[0] - 0.12, (e_out[1] + ROW_GAP_Y) / 2, r"exponent $e$", "right", "center"),
    (kappa_out[0] + 0.12, (kappa_out[1] + BLOCKS["mapper"][1] + BLOCKS["mapper"][3]) / 2,
     r"$\kappa,\ \ell,\ g,\ \phi$", "left", "center"),
]


def draw():
    fig, ax = plt.subplots(figsize=(6.32, 6.32 * 9.6 / 19.6))
    ax.set_xlim(0, 19.6)
    ax.set_ylim(0.2, 9.8)
    ax.set_aspect("equal")
    ax.set_position((0, 0, 1, 1))
    ax.axis("off")

    texts = []
    for name, (x, y, w, h, title, lines) in BLOCKS.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                    facecolor=BOX_FACE, edgecolor=BOX_EDGE, linewidth=1.0, zorder=2))
        block = TITLE_STEP + LINE_STEP * len(lines)
        top = y + h / 2 + block / 2           # text block centred vertically
        cx = x + w / 2                        # and horizontally
        items = [(title, TITLE_SIZE, "bold", top)]
        items += [(line, BODY_SIZE, "normal", top - TITLE_STEP - LINE_STEP * i) for i, line in enumerate(lines)]
        for text, size, weight, ty in items:
            t = ax.text(cx, ty, text, ha="center", va="top", fontsize=size, fontweight=weight,
                        color=TEXT, zorder=3)
            texts.append((name, t))

    for points in ARROWS:
        codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1)
        ax.add_patch(FancyArrowPatch(path=MplPath(points, codes), arrowstyle=HEAD,
                                     mutation_scale=HEAD_SCALE, color=ARROW, linewidth=ARROW_WIDTH,
                                     shrinkA=0, shrinkB=0, joinstyle="miter", capstyle="butt", zorder=4))
    for lx, ly, text, ha, va in LABELS:
        ax.text(lx, ly, text, ha=ha, va=va, fontsize=BODY_SIZE, style="italic", color=TEXT, zorder=5)

    # Centre each block's text exactly, using the measured ink extents.
    fig.canvas.draw()
    to_data = ax.transData.inverted()
    for name in BLOCKS:
        own = [t for n, t in texts if n == name]
        ys = [to_data.transform(t.get_window_extent())[:, 1] for t in own]
        lo, hi = min(y.min() for y in ys), max(y.max() for y in ys)
        bx, by, bw, bh = BLOCKS[name][:4]
        shift = (by + bh / 2) - (lo + hi) / 2
        for t in own:
            t.set_y(t.get_position()[1] + shift)

    # Check that every line of text sits inside its block with at least MARGIN to spare.
    fig.canvas.draw()
    problems = []
    for name, t in texts:
        (x0, y0), (x1, y1) = to_data.transform(t.get_window_extent())
        bx, by, bw, bh = BLOCKS[name][:4]
        if x0 < bx + MARGIN or x1 > bx + bw - MARGIN or y0 < by + MARGIN or y1 > by + bh - MARGIN:
            problems.append(f"{name}: '{t.get_text()}'")
    if problems:
        raise SystemExit("Text too close to a box edge:\n  " + "\n  ".join(problems))

    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / "pic_gamut_architecture.pdf"
    # If the file is open in a viewer, write a copy to figures/upload (or a numbered folder).
    for candidate in [pdf] + [OUT / f"upload{n or ''}" / pdf.name for n in range(10)]:
        try:
            candidate.parent.mkdir(exist_ok=True)
            fig.savefig(candidate)
            pdf = candidate
            break
        except PermissionError:
            print(f"{candidate} is locked; trying another location")
    fig.savefig(pdf.with_name("pic_gamut_architecture_preview.png"), dpi=300)
    plt.close(fig)
    print(pdf)


if __name__ == "__main__":
    draw()
