"""Draw training and validation curves from a training log (not shown in the paper).

Default log: outputs/pic_v2/training.jsonl (PIC-Gamut, five fields); pass another
training.jsonl path as the first argument, e.g. outputs/training.jsonl for the two-field run.

(a) Training loss (weighted sum of the loss terms, config.yaml weights) and
    validation loss per epoch, with the selected checkpoint marked.
(b) Training batches skipped per epoch because of a non-finite loss or gradient.

Epochs are whole numbers on both axes. Writes research_paper/figures/training_curves.pdf.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
import sys
LOG = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "pic_v2" / "training.jsonl"
OUT = ROOT / "research_paper" / "figures" / "training_curves.pdf"
WEIGHTS = {"rgb": 1.0, "delta_e": 0.05, "physical": 0.1, "curve": 0.01, "smooth": 0.02}

TRAIN, VAL = "#2a78d6", "#eb6834"          # categorical slots 1 and 2
BAR = "#7d8fa6"                             # neutral single-series fill
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def load():
    rows = [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()]
    epochs = [r["epoch"] for r in rows]
    train = [sum(w * r["train"][k] for k, w in WEIGHTS.items()) for r in rows]
    val = [r["validation_total"] for r in rows]
    skipped = [r["train"]["skipped_batches"] for r in rows]
    batches = [r["train"]["batches"] for r in rows]
    return epochs, train, val, skipped, batches


def style(ax, epochs):
    # one tick per epoch for short runs, otherwise every fifth epoch (integers only)
    ax.set_xticks(epochs if len(epochs) <= 20 else [epochs[0]] + [e for e in epochs if e % 5 == 0])
    ax.set_xlim(epochs[0] - 0.6, epochs[-1] + 0.6)
    ax.set_xlabel("Epoch", color=TEXT)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)


def main():
    epochs, train, val, skipped, batches = load()
    best = epochs[val.index(min(val))]

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.2), gridspec_kw={"wspace": 0.28})

    # (a) losses
    ax1.plot(epochs, train, color=TRAIN, linewidth=2, marker="o", markersize=4.5, label="Training (weighted)")
    ax1.plot(epochs, val, color=VAL, linewidth=2, marker="s", markersize=4.5, label="Validation")
    ax1.axvline(best, color=MUTED, linestyle="--", linewidth=1)
    ax1.annotate(f"best: epoch {best}", (best, max(train)), xytext=(5, 0), textcoords="offset points",
                 ha="left", va="top", fontsize=8, color=MUTED)
    ax1.set_ylabel("Loss", color=TEXT)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.4f}"))
    style(ax1, epochs)
    ax1.legend(loc="upper center", frameon=False, fontsize=8)
    ax1.set_title("(a) Training and validation loss", fontsize=9.5, color=TEXT, loc="left")

    # (b) skipped batches
    ax2.bar(epochs, skipped, width=0.72, color=BAR, edgecolor="white", linewidth=1)
    mean = sum(skipped) / len(skipped)
    ax2.axhline(mean, color=TEXT, linestyle="--", linewidth=1)
    ax2.text(epochs[-1] + 0.75, mean, f"mean\n{mean:.1f}", ha="left", va="center", fontsize=8, color=TEXT,
             clip_on=False)
    ax2.set_ylabel("Skipped batches (non-finite)", color=TEXT)
    ax2.set_ylim(0, 20)
    ax2.yaxis.set_major_locator(MaxNLocator(integer=True, steps=[1, 2, 5]))
    style(ax2, epochs)
    ax2.set_title(f"(b) Skipped batches: {sum(skipped)} of {sum(batches)}", fontsize=9.5, color=TEXT, loc="left")

    for candidate in (OUT, OUT.parent / "upload2" / OUT.name):
        try:
            candidate.parent.mkdir(exist_ok=True)
            fig.savefig(candidate, bbox_inches="tight", pad_inches=0.04)
            print(candidate)
            break
        except PermissionError:
            print(f"{candidate} is locked; trying another location")
    fig.savefig(candidate.with_name("training_curves_preview.png"), dpi=150, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
