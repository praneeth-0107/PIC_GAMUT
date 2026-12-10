"""Arrange the downloaded image pairs into the train / val / test split used in the paper.

The pairs come from the colour gamut mapping dataset of Le et al. (Canon EOS-1Ds Mark III,
NUS raw images): an 8-bit sRGB JPEG and a 16-bit Adobe RGB (1998) TIFF per image.
Download the sRGB and Adobe RGB archives of that dataset and extract them, then run

    python prepare_dataset.py --srgb <folder with the sRGB JPEGs> --adobe <folder with the Adobe RGB TIFFs>

The script searches both folders recursively for the image names listed in splits/*.txt
and copies them to dataset_split/<split>/input and dataset_split/<split>/target.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def index(folder: Path, suffixes: tuple[str, ...]) -> dict[str, Path]:
    found = {}
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in suffixes:
            found.setdefault(p.stem, p)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--srgb", required=True, type=Path, help="folder with the sRGB JPEG files")
    ap.add_argument("--adobe", required=True, type=Path, help="folder with the Adobe RGB TIFF files")
    ap.add_argument("--out", default=ROOT / "dataset_split", type=Path)
    a = ap.parse_args()
    srgb = index(a.srgb, (".jpg", ".jpeg"))
    adobe = index(a.adobe, (".tif", ".tiff"))
    missing = []
    for split in ("train", "val", "test"):
        stems = (ROOT / "splits" / f"{split}.txt").read_text().split()
        for kind in ("input", "target"):
            (a.out / split / kind).mkdir(parents=True, exist_ok=True)
        for stem in stems:
            if stem not in srgb or stem not in adobe:
                missing.append(stem)
                continue
            shutil.copy2(srgb[stem], a.out / split / "input" / srgb[stem].name)
            shutil.copy2(adobe[stem], a.out / split / "target" / adobe[stem].name)
        print(f"{split}: {len(stems)} pairs listed")
    if missing:
        raise SystemExit(f"{len(missing)} image(s) not found, e.g. {missing[:5]}")
    print("done; check the pairs with: python validate_dataset.py")


if __name__ == "__main__":
    main()
