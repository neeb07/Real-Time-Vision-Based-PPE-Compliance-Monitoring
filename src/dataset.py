"""Task 1 - Dataset preparation.

Downloads the Roboflow "Construction Site Safety" PPE dataset, remaps its
classes onto our unified 5-class set, merges any team-labelled local frames,
reports class balance and writes a `data.yaml` ready for Ultralytics training.

Run in Colab:
    from src import dataset
    yaml_path = dataset.prepare(roboflow_api_key="xxxx")
    dataset.report_balance(yaml_path)
"""
from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

import yaml

from . import config


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def download_roboflow(api_key: str, dest: Path | None = None) -> Path:
    """Download the Construction Site Safety dataset in YOLOv8 format.

    Returns the dataset root (the folder containing data.yaml).
    """
    from roboflow import Roboflow

    dest = dest or (config.DATA_DIR / "roboflow_css")
    rf = Roboflow(api_key=api_key)
    # Public dataset: workspace "roboflow-universe-projects",
    # project "construction-site-safety". Version 1 is YOLOv8 format.
    project = rf.workspace("roboflow-universe-projects").project(
        "construction-site-safety"
    )
    version = project.version(1)
    ds = version.download("yolov8", location=str(dest))
    return Path(ds.location)


# --------------------------------------------------------------------------- #
# Remap raw classes -> unified 5-class set
# --------------------------------------------------------------------------- #
def _load_raw_names(raw_root: Path) -> list[str]:
    with open(raw_root / "data.yaml") as f:
        meta = yaml.safe_load(f)
    names = meta["names"]
    if isinstance(names, dict):  # {0: 'Person', ...}
        names = [names[i] for i in sorted(names)]
    return names


def remap_dataset(raw_root: Path, out_root: Path | None = None) -> Path:
    """Rewrite every label file so class ids match config.CLASSES.

    Boxes whose raw class is not in the remap table are discarded.
    Images with no surviving boxes are still kept (valid negatives).
    """
    out_root = out_root or (config.DATA_DIR / "ppe_unified")
    raw_names = _load_raw_names(raw_root)

    # raw id -> unified id (or None to drop)
    raw_id_to_unified: dict[int, int | None] = {}
    for raw_id, raw_name in enumerate(raw_names):
        unified_name = config.ROBOFLOW_CSS_REMAP.get(raw_name)
        raw_id_to_unified[raw_id] = (
            config.CLASS_TO_ID[unified_name] if unified_name else None
        )

    for split in ("train", "valid", "test"):
        src_img = raw_root / split / "images"
        src_lbl = raw_root / split / "labels"
        if not src_img.exists():
            continue
        dst_img = out_root / split / "images"
        dst_lbl = out_root / split / "labels"
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)

        for img in src_img.iterdir():
            shutil.copy2(img, dst_img / img.name)
            lbl = src_lbl / (img.stem + ".txt")
            new_lines: list[str] = []
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    parts = line.split()
                    if not parts:
                        continue
                    new_id = raw_id_to_unified.get(int(parts[0]))
                    if new_id is None:
                        continue
                    new_lines.append(" ".join([str(new_id), *parts[1:]]))
            (dst_lbl / (img.stem + ".txt")).write_text("\n".join(new_lines))

    _write_yaml(out_root)
    return out_root


def _write_yaml(root: Path) -> Path:
    data = {
        "path": str(root.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {i: n for i, n in enumerate(config.CLASSES)},
    }
    yaml_path = root / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return yaml_path


# --------------------------------------------------------------------------- #
# Merge team-labelled local frames (optional)
# --------------------------------------------------------------------------- #
def merge_local(local_root: Path, unified_root: Path, split: str = "train") -> None:
    """Merge a folder of locally-labelled frames (already in our 5-class YOLO
    format) into the unified dataset. local_root must contain images/ and labels/.
    """
    dst_img = unified_root / split / "images"
    dst_lbl = unified_root / split / "labels"
    for img in (local_root / "images").iterdir():
        shutil.copy2(img, dst_img / img.name)
        lbl = local_root / "labels" / (img.stem + ".txt")
        if lbl.exists():
            shutil.copy2(lbl, dst_lbl / lbl.name)


# --------------------------------------------------------------------------- #
# Class-balance report (Task 1 deliverable)
# --------------------------------------------------------------------------- #
def report_balance(unified_root: Path) -> dict[str, Counter]:
    """Count instances per class per split and print a table + imbalance hints."""
    result: dict[str, Counter] = {}
    for split in ("train", "valid", "test"):
        lbl_dir = unified_root / split / "labels"
        if not lbl_dir.exists():
            continue
        c: Counter = Counter()
        for lbl in lbl_dir.glob("*.txt"):
            for line in lbl.read_text().splitlines():
                if line.strip():
                    c[config.CLASSES[int(line.split()[0])]] += 1
        result[split] = c

    print(f"{'class':<12}" + "".join(f"{s:>10}" for s in result))
    for cls in config.CLASSES:
        row = "".join(f"{result[s].get(cls, 0):>10}" for s in result)
        print(f"{cls:<12}{row}")

    # Imbalance hint on the training split
    train = result.get("train", Counter())
    if train:
        hi = max(train.values())
        print("\nSuggested loss weights (inverse-frequency, train split):")
        for cls in config.CLASSES:
            n = train.get(cls, 1)
            print(f"  {cls:<12} weight = {hi / max(n, 1):.2f}  (n={n})")
        print(
            "\nFixes available: (a) Ultralytics copy-paste/mosaic/HSV augmentation "
            "(already on by default), (b) oversample images containing rare "
            "classes, (c) pass class weights to a weighted loss."
        )
    return result


def prepare(roboflow_api_key: str, local_frames: Path | None = None) -> Path:
    """One-call pipeline: download -> remap -> (merge) -> yaml. Returns data.yaml."""
    raw = download_roboflow(roboflow_api_key)
    unified = remap_dataset(raw)
    if local_frames:
        merge_local(local_frames, unified)
    report_balance(unified)
    return unified / "data.yaml"
