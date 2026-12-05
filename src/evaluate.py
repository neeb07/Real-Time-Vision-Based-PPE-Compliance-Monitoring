"""Task 2 - Detector comparison (evaluation half).

Reports mAP@0.5, mAP@0.5:0.95, per-class recall and FPS for each trained
detector on the SAME split/GPU, and writes a comparison table (CSV + Markdown)
to outputs/ for the technical note.

Run in Colab:
    from src import evaluate
    evaluate.compare({
        "YOLOv11s": "runs/yolo_ppe/weights/best.pt",
        "RT-DETR-l": "runs/rtdetr_ppe/weights/best.pt",
    }, "data/ppe_unified/data.yaml")
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def _load(weights: str):
    from ultralytics import YOLO, RTDETR

    cls = RTDETR if "rtdetr" in str(weights).lower() else YOLO
    return cls(weights)


def evaluate_one(weights: str, data_yaml: str, split: str = "test") -> dict:
    model = _load(weights)
    metrics = model.val(data=data_yaml, split=split, verbose=False)

    row: dict[str, float] = {
        "mAP@0.5": float(metrics.box.map50),
        "mAP@0.5:0.95": float(metrics.box.map),
    }
    # per-class recall
    recalls = metrics.box.r  # array aligned with metrics.names order
    names = metrics.names
    for i, r in enumerate(recalls):
        row[f"recall_{names[i]}"] = float(r)

    row["FPS"] = _measure_fps(model, data_yaml, split)
    return row


def _measure_fps(model, data_yaml: str, split: str, n: int = 60) -> float:
    """Warm up, then time single-image inference on real validation images."""
    import yaml

    with open(data_yaml) as f:
        meta = yaml.safe_load(f)
    img_dir = Path(meta["path"]) / meta.get(split, "test/images")
    imgs = sorted(img_dir.glob("*"))[:n]
    if not imgs:
        return float("nan")

    model.predict(str(imgs[0]), verbose=False)  # warm up
    t0 = time.perf_counter()
    for im in imgs:
        model.predict(str(im), verbose=False, conf=config.CONF_THRESHOLD)
    dt = time.perf_counter() - t0
    return len(imgs) / dt if dt > 0 else float("nan")


def compare(weights_map: dict[str, str], data_yaml: str, split: str = "test") -> pd.DataFrame:
    rows = {name: evaluate_one(w, data_yaml, split) for name, w in weights_map.items()}
    df = pd.DataFrame(rows).T
    df = df.round(4)

    csv = config.OUTPUTS_DIR / "detector_comparison.csv"
    md = config.OUTPUTS_DIR / "detector_comparison.md"
    df.to_csv(csv)
    md.write_text(df.to_markdown())
    print(df.to_markdown())
    print(f"\nSaved -> {csv}\n       -> {md}")
    return df
