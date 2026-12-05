"""Task 6 - Error analysis helper.

Runs the detector on the test split, compares predictions against ground truth,
and buckets the worst failures by likely cause (small object, occlusion,
lighting, look-alike). Saves cropped failure images + a CSV so the team can pick
>=5 cases and write a proposed fix for each in the technical note.

Run in Colab:
    from src import error_analysis
    error_analysis.collect("weights/best.pt", "data/ppe_unified/data.yaml")
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from . import config


def _yolo_to_xyxy(line: str, w: int, h: int):
    c, cx, cy, bw, bh = (float(v) for v in line.split()[:5])
    return int(c), np.array([(cx - bw / 2) * w, (cy - bh / 2) * h,
                             (cx + bw / 2) * w, (cy + bh / 2) * h])


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _bucket(gt_box, img_w, img_h, matched_iou, n_overlaps):
    area_frac = ((gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1])) / (img_w * img_h)
    if area_frac < 0.005:
        return "small_object"
    if n_overlaps >= 2:
        return "occlusion_crowding"
    if matched_iou == 0:
        return "look_alike_or_lighting"
    return "localization"


def collect(weights: str, data_yaml: str, split: str = "test",
            iou_thr: float = 0.5, max_cases: int = 30) -> pd.DataFrame:
    from ultralytics import YOLO, RTDETR

    cls = RTDETR if "rtdetr" in str(weights).lower() else YOLO
    model = cls(weights)

    with open(data_yaml) as f:
        meta = yaml.safe_load(f)
    root = Path(meta["path"])
    img_dir = root / meta.get(split, "test/images")
    out_dir = config.OUTPUTS_DIR / "failure_cases"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for img_path in sorted(img_dir.glob("*"))[:300]:
        lbl = root / split / "labels" / (img_path.stem + ".txt")
        if not lbl.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = [_yolo_to_xyxy(l, w, h) for l in lbl.read_text().splitlines() if l.strip()]

        res = model.predict(str(img_path), conf=config.CONF_THRESHOLD, verbose=False)[0]
        pred_boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.empty((0, 4))
        pred_cls = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else np.array([])

        for gc, gbox in gts:
            ious = [_iou(gbox, pb) for pb in pred_boxes]
            best = max(ious) if ious else 0.0
            right_class = any(
                _iou(gbox, pb) >= iou_thr and pc == gc
                for pb, pc in zip(pred_boxes, pred_cls)
            )
            if right_class:
                continue  # detected correctly -> not a failure
            n_overlaps = sum(1 for _, ob in gts if _iou(gbox, ob) > 0.1)
            cause = _bucket(gbox, w, h, best, n_overlaps)
            crop = img[max(0, int(gbox[1])):int(gbox[3]), max(0, int(gbox[0])):int(gbox[2])]
            crop_name = f"{img_path.stem}_{config.CLASSES[gc]}_{cause}.jpg"
            if crop.size:
                cv2.imwrite(str(out_dir / crop_name), crop)
            rows.append({
                "image": img_path.name, "missed_class": config.CLASSES[gc],
                "cause": cause, "best_iou": round(best, 3), "crop": crop_name,
            })
            if len(rows) >= max_cases:
                break
        if len(rows) >= max_cases:
            break

    df = pd.DataFrame(rows).sort_values("cause").reset_index(drop=True)
    df.to_csv(config.OUTPUTS_DIR / "failure_cases.csv", index=False)
    print(df["cause"].value_counts())
    print(f"\nCrops + CSV -> {out_dir}")
    print("Pick >=5 cases across causes and add a proposed fix for each.")
    return df
