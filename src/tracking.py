"""Task 4 - Multi-object tracking + MOT metrics.

Uses Ultralytics' built-in ByteTrack to assign stable IDs to `person` boxes
across frames, and (when ground-truth tracks are supplied in MOT16 format)
computes MOTA, IDF1 and ID switches with the `motmetrics` library.

Run in Colab:
    from src import tracking
    tracking.track_video("clip.mp4", weights="weights/best.pt")
    # If you have GT tracks for that clip:
    tracking.mot_metrics("gt.txt", "outputs/tracks.txt")
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config


def track_video(video: str, weights: str, out_txt: str | None = None):
    """Run person tracking and dump results in MOT16 format:
        frame, id, x, y, w, h, conf, -1, -1, -1
    Returns the path to the MOT results file.
    """
    from ultralytics import YOLO, RTDETR

    cls = RTDETR if "rtdetr" in str(weights).lower() else YOLO
    model = cls(weights)
    out_txt = Path(out_txt or (config.OUTPUTS_DIR / "tracks.txt"))

    person_id = config.CLASS_TO_ID["person"]
    lines: list[str] = []
    frame = 0
    for res in model.track(
        source=video,
        tracker="bytetrack.yaml",
        persist=True,
        stream=True,
        conf=config.CONF_THRESHOLD,
        iou=config.IOU_NMS,
        verbose=False,
    ):
        frame += 1
        if res.boxes is None or res.boxes.id is None:
            continue
        for box, cid, tid, conf in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.cls.cpu().numpy().astype(int),
            res.boxes.id.cpu().numpy().astype(int),
            res.boxes.conf.cpu().numpy(),
        ):
            if cid != person_id:
                continue
            x1, y1, x2, y2 = box
            lines.append(
                f"{frame},{tid},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{conf:.3f},-1,-1,-1"
            )
    out_txt.write_text("\n".join(lines))
    print(f"Tracks (MOT16) -> {out_txt}  ({frame} frames)")
    return out_txt


def _load_mot(path: str) -> dict[int, list]:
    """frame -> list of (id, x, y, w, h)."""
    import csv

    frames: dict[int, list] = {}
    with open(path) as f:
        for row in csv.reader(f):
            if not row or not row[0].strip():
                continue
            fr, tid, x, y, w, h = (float(v) for v in row[:6])
            frames.setdefault(int(fr), []).append((int(tid), x, y, w, h))
    return frames


def mot_metrics(gt_txt: str, pred_txt: str) -> dict:
    """Compute MOTA, IDF1 and ID switches. gt_txt and pred_txt are MOT16 files."""
    import motmetrics as mm

    gt = _load_mot(gt_txt)
    pred = _load_mot(pred_txt)
    acc = mm.MOTAccumulator(auto_id=True)

    for frame in sorted(set(gt) | set(pred)):
        g = gt.get(frame, [])
        p = pred.get(frame, [])
        g_ids = [r[0] for r in g]
        p_ids = [r[0] for r in p]
        g_boxes = np.array([r[1:] for r in g]) if g else np.empty((0, 4))
        p_boxes = np.array([r[1:] for r in p]) if p else np.empty((0, 4))
        dists = mm.distances.iou_matrix(g_boxes, p_boxes, max_iou=0.5)
        acc.update(g_ids, p_ids, dists)

    mh = mm.metrics.create()
    summary = mh.compute(
        acc, metrics=["mota", "idf1", "num_switches"], name="clip"
    )
    out = {
        "MOTA": float(summary["mota"].iloc[0]),
        "IDF1": float(summary["idf1"].iloc[0]),
        "ID_switches": int(summary["num_switches"].iloc[0]),
    }
    (config.OUTPUTS_DIR / "mot_metrics.txt").write_text(str(out))
    print(out)
    return out
