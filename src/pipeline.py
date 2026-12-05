"""End-to-end pipeline: raw video -> per-worker compliance record + alerts.

Ties Tasks 3-5 together:
    detect+track (ByteTrack) -> PPE->person association -> violation monitor
and writes an annotated demo video (tracking IDs + live alerts) plus a JSON
compliance log. This is what the 2-minute demo video is recorded from.

Run in Colab:
    from src import pipeline
    pipeline.run("clip.mp4", weights="weights/best.pt",
                 zone="zones/example_zone.json", out="outputs/demo.mp4")
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import association, config, violation


def _load_zone(zone_path: str | None):
    if not zone_path:
        return None
    data = json.loads(Path(zone_path).read_text())
    return [tuple(pt) for pt in data["polygon"]]


def run(video: str, weights: str, zone: str | None = None,
        out: str | None = None) -> dict:
    from ultralytics import YOLO, RTDETR

    cls = RTDETR if "rtdetr" in str(weights).lower() else YOLO
    model = cls(weights)
    names = {i: n for i, n in enumerate(config.CLASSES)}

    zone_poly = _load_zone(zone)
    monitor = violation.ViolationMonitor(zone_poly)

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    out = out or str(config.OUTPUTS_DIR / "demo.mp4")
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_idx = 0
    for res in model.track(
        source=video, tracker="bytetrack.yaml", persist=True, stream=True,
        conf=config.CONF_THRESHOLD, iou=config.IOU_NMS, verbose=False,
    ):
        frame_idx += 1
        t = frame_idx / fps
        img = res.orig_img.copy()

        detections = []
        if res.boxes is not None and len(res.boxes):
            ids = (res.boxes.id.cpu().numpy().astype(int)
                   if res.boxes.id is not None
                   else [None] * len(res.boxes))
            for box, cid, tid in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.cls.cpu().numpy().astype(int),
                ids,
            ):
                detections.append(
                    {"cls": names[cid], "box": box.tolist(),
                     "track_id": int(tid) if tid is not None else None}
                )

        persons = association.associate(detections)
        new_alerts = monitor.update(persons, t)
        _draw(img, persons, zone_poly, new_alerts)
        writer.write(img)

    writer.release()

    log = {
        "compliance_records": monitor.compliance_records(),
        "alerts": monitor.alerts,
        "frames": frame_idx,
    }
    log_path = config.OUTPUTS_DIR / "compliance_log.json"
    log_path.write_text(json.dumps(log, indent=2, default=str))
    print(f"Demo video -> {out}")
    print(f"Compliance log -> {log_path}  ({len(monitor.alerts)} alerts)")
    return log


def _draw(img, persons, zone_poly, new_alerts):
    if zone_poly:
        pts = np.array(zone_poly, np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], True, (0, 165, 255), 2)
    for p in persons:
        x1, y1, x2, y2 = (int(v) for v in p.box)
        viol = association.is_violation(p)
        color = (0, 0, 255) if viol else (0, 200, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"ID {p.track_id}"
        if p.has_helmet is False:
            label += " NO-HELMET"
        if p.has_vest is False:
            label += " NO-VEST"
        cv2.putText(img, label, (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    for a in new_alerts:
        cv2.putText(img, f"ALERT id{a['track_id']} missing {','.join(a['missing'])}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
