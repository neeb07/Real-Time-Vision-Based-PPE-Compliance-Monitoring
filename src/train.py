"""Task 2 - Detector comparison (training half).

Fine-tunes two detectors from different families on the unified dataset:
  * YOLO  (one-stage CNN)     -> config.YOLO_MODEL
  * RT-DETR (transformer)     -> config.RTDETR_MODEL

Run in Colab:
    from src import train
    train.train_yolo("data/ppe_unified/data.yaml")
    train.train_rtdetr("data/ppe_unified/data.yaml")
"""
from __future__ import annotations

from pathlib import Path

from . import config


def _train(model_name: str, data_yaml: str, run_name: str, **kw):
    from ultralytics import YOLO, RTDETR

    cls = RTDETR if "rtdetr" in model_name.lower() else YOLO
    model = cls(model_name)
    model.train(
        data=data_yaml,
        epochs=kw.get("epochs", config.EPOCHS),
        imgsz=kw.get("imgsz", config.IMG_SIZE),
        batch=kw.get("batch", config.BATCH),
        project=str(config.RUNS_DIR),
        name=run_name,
        patience=kw.get("patience", 15),
        seed=0,
        exist_ok=True,
    )
    best = config.RUNS_DIR / run_name / "weights" / "best.pt"
    print(f"[{run_name}] best weights -> {best}")
    return best


def train_yolo(data_yaml: str, **kw) -> Path:
    return _train(config.YOLO_MODEL, data_yaml, "yolo_ppe", **kw)


def train_rtdetr(data_yaml: str, **kw) -> Path:
    return _train(config.RTDETR_MODEL, data_yaml, "rtdetr_ppe", **kw)
