"""Central configuration for the PPE compliance pipeline (Deliverable 1).

Everything the rest of the code needs is defined here so the behaviour can be
tuned from one place and is easy to cite in the technical note.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"               # datasets live here (git-ignored)
RUNS_DIR = ROOT / "runs"               # training / eval outputs (git-ignored)
WEIGHTS_DIR = ROOT / "weights"         # final chosen weights to submit
OUTPUTS_DIR = ROOT / "outputs"         # reports, demo video, failure cases

for _p in (DATA_DIR, RUNS_DIR, WEIGHTS_DIR, OUTPUTS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Unified class set required by Deliverable 1
# --------------------------------------------------------------------------- #
# Order matters: this is the index order used in the merged dataset.
CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

# Map the raw class NAMES from the Roboflow "Construction Site Safety" dataset
# onto our unified class set. Classes not listed here are dropped.
# (Raw names as they appear in that dataset's data.yaml.)
ROBOFLOW_CSS_REMAP = {
    "Person": "person",
    "Hardhat": "helmet",
    "NO-Hardhat": "no_helmet",
    "Safety Vest": "vest",
    "NO-Safety Vest": "no_vest",
    # dropped: Mask, NO-Mask, Safety Cone, machinery, vehicle
}

# --------------------------------------------------------------------------- #
# Violation logic defaults (see src/violation.py)
# --------------------------------------------------------------------------- #
VIOLATION_SECONDS = 3.0        # a violation must persist this long to alert
SMOOTH_WINDOW = 5              # frames of majority-vote smoothing per track
ASSOC_IOA_THRESHOLD = 0.30     # min intersection-over-PPE-area to bind PPE->person
CONF_THRESHOLD = 0.35          # detector confidence gate
IOU_NMS = 0.50

# Detector backbones to compare (Task 2)
YOLO_MODEL = "yolo11s.pt"      # one-stage CNN family
RTDETR_MODEL = "rtdetr-l.pt"   # transformer family

# Training defaults (keep modest so it finishes in a Colab session)
IMG_SIZE = 640
EPOCHS = 50
BATCH = 16
