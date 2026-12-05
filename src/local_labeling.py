"""Task 1 (local part) - build the team's own labelled local subset.

Deliverable 1 requires >=100 frames the team labels itself from local site
footage or from scenes recreated on campus with a phone camera. This module
does as much of that work as software can:

  1. extract_frames  - pull N evenly-spaced frames from your phone/CCTV clip,
  2. autolabel        - run a trained detector to PRE-LABEL every frame in our
                        5-class YOLO format (pseudo-labels),
  3. export_for_review- lay the frames + labels out so you can open them in
                        LabelImg / Roboflow and CORRECT the boxes by hand.

Only the raw video must come from you (one short phone clip of people on/near
campus with and without helmets/vests is enough). Everything else is automated,
so the manual step shrinks to fixing a few boxes rather than drawing all of them.

Run in Colab:
    from src import local_labeling as ll
    frames_dir = ll.extract_frames('my_phone_clip.mp4', n=120)
    local_root = ll.autolabel(frames_dir, weights='weights/best.pt')
    # -> correct labels in LabelImg/Roboflow, then merge:
    from src import dataset
    dataset.merge_local(local_root, dataset.config.DATA_DIR / 'ppe_unified')
"""
from __future__ import annotations

from pathlib import Path

import cv2

from . import config


def extract_frames(video: str, n: int = 120, out: Path | None = None) -> Path:
    """Save `n` evenly-spaced frames from `video` as JPEGs."""
    out = Path(out or (config.DATA_DIR / "local" / "images"))
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        raise RuntimeError(f"Could not read frames from {video}")
    step = max(1, total // n)
    saved = 0
    idx = 0
    while saved < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imwrite(str(out / f"local_{saved:04d}.jpg"), frame)
        saved += 1
        idx += step
    cap.release()
    print(f"Extracted {saved} frames -> {out}")
    return out


def autolabel(frames_dir: Path, weights: str, conf: float = 0.25) -> Path:
    """Write YOLO-format pseudo-labels (our 5 classes) next to the frames.

    Returns the local dataset root (containing images/ and labels/), ready to
    hand-correct and then merge with dataset.merge_local().
    """
    from ultralytics import YOLO, RTDETR

    cls = RTDETR if "rtdetr" in str(weights).lower() else YOLO
    model = cls(weights)

    frames_dir = Path(frames_dir)
    root = frames_dir.parent
    lbl_dir = root / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for img in sorted(frames_dir.glob("*.jpg")):
        res = model.predict(str(img), conf=conf, verbose=False)[0]
        lines = []
        if res.boxes is not None:
            for b, c in zip(res.boxes.xywhn.cpu().numpy(),
                            res.boxes.cls.cpu().numpy().astype(int)):
                cx, cy, w, h = b
                lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (lbl_dir / (img.stem + ".txt")).write_text("\n".join(lines))

    # classes.txt so LabelImg shows the right names
    (root / "classes.txt").write_text("\n".join(config.CLASSES))
    print(f"Pseudo-labels -> {lbl_dir}")
    print("Now open this folder in LabelImg (YOLO mode) or upload to Roboflow,")
    print("fix the boxes/classes by hand, then merge with dataset.merge_local().")
    return root


def export_for_review(local_root: Path) -> None:
    """Print a short how-to for the manual correction step."""
    print(f"""
Manual correction (required for the deliverable):
  Option A - LabelImg (offline):
    pip install labelImg && labelImg {local_root/'images'} {local_root/'classes.txt'}
    Set format to YOLO. Fix every box, save.
  Option B - Roboflow (browser):
    Upload {local_root/'images'} + {local_root/'labels'} as a YOLOv8 dataset,
    correct in the annotation tool, re-export.
Keep >=100 corrected frames; this is the 'labelled local subset' you submit.
""")
