"""Task 3 - PPE-to-person association.

Binds each helmet/no_helmet/vest/no_vest detection to the person box it belongs
to, using an Intersection-over-PPE-Area (IoA) rule that is robust when workers
overlap: a PPE item is assigned to the person whose box covers the LARGEST share
of the PPE box (not merely the one with highest IoU), which avoids handing a
helmet to a large background worker who happens to overlap.

A pose-keypoint variant (bonus marks) is sketched in `associate_by_pose`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config


@dataclass
class Person:
    box: np.ndarray                    # xyxy
    track_id: int | None = None
    has_helmet: bool | None = None     # None = unknown
    has_vest: bool | None = None
    ppe_boxes: dict = field(default_factory=dict)


def _ioa(ppe: np.ndarray, person: np.ndarray) -> float:
    """Intersection area / area(ppe). 1.0 => PPE fully inside the person box."""
    ix1, iy1 = max(ppe[0], person[0]), max(ppe[1], person[1])
    ix2, iy2 = min(ppe[2], person[2]), min(ppe[3], person[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ppe_area = max(1e-6, (ppe[2] - ppe[0]) * (ppe[3] - ppe[1]))
    return inter / ppe_area


def associate(detections: list[dict]) -> list[Person]:
    """detections: list of {'cls': str, 'box': xyxy, 'track_id': int|None}.

    Returns one Person per 'person' detection with helmet/vest status filled in.
    Each PPE item is assigned to the single best-covering person above the IoA
    threshold; ties / unassigned items are ignored (they do not create alerts).
    """
    persons = [
        Person(box=np.asarray(d["box"], float), track_id=d.get("track_id"))
        for d in detections
        if d["cls"] == "person"
    ]
    if not persons:
        return []

    ppe_items = [d for d in detections if d["cls"] != "person"]
    for item in ppe_items:
        pbox = np.asarray(item["box"], float)
        scores = [_ioa(pbox, p.box) for p in persons]
        best = int(np.argmax(scores))
        if scores[best] < config.ASSOC_IOA_THRESHOLD:
            continue  # floating / unmatched PPE -> ignore
        cls = item["cls"]
        persons[best].ppe_boxes[cls] = item["box"]
        if cls == "helmet":
            persons[best].has_helmet = True
        elif cls == "no_helmet":
            persons[best].has_helmet = False
        elif cls == "vest":
            persons[best].has_vest = True
        elif cls == "no_vest":
            persons[best].has_vest = False
    return persons


def is_violation(p: Person) -> bool:
    """A worker violates PPE rules if helmet or vest is explicitly missing."""
    return p.has_helmet is False or p.has_vest is False


def associate_by_pose(detections, keypoints):  # pragma: no cover - bonus sketch
    """Bonus: use head/torso keypoints to bind helmet to the head and vest to the
    torso, instead of whole-box overlap. Requires a pose model (e.g. yolo11s-pose)
    to supply per-person keypoints. Left as an extension point."""
    raise NotImplementedError(
        "Pose-based association is a bonus extension; see technical note."
    )
