"""Task 5 - Violation logic.

Raises ONE alert per worker per violation, only after the violation has
persisted longer than a time threshold (default 3 s) while the worker is inside
a polygon danger zone. Per-track detections are smoothed over a short window to
suppress flicker before the timer is applied.

State is kept per track_id so the same worker never raises duplicate alerts for
one continuous violation.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Point, Polygon

from . import config


@dataclass
class TrackState:
    helmet_hist: deque = field(default_factory=lambda: deque(maxlen=config.SMOOTH_WINDOW))
    vest_hist: deque = field(default_factory=lambda: deque(maxlen=config.SMOOTH_WINDOW))
    violation_start_t: float | None = None   # when current violation began
    alerted: bool = False                     # alert already raised this episode


def _smooth(hist: deque) -> bool | None:
    """Majority vote over the window. True=present, False=missing, None=unknown."""
    vals = [v for v in hist if v is not None]
    if not vals:
        return None
    return sum(vals) >= len(vals) / 2.0


class ViolationMonitor:
    def __init__(self, zone_polygon: list[tuple[float, float]] | None = None,
                 seconds: float = config.VIOLATION_SECONDS):
        self.zone = Polygon(zone_polygon) if zone_polygon else None
        self.seconds = seconds
        self.states: dict[int, TrackState] = defaultdict(TrackState)
        self.alerts: list[dict] = []

    def _in_zone(self, box: np.ndarray) -> bool:
        if self.zone is None:
            return True  # no zone defined => whole frame is the danger zone
        # foot point = bottom-centre of the box (where the worker stands)
        cx = (box[0] + box[2]) / 2.0
        fy = box[3]
        return self.zone.contains(Point(cx, fy))

    def update(self, persons, t: float) -> list[dict]:
        """persons: list of association.Person (must carry track_id). t: seconds.

        Returns alerts newly raised on THIS frame.
        """
        new_alerts: list[dict] = []
        seen = set()

        for p in persons:
            if p.track_id is None:
                continue
            seen.add(p.track_id)
            st = self.states[p.track_id]
            st.helmet_hist.append(p.has_helmet)
            st.vest_hist.append(p.has_vest)

            helmet = _smooth(st.helmet_hist)
            vest = _smooth(st.vest_hist)
            violating = (helmet is False or vest is False) and self._in_zone(p.box)

            if violating:
                if st.violation_start_t is None:
                    st.violation_start_t = t
                elapsed = t - st.violation_start_t
                if elapsed >= self.seconds and not st.alerted:
                    missing = []
                    if helmet is False:
                        missing.append("helmet")
                    if vest is False:
                        missing.append("vest")
                    alert = {
                        "track_id": p.track_id,
                        "time_s": round(t, 2),
                        "duration_s": round(elapsed, 2),
                        "missing": missing,
                        "box": [float(v) for v in p.box],
                    }
                    self.alerts.append(alert)
                    new_alerts.append(alert)
                    st.alerted = True
            else:
                # compliant / left zone -> reset so the next episode can alert again
                st.violation_start_t = None
                st.alerted = False

        return new_alerts

    def compliance_records(self) -> dict[int, dict]:
        """Per-worker compliance summary (the Deliverable-1 output record)."""
        rec: dict[int, dict] = {}
        for tid, st in self.states.items():
            rec[tid] = {
                "track_id": tid,
                "last_helmet": _smooth(st.helmet_hist),
                "last_vest": _smooth(st.vest_hist),
                "alerted": st.alerted or any(a["track_id"] == tid for a in self.alerts),
            }
        return rec
