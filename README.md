# Real-Time Vision-Based PPE Compliance Monitoring — Deliverable 1

A measured pipeline that turns raw construction-site video into a **per-worker
compliance record**: it detects people, decides whether each wears a helmet and
a hi-vis vest, tracks workers across frames, and raises **one alert per worker
per violation** only when the violation lasts longer than a time threshold
inside a marked danger zone.

Course: AIC-304 Computer Vision — BS (Artificial Intelligence), 7th semester.

## Classes
`person, helmet, no_helmet, vest, no_vest`

## Repository layout
```
src/
  config.py          # all tunable settings + class remap table
  dataset.py         # Task 1: download, remap, merge, class-balance report
  train.py           # Task 2: fine-tune YOLO and RT-DETR
  evaluate.py        # Task 2: mAP@0.5, mAP@0.5:0.95, per-class recall, FPS
  association.py     # Task 3: PPE -> person binding (IoA rule; pose = bonus)
  tracking.py        # Task 4: ByteTrack + MOTA / IDF1 / ID-switches
  violation.py       # Task 5: polygon zone + time threshold + smoothing + dedup
  pipeline.py        # Tasks 3-5 end-to-end: video -> demo.mp4 + compliance log
  error_analysis.py  # Task 6: bucket failures by cause + crops
  fetch_footage.py   # fetch CC-licensed construction clips from the internet
  local_labeling.py  # Task 1 local subset: extract frames + pre-label for review
notebooks/
  deliverable1_colab.ipynb   # run everything on a Colab GPU
zones/example_zone.json      # example danger-zone polygon
weights/                     # final chosen weights (submitted)
requirements.txt             # pinned dependencies
```

## How to run (Google Colab — recommended)
1. Push this repo to GitHub.
2. Open <https://colab.research.google.com> → **GitHub** tab → pick
   `notebooks/deliverable1_colab.ipynb`.
3. `Runtime → Change runtime type → GPU`.
4. In the notebook, set `GITHUB_REPO` and paste your free **Roboflow API key**
   (roboflow.com → Settings → API).
5. Run the cells top to bottom.

### Dataset
We fine-tune on the Roboflow **Construction Site Safety** PPE dataset, whose raw
classes are remapped (`src/config.py → ROBOFLOW_CSS_REMAP`) onto our 5-class set.
Unlike the bare "Hard Hat Workers" set, it contains both helmet **and** vest
(plus their `NO-` variants), which Deliverable 1 requires. Any team-labelled
local frames (already in 5-class YOLO format) can be merged with
`dataset.merge_local(...)`.

### Local subset (Task 1 local frames)
The deliverable asks for >=100 frames the team labels itself. Two routes, both
in notebook section **1b**:
- `fetch_footage.from_wikimedia()` downloads CC BY-SA construction clips from
  Wikimedia Commons (no key, keep the printed attribution), or
- upload your own short phone clip for genuinely *local* footage.

Then `local_labeling.extract_frames()` + `autolabel()` pre-label the frames with
the trained model so you only *correct* boxes (LabelImg/Roboflow) instead of
drawing them all, before `dataset.merge_local()` folds them in.

> Downloads must run in **Colab** — the dev sandbox blocks video CDNs. Internet
> stock footage is not genuinely "local site" footage; note this in the write-up
> if your rubric checks provenance.

## Design decisions (fill in with your measured numbers)
- **Detector choice:** compare `detector_comparison.md` and keep the model that
  best balances mAP against FPS for a modest local machine. Copy its weights to
  `weights/best.pt`.
- **PPE→person association:** Intersection-over-PPE-Area, so a helmet is assigned
  to the person whose box covers the largest share of it — robust to overlap.
- **Violation threshold:** default **3 s** inside the danger-zone polygon, with
  5-frame majority-vote smoothing to kill flicker. Tune in `src/config.py`.

## Deliverable 1 submission checklist
- [x] Source code (this repo) + README + pinned `requirements.txt`
- [ ] Trained weights (`weights/best.pt`) + labelled local subset
- [ ] 3–4 page technical note (dataset, comparison table, chosen design, error analysis)
- [ ] 2-minute demo video (`outputs/demo.mp4`) showing tracking IDs + alerts

## Outputs produced
- `outputs/detector_comparison.{csv,md}` — Task 2 table
- `outputs/mot_metrics.txt` — Task 4 metrics
- `outputs/demo.mp4`, `outputs/compliance_log.json` — Tasks 3-5
- `outputs/failure_cases.csv` + `outputs/failure_cases/` — Task 6
