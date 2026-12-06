# Real-Time Vision-Based PPE Compliance Monitoring — Deliverable 1 Technical Note

**Course:** AIC-304 Computer Vision — BS (Artificial Intelligence), 7th semester
**Team:** `<names + roll numbers>`   **Date:** `<DD Mon 2026>`
**Repository:** https://github.com/neeb07/Real-Time-Vision-Based-PPE-Compliance-Monitoring

> Fill every `<FILL>` / `[number]` from the files in `outputs/` after running the
> notebook. Target length 3–4 pages; trim prose, keep the tables.

---

## 1. Problem and scope
A contractor's safety officer cannot watch every CCTV feed. We build a pipeline
that, from site video, detects each person and whether they wear a **helmet** and
a **hi-vis vest**, tracks each worker so one violation raises one alert, and
alerts only when a violation persists beyond a time threshold inside a danger
zone. It must run on modest local hardware and keep footage on-premises. This
note covers Deliverable 1: the measured detection → tracking → violation
pipeline and the design decisions behind it.

## 2. Dataset
- **Public base:** Roboflow *Construction Site Safety* dataset, remapped onto our
  5-class set — `person, helmet, no_helmet, vest, no_vest` (mapping in
  `src/config.py → ROBOFLOW_CSS_REMAP`; classes Mask/Cone/machinery/vehicle dropped).
- **Local subset (Task 1):** `[N]` frames from `<phone clip on campus / CC-licensed
  Wikimedia construction footage>`, pre-labelled with the trained model and then
  **hand-corrected** in `<LabelImg / Roboflow>`.
  > Provenance note: `<if stock footage was used, state that it is internet
  > CC BY-SA footage, not self-recorded local footage>`.
- **Splits:** train `[n]` / val `[n]` / test `[n]` images.

### 2.1 Class balance and imbalance handling
Instance counts per class (from the dataset cell output):

| class | train | val | test |
|-------|------:|----:|-----:|
| person    | `[n]` | `[n]` | `[n]` |
| helmet    | `[n]` | `[n]` | `[n]` |
| no_helmet | `[n]` | `[n]` | `[n]` |
| vest      | `[n]` | `[n]` | `[n]` |
| no_vest   | `[n]` | `[n]` | `[n]` |

The set is imbalanced: `<which classes are rare, e.g. no_helmet/no_vest>` are
under-represented. We addressed this with `<mosaic/HSV augmentation (default) /
oversampling rare-class images / inverse-frequency loss weights>` — see the
suggested weights printed by `dataset.report_balance`.

## 3. Detector comparison (Task 2)
Both detectors fine-tuned on the same split: imgsz `640`, `[epochs]` epochs,
batch `16`, seed `0`, on an NVIDIA `<Tesla T4>`. FPS is single-image inference on
the test split (same GPU). Source: `outputs/detector_comparison.md`.

| Model | mAP@0.5 | mAP@0.5:0.95 | recall person | recall helmet | recall no_helmet | recall vest | recall no_vest | FPS |
|-------|--------:|-------------:|--------------:|--------------:|-----------------:|------------:|---------------:|----:|
| YOLOv11s (CNN)       | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| RT-DETR-l (transformer) | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` |

### 3.1 Chosen design and why
We selected **`<YOLOv11s / RT-DETR-l>`**. Rationale (the WP2 trade-off):
- **Accuracy vs speed:** `<model>` gave `[mAP]` at `[FPS]` FPS, versus `<other>`
  at `[mAP]`/`[FPS]`. For real-time CCTV (~25 fps) we prioritise `<…>`.
- **Small objects / recall on safety-critical classes:** `<compare no_helmet /
  no_vest recall — missing these is the costly error>`.
- **Memory / deployability on a modest local machine:** `<model size, VRAM>`.
We accept `<the cost, e.g. slightly lower mAP>` to meet the frame-rate budget.

## 4. Pipeline design (Tasks 3–5)
### 4.1 PPE → person association (Task 3)
Each helmet/vest box is bound to the person whose box covers the **largest share
of the PPE box** (Intersection-over-PPE-Area, threshold `0.30`;
`src/association.py`). Using IoA rather than IoU means a small helmet is assigned
by how much of *it* sits inside a person box, which stays correct when workers
overlap; floating/unmatched PPE is ignored so it cannot raise false alerts.
*(Bonus extension: pose-keypoint association — head→helmet, torso→vest.)*

### 4.2 Multi-object tracking (Task 4)
ByteTrack assigns stable IDs to `person` boxes across frames
(`src/tracking.py`). On one labelled clip (from `tracks.txt` vs GT):

| MOTA | IDF1 | ID switches |
|-----:|-----:|------------:|
| `[ ]` | `[ ]` | `[ ]` |

> Needs ground-truth tracks (MOT16 format) for the clip; see `mot_metrics`.
> `<state how GT was obtained, or mark as pending>`.

### 4.3 Violation logic (Task 5)
A worker is in violation when helmet **or** vest is missing while standing
(foot-point) inside the danger-zone polygon. Per-track detections are smoothed by
5-frame majority vote to suppress flicker; a violation must persist
**≥ 3 s** before a single alert is raised, and the track is not re-alerted until
it becomes compliant again (`src/violation.py`). Output per worker: a compliance
record + deduplicated alert list (`outputs/compliance_log.json`). On the demo
clip: `[A]` alerts over `[F]` frames.

## 5. Error analysis (Task 6)
From `outputs/failure_cases.csv` (buckets: small object, occlusion/crowding,
look-alike/lighting, localisation). ≥5 representative cases:

| # | image | missed class | cause | proposed fix |
|---|-------|--------------|-------|--------------|
| 1 | `<file>` | `<class>` | small_object | higher imgsz / tile inference / P2 head |
| 2 | `<file>` | `<class>` | occlusion_crowding | stronger tracker assoc / lower NMS IoU |
| 3 | `<file>` | `<class>` | look_alike_or_lighting | add hard negatives (caps, orange shirts) / HSV aug |
| 4 | `<file>` | `<class>` | lighting | low-light augmentation / exposure normalisation |
| 5 | `<file>` | `<class>` | localization | more local labelled data / tune conf threshold |

## 6. Limitations and next steps
`<e.g. stock-not-local footage; MOT GT on a single short clip; vest recall at
distance; zone must be re-drawn per camera.>` Deliverable 2 will address `<…>`.

## 7. Reproducibility
Code + pinned deps in the repo; run `notebooks/deliverable1_colab.ipynb` top to
bottom on a GPU. Exact lock: `pip freeze > requirements-lock.txt`. Trained weights
`weights/best.pt`; outputs in `outputs/`.
