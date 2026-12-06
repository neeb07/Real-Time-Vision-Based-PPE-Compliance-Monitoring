# Real-Time Vision-Based PPE Compliance Monitoring — Deliverable 1 Technical Note

**Course:** AIC-304 Computer Vision — BS (Artificial Intelligence), 7th semester
**Team:** `<names + roll numbers>`   **Date:** `<DD Mon 2026>`
**Repository:** https://github.com/neeb07/Real-Time-Vision-Based-PPE-Compliance-Monitoring
**Hardware:** NVIDIA Tesla T4 (Google Colab)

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
  `src/config.py → ROBOFLOW_CSS_REMAP`; Mask/Cone/machinery/vehicle dropped).
- **Local subset (Task 1):** frames from CC BY-SA Wikimedia construction footage
  (and/or a campus phone clip), pre-labelled with the trained model and then
  hand-corrected in LabelImg/Roboflow.
  > Provenance note: the auto-fetched clips are internet CC BY-SA stock footage,
  > **not** self-recorded local footage.

### 2.1 Class balance and imbalance handling
Instance counts per class (`dataset.report_balance`):

| class     | train | valid | test | inv-freq loss weight |
|-----------|------:|------:|-----:|---------------------:|
| person    |   42  |   23  |   4  | 6.88 |
| helmet    |  289  |  115  |  32  | 1.00 |
| no_helmet |   92  |    9  |   7  | 3.14 |
| vest      |   45  |    6  |   2  | 6.42 |
| no_vest   |   21  |   14  |   3  | 13.76 |

**The set is very small and severely imbalanced.** `helmet` dominates (289),
while `no_vest` (21) and `vest` (45) are rare, and `person` has only 42 train
instances. This directly explains the recall failures in §3. Mitigations used:
Ultralytics default mosaic/HSV augmentation; the inverse-frequency loss weights
above are computed and reported for use in a weighted loss. **The decisive fix is
more labelled data** (full CSS dataset + local frames) and more epochs — see §6.

## 3. Detector comparison (Task 2)
Both detectors fine-tuned on the same split: imgsz 640, 50 epochs, batch 16,
seed 0, on a Tesla T4. FPS = single-image inference on the test split (same GPU).
Source: `outputs/detector_comparison.md`.

| Model | mAP@0.5 | mAP@0.5:0.95 | recall person | recall helmet | recall no_helmet | recall vest | recall no_vest | FPS |
|-------|--------:|-------------:|--------------:|--------------:|-----------------:|------------:|---------------:|----:|
| YOLOv11s (CNN)          | 0.2444 | 0.1332 | 0.00 | 0.5938 | 0.5714 | 0.00 | 0.00 | 55.4 |
| RT-DETR-l (transformer) | 0.3383 | 0.1929 | 0.00 | 0.6491 | 0.5714 | 0.00 | 0.00 | 21.9 |

**Reading the numbers.** RT-DETR-l is more accurate on every non-zero class
(mAP@0.5 0.34 vs 0.24; helmet recall 0.65 vs 0.59) but runs at **~2.5× lower FPS**
(21.9 vs 55.4). Both models score **recall 0.00 on person, vest and no_vest** —
there are too few training instances of those classes (§2.1) for either to learn
them. This is the dominant result and must be stated plainly: at present the
system reliably recognises only helmet / no-helmet.

### 3.1 Chosen design and why (the WP2 trade-off)
- **Accuracy vs frame rate:** RT-DETR-l wins on accuracy, YOLOv11s on speed.
  A 1080p/25-fps CCTV feed needs ≥25 FPS; YOLOv11s (55 FPS) leaves headroom for
  tracking + logic on a modest machine, RT-DETR-l (22 FPS) does not without a
  stronger GPU.
- **Recommendation:** adopt **YOLOv11s** for the real-time budget, *conditional on
  fixing recall* — the current accuracy of **both** models is unacceptable for a
  safety system, so the next iteration (more data, §6) matters more than the
  CNN-vs-transformer choice. If offline accuracy were the only goal, RT-DETR-l
  would be preferred.

## 4. Pipeline design (Tasks 3–5)
### 4.1 PPE → person association (Task 3)
Each helmet/vest box is bound to the person whose box covers the **largest share
of the PPE box** (Intersection-over-PPE-Area, threshold 0.30; `src/association.py`).
IoA (not IoU) means a small helmet is matched by how much of *it* lies inside a
person box, which stays correct when workers overlap; unmatched PPE is ignored so
it cannot raise false alerts. *(Bonus extension available: pose-keypoint
association — head→helmet, torso→vest.)*

### 4.2 Multi-object tracking (Task 4)
ByteTrack assigns stable IDs to `person` boxes across frames (`src/tracking.py`),
exported in MOT16 format (`outputs/tracks.txt`). Metrics on one labelled clip:

| MOTA | IDF1 | ID switches |
|-----:|-----:|------------:|
| `<pending>` | `<pending>` | `<pending>` |

> MOTA/IDF1 require ground-truth tracks for the clip. Pending because person
> recall is currently 0.00 (§3), so tracked persons are too few to evaluate
> meaningfully until the detector is retrained.

### 4.3 Violation logic (Task 5)
A worker is in violation when helmet **or** vest is missing while standing
(foot-point) inside the danger-zone polygon. Per-track detections are smoothed by
5-frame majority vote; a violation must persist **≥ 3 s** before a single alert is
raised, and the track is not re-alerted until it becomes compliant again
(`src/violation.py`). Output: `outputs/compliance_log.json`.
On the demo clip: **0 alerts** over the clip — a direct consequence of 0 person
recall (no persons detected ⇒ no PPE association ⇒ no violations), not a logic
error. The logic is verified separately on synthetic detections.

## 5. Error analysis (Task 6)
Failure causes on the test split (`outputs/failure_cases.csv`):

| cause | count |
|-------|------:|
| occlusion_crowding      | 13 |
| look_alike_or_lighting  |  9 |
| small_object            |  4 |
| localization            |  1 |

Five representative cases with fixes:

| # | image | missed class | cause | proposed fix |
|---|-------|--------------|-------|--------------|
| 1 | image_53.jpg | helmet | localization (IoU 0.45) | tune conf/NMS; more labelled helmets |
| 2 | image_55.jpg | vest | look_alike_or_lighting | add vest/no-vest data + HSV/lighting aug |
| 3 | IMG_0873-29 | person | occlusion_crowding | more person data; lower NMS IoU; stronger tracker assoc |
| 4 | IMG_1493-0 | no_vest | occlusion_crowding | add crowded-scene labels; oversample no_vest |
| 5 | mask-wearing-… | no_helmet | look_alike_or_lighting | hard negatives (caps/hats) to cut confusion |

**Root cause common to most failures:** too little training data for person, vest
and no_vest, compounded by occlusion. The fixes converge on *more and better-
balanced data* plus the loss weights from §2.1.

## 6. Limitations and next steps
1. **Data volume is the blocker.** 489 train instances (21 no_vest) gives 0 recall
   on person/vest/no_vest. Next: download the full CSS dataset, add the hand-
   labelled local frames, train ≥100 epochs with the inverse-frequency loss
   weights, and re-measure.
2. **MOT metrics pending** until person detection works (needs GT tracks on a clip).
3. **Footage is stock, not local**; danger-zone polygon must be re-drawn per camera.
These are the first targets for Deliverable 2.

## 7. Reproducibility
Code + pinned deps in the repo; run `notebooks/deliverable1_colab.ipynb` top to
bottom on a GPU. Exact lock: `pip freeze > requirements-lock.txt`. Trained weights
`weights/best.pt`; outputs regenerate from those weights in minutes (no retrain
needed except the detector comparison, which needs both models).
