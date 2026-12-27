# OmniInspect-AI Phase 2 Features Documentation

This document describes the two Phase 2 features implemented on top of the baseline OmniInspect-AI pipeline (`YOLOv8n + PatchCore + Condition Telemetry + 3-Way Selective Triage`), their configuration keys, CLI commands, empirical evaluation results on the **real MVTec AD `bottle` dataset**, and known limitations.

> [!NOTE]
> **Data Provenance Disclosure**
> - **Inspection images & splits**: Real MVTec AD `bottle` dataset (292 unique images across deterministic leak-free splits in `splits/bottle.json`: 188 `patchcore_fit`, 21 `normal_val`, 30 `yolo_train`, 21 `val`, 52 `test`).
> - **Feature 2 evaluation**: Evaluated strictly on the 52 held-out **real** `test` images under deterministic `src/shifts.py` perturbations (Levels 0–4 across 6 shift types).
> - **Feature 1 feedback data**: **Simulated** reviewer feedback (`data/feedback/feedback.parquet`, `is_simulated=True`) generated strictly from the `train`/`val` splits (`59` images, `944` quadrant records) using ground-truth masks and two simulated reviewer styles (`sim_reviewer_strict`, `sim_reviewer_sensitive`). Zero `test`-split images are used in simulation or training.

---

## Feature 2: Automatic Image-Condition Correction Before Inference

### Overview
Located in [`src/preprocessing/condition_corrector.py`](../src/preprocessing/condition_corrector.py) and integrated optionally into [`InspectionPipeline`](../src/app/inspector.py):

1. **Condition & Severity Classification**: Measures `cond_mean_brightness`, `cond_contrast`, and `cond_blur_laplacian_var`, classifying each frame into `nominal`, `mild`, `moderate`, or `severe`.
2. **Bounded Optical Repairs (`correct(image, conditions)`)**:
   - **Low brightness / glare**: Gamma correction with `gamma = clip(log(brightness) / log(target_brightness), min_gamma, max_gamma)`.
   - **Low contrast**: CLAHE on the `L` channel in LAB color space capped at `max_clip_limit`.
   - **Focus blur**: Unsharp masking with strength scaled by Laplacian-variance deficit and capped at `max_strength`.
3. **Severe-Bypass Rule**: Severely degraded inputs (e.g., Level 4 brightness `< 0.25`, contrast `< 0.12`, blur `< 1.5`, or pre-correction embedding distance `> max_embedding_distance_ratio * embedding_cutoff`) skip correction and route directly to `REVIEW`.
4. **Strict Post-Correction Safety Rules**: Even after correction, an image is routed to `REVIEW` if **any** of the following hold:
   - Re-measured optical conditions remain outside `nominal_ranges` (`still_non_nominal`).
   - Post-correction PatchCore k-NN embedding distance is larger than pre-correction embedding distance (`after_emb_dist > before_emb_dist`).
   - Structural/histogram similarity guard fails (`SSIM < min_ssim` or Bhattacharyya histogram distance `> max_hist_distance`).
   - Corrected images are scored strictly with the same `val`-calibrated thresholds (`t_low`, `t_high`, `embedding_cutoff`) as clean images.

### Configuration (`configs/config.yaml` → `condition_correction:`)
```yaml
condition_correction:
  enabled: false                      # Default OFF so baseline behavior is unchanged
  nominal_ranges:
    min_brightness: 0.45
    max_brightness: 0.80
    min_contrast: 0.25
    min_blur_laplacian_var: 8.0
  severity_cutoffs:
    min_brightness: 0.25
    max_brightness: 0.85
    min_contrast: 0.12
    min_blur_laplacian_var: 1.5
    max_embedding_distance_ratio: 3.5
  gamma:
    target_brightness: 0.54
    min_gamma: 0.65
    max_gamma: 1.75
  clahe:
    clip_limit: 1.5
    max_clip_limit: 2.0
    tile_grid_size: [8, 8]
  sharpen:
    target_blur_laplacian_var: 30.0
    max_strength: 0.80
    kernel_size: 5
  safety:
    min_ssim: 0.60
    max_hist_distance: 0.55
```

### Empirical Results (Real MVTec AD `bottle` Test Split)

Command:
```powershell
.\.venv\Scripts\python.exe scripts/eval_correction.py --category bottle
```
Outputs: `results/correction_eval.csv` and `results/figures/correction_before_after.png`.

#### Mean Across All 6 Shifts (Levels 0–4, 52 Test Images per Shift/Level)
| Shift Level | Setting | REVIEW Rate | Defect Escape Rate | F1 Score | Automation Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Level 0 (Clean) | OFF | 57.69% | 0.00% | 100.00% | 42.31% |
| Level 0 (Clean) | ON | 57.69% | 0.00% | 100.00% | 42.31% |
| Level 1 (Mild) | OFF | 82.37% | 0.00% | 98.63% | 17.63% |
| Level 1 (Mild) | ON | 84.62% | 0.00% | 98.85% | 15.38% |
| Level 2 (Moderate) | OFF | 94.23% | 0.00% | 96.72% | 5.77% |
| Level 2 (Moderate) | ON | 96.47% | 0.00% | 97.64% | 3.53% |
| Level 3 | OFF | 100.00% | 0.00% | 94.37% | 0.00% |
| Level 3 | ON | 100.00% | 0.00% | 94.87% | 0.00% |
| Level 4 (Severe) | OFF | 100.00% | 0.00% | 84.42% | 0.00% |
| Level 4 (Severe) | ON | 100.00% | 0.00% | 91.51% | 0.00% |

#### Notable Per-Shift Behavior (`results/correction_eval.csv`)
- **Gamma Level 2 (`gamma=0.60`)**: REVIEW rate dropped from **100.00% (OFF)** to **78.85% (ON)** (+21.15% automation coverage) with **0.00%** defect escapes and identical F1 (`98.67%`).
- **F1 improvements under shift**: `brightness` L1 (`98.67% → 100.00%`) & L2 (`94.44% → 100.00%`), `gamma` L3 (`97.37% → 98.67%`) & L4 (`83.15% → 93.83%`), `uneven_illumination` L3 (`82.76% → 84.44%`) & L4 (`50.00% → 81.82%`).
- **Why aggregate REVIEW rate did not drop across `gaussian_blur` / `brightness` / `contrast`**: The strict safety guards (`still_non_nominal` on post-sharpen Laplacian variance and `after_emb_dist > before_emb_dist` on CLAHE/gamma) force corrected images back to `REVIEW` whenever high-frequency texture changes nudge PatchCore embeddings or Laplacian variance stays below `8.0`. This preserves **0.00% defect escapes** across all 60 evaluation cells, while keeping `condition_correction.enabled: false` by default.

#### CPU Latency Comparison (`scripts/benchmark_latency.py --compare-correction`)
Command:
```powershell
.\.venv\Scripts\python.exe scripts/benchmark_latency.py --category bottle --runs 20 --warmup 5 --compare-correction
```
Outputs: `results/latency_benchmark.csv`, `results/latency_correction_comparison.csv`, `results/tables/latency_summary.md`.

| Condition & Setting | Median (ms) | 95th Pct (ms) | FPS |
| :--- | :---: | :---: | :---: |
| Clean (Correction OFF) | 501.28 | 559.66 | 2.0 |
| Clean (Correction ON — Nominal Bypass) | 494.11 | 610.39 | 2.0 |
| Mild Gamma Shift (Correction OFF) | 494.19 | 546.61 | 2.0 |
| Mild Gamma Shift (Correction ON — Active) | 1050.39 | 1150.39 | 0.9 |

- **Clean/nominal overhead**: Negligible (`-7.17 ms` within run-to-run variance; nominal bypass skips correction and pre-check).
- **Active degraded overhead**: `+556.20 ms` due to the strict pre-correction + post-correction PatchCore ResNet-18 passes and YOLO/re-measurement.

---

## Feature 1: Reviewer Feedback on Heatmaps (Adaptive Explanations)

### Overview
Located in [`src/feedback/`](../src/feedback/):
- [`store.py`](../src/feedback/store.py): Append-safe Parquet persistence (`data/feedback/feedback.parquet`) with exclusive file locking and missing-file tolerance.
- [`features.py`](../src/feedback/features.py): Splits images & anomaly maps into a `grid_size × grid_size` (`4×4`) grid `Q(row, col)`, extracts ResNet-18 `avgpool` embeddings (512-dim for image quadrant + 512-dim for heatmap quadrant) **strictly reusing `PatchCore.extractor.backbone`**, appends 16 4-connected neighborhood indicators (`1040` features total), and selects the top $K = \lfloor\sqrt{N}\rfloor$ features by mutual information (`mutual_info_classif`).
- [`model.py`](../src/feedback/model.py): Trains a multiclass `XGBClassifier` (`Remove=-1`, `Leave=0`, `Emphasize=+1`) with 3-fold stratified CV (macro OvR AUC-ROC) and enforces a cold-start guard (`min_samples=50` and $\ge 2$ classes).
- [`recolor.py`](../src/feedback/recolor.py): Suppresses (`-1`) or boosts (`+1`) predicted quadrants on a copy of the anomaly map for display only.
- **Display-Only Invariant**: [`InspectionPipeline.inspect()`](../src/app/inspector.py) finalizes `fused_score`, `patchcore_score`, and `decision` **before** running feedback recoloring, ensuring decisions and scores are identical whether `feedback` is ON or OFF.
- **Streamlit UI** ([`src/app/app.py`](../src/app/app.py)): For `REVIEW` items, renders the `Q(row, col)` overlay with native 4×4 controls (`Remove (-1)`, `Leave as is (0)`, `Emphasize (+1)`) and a `Submit feedback` button, plus side-by-side **Original heatmap** and **Adapted heatmap** panels when active.

### Configuration (`configs/config.yaml` → `feedback:`)
```yaml
feedback:
  enabled: false
  grid_size: 4
  min_samples: 50
  model_path: "artifacts/feedback_xgb.joblib"
  store_path: "data/feedback/feedback.parquet"
  cv_folds: 3
  suppress_factor: 0.0
  emphasize_factor: 1.5
```

### Empirical Results (Simulated Feedback on Train/Val Splits Only)
Commands:
```powershell
.\.venv\Scripts\python.exe scripts/simulate_feedback.py --category bottle --overwrite
.\.venv\Scripts\python.exe scripts/train_feedback_model.py --category bottle
```
Outputs: `data/feedback/feedback.parquet`, `artifacts/feedback_xgb.joblib`, `results/feedback_eval.json`.

- **Data Provenance**: **SIMULATED** (`is_simulated=True`), strictly from `train`/`val` splits (`59` unique images, zero `test`-split overlap).
- **Sample Count ($N$)**: `944` quadrant records (`Remove (-1)=453`, `Leave (0)=361`, `Emphasize (+1)=130`) across two simulated reviewer styles (`sim_reviewer_strict`, `sim_reviewer_sensitive`) with `5%` label noise.
- **MI Selected Features ($K = \lfloor\sqrt{944}\rfloor$)**: `30`.
- **Stratified 3-Fold CV Macro OvR AUC-ROC**: **`0.9283`**.
- **Decision & Score Invariance**: Verified via `tests/test_feedback.py::TestFeedbackPipelineInvariants::test_decisions_and_scores_identical_with_feedback_on_vs_off`.

---

## Single-Command Runner & Dashboard Launch

```powershell
# Run baseline + Phase 2 evaluations together
.\.venv\Scripts\python.exe scripts/run_all.py --categories bottle --seeds 42 --n_bootstraps 500 --phase2

# Launch interactive Streamlit dashboard
.\.venv\Scripts\streamlit.exe run src/app/app.py

# Run full Pytest suite
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Known Limitations & Assumptions
1. **CPU-Only Execution**: On `900×900` MVTec `bottle` images, baseline median latency is ~`510.4 ms` (~`2.0 FPS`), and active Feature 2 correction adds ~`+556 ms` because of the strict pre-vs-post PatchCore ResNet-18 embedding check.
2. **Simulated Feedback**: No human inspector labels exist in the repository; Feature 1's `0.9283` CV AUC-ROC is measured on deterministic mask-derived simulated feedback with `5%` label noise.
3. **Optional Reviewer Clustering**: Per-reviewer clustering (Manhattan distance + HDBSCAN) was marked optional and skipped to keep dependencies minimal and core deliverables focused.
4. **Safety-First Correction Tradeoff**: Because post-correction safety checks route `still_non_nominal` or embedding-increased images back to `REVIEW`, automated coverage gains appear mainly on moderate gamma dimming (`gamma` Level 2), while blur and contrast shifts remain conservative (`REVIEW`).
