# CODEX IMPLEMENTATION PLAN: ECG Arrhythmia Classification System (Team 8)

> Hand this file to Codex as the top-level task. Save a copy in the repo root as `PLAN.md`; condense sections 0, 1 and 14 into `AGENTS.md`.
> Source of truth: the Team 8 proposal (6 models, 5 AAMI classes, Streamlit app with upload, benchmarks and in-app retraining) plus the existing repo https://github.com/Mostafa-Emad-El-Din/ecg-arrhythmia-ml.

---

## 0. Operating rules for Codex

1. **Work in phases (Section 4 onward). Finish and verify one phase before starting the next.** Commit after each phase with a message `phase N: <summary>`.
2. **Phase 0 is mandatory and comes first: audit the existing repo** (Section 3). Reuse working code; do not rewrite what already works.
3. **No data leakage, ever** (Section 14). Scaler/feature fits, resampling and hyperparameter tuning touch the training split only. The test set is used once, for final evaluation.
4. **Everything is config-driven and seeded** (`configs/default.yaml`, seed 42).
5. **The app must work without the raw Kaggle CSVs** (they are not committed). Everything the app needs ships as small precomputed artifacts (Section 9).
6. **Never claim results you did not compute.** All numbers in the README, report and app come from `artifacts/reports/*.json` produced by the pipeline.
7. If something in this plan conflicts with the existing repo, keep the repo's naming where harmless, but the contracts in Sections 5, 8 and 10 (inference API, model bundle format, registry) must still hold.
8. At the end, run the Final Acceptance Checklist (Section 15) and report which items pass.

---

## 1. Project summary

| Item | Value |
|---|---|
| Task | Single-lead ECG **heartbeat** classification, 5 AAMI classes |
| Classes | 0=N (Normal), 1=S (Supraventricular ectopic), 2=V (Ventricular ectopic), 3=F (Fusion), 4=Q (Unknown/Paced) |
| Data | Kaggle `shayanfazeli/heartbeat` (derived from MIT-BIH): `mitbih_train.csv` (87,554 rows), `mitbih_test.csv` (21,892 rows) |
| Row format | 187 amplitude samples @125 Hz (already min-max scaled to [0,1], zero-padded at the end) + 1 label column (188 columns, no header) |
| Models (6) | SVM (RBF), Random Forest, XGBoost, MLP, 1D-CNN, 1D-CNN+LSTM |
| Primary metric | **Macro-F1**; also per-class recall (esp. S and V), PR-AUC, train time, single-beat latency, model size, robustness |
| App | Streamlit: Home, EDA, Predict (CSV upload), Benchmarks, Retrain |
| Stack | Python 3.11, NumPy, Pandas, SciPy, scikit-learn, XGBoost, imbalanced-learn, joblib, PyTorch (CPU-first), Streamlit, Plotly, Matplotlib, Seaborn, PyWavelets |

**Known dataset caveats (must be stated in the README and report):**
- The Kaggle files are beat-level with **no patient IDs**, so splits are not inter-patient. Reported scores are optimistic compared with a patient-wise protocol (de Chazal). Say so explicitly.
- Class imbalance is severe (N is about 83% of train). Accuracy is misleading; always lead with Macro-F1.
- This is an educational/research tool, **not a medical device**. Show a disclaimer in the app.

---

## 2. System block diagram (proposal item 7, was blank)

```mermaid
flowchart LR
  A[Kaggle MIT-BIH CSVs] --> B[data loader + validation]
  B --> C[EDA artifacts]
  B --> D[stratified 80/20 train/val split]
  D --> E[preprocess + features + imbalance handling on TRAIN only]
  E --> F1[SVM RBF]
  E --> F2[Random Forest]
  E --> F3[XGBoost]
  E --> F4[MLP]
  E --> F5[1D-CNN]
  E --> F6[1D-CNN + LSTM]
  F1 & F2 & F3 & F4 & F5 & F6 --> G[model bundles + registry.json]
  G --> H[evaluate on untouched test set]
  H --> I[benchmark.json + plots]
  G --> J[Predictor API]
  I --> K[Streamlit app]
  C --> K
  J --> K
  K --> L[Upload CSV: predict]
  K --> M[Upload labeled CSV: retrain / fine-tune]
  M --> G
```

---

## 3. Phase 0: Audit the existing repo (do this first)

The existing repo `Mostafa-Emad-El-Din/ecg-arrhythmia-ml` was not inspected while writing this plan. Codex must:

1. Clone it (or open the current workspace if it is already the repo). Create branch `feature/streamlit-app`.
2. Produce `docs/REUSE_AUDIT.md` containing:
   - the directory tree and entry points;
   - for each item below, **exists / partial / missing**, with file paths: data loading, EDA, preprocessing, feature extraction, imbalance handling, each of the 6 models, training scripts/notebooks, evaluation/metrics, saved models, any Streamlit code, requirements;
   - the metrics the repo already reports (so new numbers can be sanity-checked against them);
   - library versions in use and any bugs or leakage found (for example, scaling before the split, resampling before the split, tuning on the test set).
3. Decide per item: **reuse as-is / refactor into `src/ecgml/` / rewrite**. Prefer refactoring working notebook code into importable modules over rewriting.
4. If notebooks hold the training logic, extract it into modules and keep the notebooks as thin demos that import from `src/`.
5. If existing models were trained with a leaky protocol, retrain them under this plan and note the difference in `docs/REUSE_AUDIT.md`.
6. Adapt the target layout (Section 4) to the existing structure rather than duplicating it.

**Done when:** `docs/REUSE_AUDIT.md` is committed and the layout decision is written at its top.

---

## 4. Target repository layout

```
ecg-arrhythmia-ml/
├── AGENTS.md                  # condensed rules from this plan
├── PLAN.md                    # this file
├── README.md
├── Makefile                   # make setup | data | eda | train | eval | app | test | lint
├── requirements.txt           # runtime (app + inference + retrain); CPU torch
├── requirements-dev.txt       # pytest, ruff, nbstripout, jupyter
├── .streamlit/config.toml
├── .github/workflows/ci.yml
├── configs/default.yaml
├── data/
│   ├── raw/                   # gitignored: mitbih_train.csv, mitbih_test.csv
│   └── shipped/               # COMMITTED small files used by the app
│       ├── base_subset.npz        # ~10k stratified train beats (replay for retraining)
│       ├── test_subset.npz        # ~5k stratified test beats (quick eval in app)
│       ├── sample_beats_labeled.csv   # 100 beats, with labels (demo upload)
│       └── sample_beats_unlabeled.csv # 100 beats, no labels
├── src/ecgml/
│   ├── __init__.py
│   ├── config.py              # load/validate YAML (dataclasses or pydantic)
│   ├── constants.py           # CLASS_NAMES, CLASS_COLORS, N_SAMPLES=187
│   ├── data.py                # load, validate, split, subset builders
│   ├── preprocessing.py       # smoothing, normalization (fit/transform objects)
│   ├── features.py            # engineered features for classical models
│   ├── imbalance.py           # class weights, SMOTE/under-sampling strategies
│   ├── models/
│   │   ├── base.py            # BaseECGModel interface
│   │   ├── classical.py       # SVM, RF, XGB wrappers
│   │   └── deep.py            # MLP, CNN1D, CNNLSTM (PyTorch) + trainer
│   ├── train.py               # train one/all models, save bundles
│   ├── evaluate.py            # metrics, PR-AUC, confusion, timing, robustness
│   ├── benchmark.py           # aggregate into artifacts/reports/benchmark.json
│   ├── eda.py                 # compute EDA artifacts (json/png/parquet)
│   ├── registry.py            # model registry (list, load, register, activate)
│   ├── inference.py           # Predictor + CSV validation
│   ├── retrain.py             # in-app retraining/fine-tuning logic
│   ├── plotting.py            # Plotly/Matplotlib helpers shared by app and reports
│   └── utils.py               # seeding, timing, hashing, logging
├── scripts/
│   ├── download_data.py       # Kaggle API or manual placement instructions
│   ├── run_eda.py
│   ├── train_all.py           # CLI: --models all|svm,rf,... --config ...
│   ├── evaluate_all.py
│   ├── build_shipped_data.py  # creates data/shipped/*
│   └── export_for_app.py      # sanity check that all app artifacts exist
├── app/
│   ├── Home.py                # entry: streamlit run app/Home.py
│   ├── pages/
│   │   ├── 1_EDA.py
│   │   ├── 2_Predict.py
│   │   ├── 3_Benchmarks.py
│   │   └── 4_Retrain.py
│   └── components.py          # shared widgets, disclaimer, model selector, caching
├── artifacts/                 # COMMITTED if size allows (see Section 9)
│   ├── models/<model_id>/{model.joblib|model.pt, preprocessor.joblib, meta.json}
│   ├── registry.json
│   ├── eda/…
│   └── reports/{benchmark.json, per_model/<id>.json, figures/*.png}
├── notebooks/                 # thin demos only (EDA, training walk-through)
├── docs/{REUSE_AUDIT.md, ARCHITECTURE.md, REPORT_OUTLINE.md, DEMO_SCRIPT.md}
└── tests/
```

---

## 5. Contracts (fix these before writing models)

### 5.1 Constants
```python
CLASS_NAMES = ["N", "S", "V", "F", "Q"]
CLASS_LONG = {"N": "Normal", "S": "Supraventricular ectopic", "V": "Ventricular ectopic",
              "F": "Fusion", "Q": "Unknown / Paced"}
N_SAMPLES = 187
```

### 5.2 Model interface (`models/base.py`)
Every model, classical or deep, exposes:
```python
class BaseECGModel:
    name: str                      # "svm_rbf", "random_forest", "xgboost", "mlp", "cnn1d", "cnn_lstm"
    family: str                    # "classical" | "deep"
    def fit(self, X_train, y_train, X_val=None, y_val=None, class_weight=None, callbacks=None) -> dict
    def predict_proba(self, X) -> np.ndarray   # shape (n, 5), rows sum to 1
    def predict(self, X) -> np.ndarray         # int labels 0..4
    def save(self, dir) -> None
    @classmethod
    def load(cls, dir) -> "BaseECGModel"
    def param_count(self) -> int | None
```
- Input to all models is raw beats `X` of shape `(n, 187)`, `float32`. Each model internally owns its preprocessing/feature pipeline (stored in its bundle), so callers never worry about it.
- SVM: do **not** use `probability=True` (5-fold internal CV is too slow). Use `decision_function` (ovr) then softmax with a temperature fitted on the validation split. Label this in the app as "pseudo-confidence".

### 5.3 Model bundle format (`artifacts/models/<model_id>/`)
- `model.joblib` (classical) or `model.pt` (state_dict) plus `arch.json` (deep).
- `preprocessor.joblib` (scaler/feature pipeline fitted on train only).
- `meta.json`: `model_id`, `name`, `family`, `created_at`, `source` ("base" | "user"), `parent_id`, `seed`, `config_hash`, `train_size`, `class_counts`, `hyperparams`, `train_time_s`, `val_metrics`, `test_metrics` (base models only), `lib_versions`, `n_params`, `file_size_mb`.

### 5.4 Registry (`registry.py`, `artifacts/registry.json`)
- Lists all bundles, marks one `recommended` (best test Macro-F1 with ties broken by mean(S recall, V recall)) and one `active` per session.
- Functions: `list_models()`, `get(model_id)`, `load_predictor(model_id)`, `register(bundle_dir)`, `set_active(model_id)`.
- User-trained models go to `artifacts/user_models/<id>/` (gitignored). The registry merges both locations at runtime.

### 5.5 Predictor (`inference.py`)
```python
class Predictor:
    @classmethod
    def load(cls, model_id: str) -> "Predictor"
    def predict(self, X: np.ndarray) -> PredictionResult   # .labels, .probs, .pred_names, .confidence, .latency_ms
def read_beats_csv(file_or_path) -> BeatsFrame   # .X (n,187), .y (n,) | None, .warnings, raises ECGInputError with a user-readable message
```
CSV validation rules: accept 187 columns (unlabeled) or 188 columns (last column = label in {0..4}); auto-detect header row; reject non-numeric, NaN/inf (offer drop-rows option in the UI), wrong width, empty file, more than 50,000 rows or more than 50 MB; warn if values fall outside [0,1] and offer min-max normalization per beat.

---

## 6. Phase 1: Environment, data, shipped subsets

**Tasks**
1. `requirements.txt` with versions pinned from a working install (`pip freeze` of the tested environment). Add the CPU torch index line for Streamlit Cloud: `--extra-index-url https://download.pytorch.org/whl/cpu`.
2. `scripts/download_data.py`: try `kaggle datasets download shayanfazeli/heartbeat` (needs `~/.kaggle/kaggle.json`); if unavailable, print exact manual steps and exit non-zero. Never commit credentials or raw data.
3. `data.py`:
   - `load_mitbih(path) -> (X float32, y int64)` with assertions on shape `(*, 188)` and labels in 0..4. Assert train rows == 87,554 and test rows == 21,892 and log the class counts (record them in `artifacts/eda/class_counts.json`).
   - `stratified_split(X, y, val_size=0.2, seed=42)`.
   - Check for exact duplicate beats and for train/test overlap; report counts in EDA (do not silently drop).
4. `scripts/build_shipped_data.py` creates `data/shipped/*`:
   - `base_subset.npz`: about 10k beats from the **training split**, stratified but class-boosted (keep all F, all S up to a cap, cap N) so that rare classes are usable for retraining replay. Record the class counts.
   - `test_subset.npz`: about 5k beats stratified from the **test set** (used for quick before/after comparisons in the app).
   - the two demo CSVs (100 beats, balanced over classes where possible; the labeled one has a label column and no header).
5. Unit tests with a **synthetic beat generator** (`tests/conftest.py`) so CI runs without Kaggle data.

**Done when:** `make data` works with credentials or manual placement; tests for loaders pass; shipped files exist and total < 20 MB.

---

## 7. Phase 2: EDA (research objective)

`eda.py` + `scripts/run_eda.py` compute and save **artifacts** (JSON/Parquet/PNG) so the app only reads them:

1. Class distribution (counts, percentages, train vs test), linear and log-scale bars.
2. Mean ± std waveform per class, and a grid of 8 random beats per class. Plot R-peak index distribution per class (measure it; do not assume where the peak sits).
3. Zero-padding statistics (effective beat length per class).
4. Signal quality: min/max ranges, fraction of flat beats, duplicate counts.
5. Engineered feature summary: distribution per class for the top features; **correlation heatmap** of engineered features; **feature importance** from the trained Random Forest and XGBoost (computed after Phase 4, then written into the same folder).
6. 2-D embedding (PCA and t-SNE on a 5k stratified subsample) colored by class.
7. Effect of preprocessing: before/after smoothing example plots.

**Done when:** `artifacts/eda/` holds `*.json` plus `figures/*.png`, and `notebooks/01_eda.ipynb` just loads/plots them.

---

## 8. Phase 3: Preprocessing, features, imbalance

### 8.1 Preprocessing (`preprocessing.py`)
- Data is already min-max scaled per beat; keep an optional per-beat min-max (`beat_minmax`) for uploaded data, and an optional Savitzky-Golay smoothing (`window=7, poly=3`, toggled by config). Same transform must be applied identically at train and inference (it lives in the bundle's `preprocessor`).
- `StandardScaler` for MLP/SVM inputs, fitted on the training split only.

### 8.2 Engineered features for classical models (`features.py`)
Target about 60-90 features, vectorized with NumPy (no per-row Python loops over 87k rows):
- Global statistics: mean, std, min, max, peak-to-peak, skew, kurtosis, energy, RMS, zero-crossing rate of the demeaned beat.
- Morphology: argmax (R-peak index), peak amplitude, index and amplitude of local minima before and after the R peak, widths at 25/50/75% of peak height, area under curve, area before vs after peak.
- Segment statistics: split into 10 equal segments, mean and std each.
- Frequency: FFT band energies (5 bands), spectral entropy.
- Wavelet: `pywt.wavedec(db4, level=4)` and the energy plus std of each coefficient band.
- Config flag `features.mode: engineered | raw | both` (default `both`: engineered + raw samples down-sampled by 2). Run a small ablation (RF, raw vs engineered vs both) and save to `artifacts/reports/feature_ablation.json`.

### 8.3 Imbalance (`imbalance.py`), training split only
| Model | Strategy |
|---|---|
| Random Forest | `class_weight="balanced_subsample"` (+ optional SMOTE variant in ablation) |
| XGBoost | per-sample weights from inverse class frequency (sqrt-dampened), `tree_method="hist"` |
| SVM RBF | `class_weight="balanced"` plus `RandomUnderSampler` capping N at about 15k rows (RBF-SVC scales about O(n²)) |
| MLP / CNN / CNN+LSTM | weighted `CrossEntropyLoss` (inverse-frequency, normalized), optional focal loss (`gamma=2`) flag, optional `WeightedRandomSampler` flag |
- A comparison table (none vs class-weight vs SMOTE/oversampling) for one fast model (RF or XGB) goes to `artifacts/reports/imbalance_ablation.json` and is shown in the Benchmarks page.

**Done when:** feature extraction on 87k rows takes under about 60 s, unit tests cover shapes/NaNs/determinism, and a test asserts that no function fits on validation/test arrays (use a fit-spy in tests).

---

## 9. Phase 4: Models and training

Use `configs/default.yaml` for all hyperparameters. Defaults below.

### 9.1 Classical
- **SVM (RBF):** `C=10, gamma="scale"`, small grid on validation (`C in {1,10,100}`) using the capped, undersampled train split.
- **Random Forest:** `n_estimators=300, max_depth=None→limited by size budget (try 24), min_samples_leaf=2, n_jobs=-1`.
- **XGBoost:** `n_estimators` up to 600 with early stopping on the validation split, `max_depth=8, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8`.
- Light tuning only via `RandomizedSearchCV` on a stratified 20k sub-sample of the train split (3-fold). Log the search space and best parameters in `meta.json`.

### 9.2 Deep (PyTorch, `models/deep.py`)
Input `(B, 1, 187)` (MLP flattens).
- **MLP:** 187→256→128→64→5, BatchNorm, ReLU, Dropout 0.3.
- **1D-CNN:** 3 blocks of `Conv1d(k=7,5,3; ch=32,64,128)` + BatchNorm + ReLU + MaxPool(2) + Dropout 0.2 → GlobalAvgPool → FC(128) → 5.
- **1D-CNN+LSTM:** the same 2 conv blocks → sequence of length about 46 → BiLSTM(hidden 64, 1 layer) → last-step/mean pooling → FC → 5.
- **Trainer:** Adam `lr=1e-3, weight_decay=1e-4`, batch 256, max 40 epochs, `ReduceLROnPlateau` on val Macro-F1, **early stopping** (patience 6) on val Macro-F1, best-checkpoint restore, grad clipping 1.0, seeded, `torch.use_deterministic_algorithms(False)` but seeded loaders. Auto device (cuda if available). Emit epoch callbacks `(epoch, train_loss, val_loss, val_macro_f1)` consumed by both the CLI log and the Streamlit progress bar. Save the training curve in `meta.json`.
- Optional data augmentation flag (off by default; used in the robustness study): Gaussian noise, small amplitude scaling, small time shift.

### 9.3 Orchestration
- `scripts/train_all.py --models all` trains the six models, saves bundles to `artifacts/models/`, writes `registry.json`.
- Per model, log wall-clock training time (and device) and peak memory if cheap to get.
- **Size budget for committing models:** each file < 50 MB and total < 150 MB. If SVM/RF exceed it: `joblib.dump(compress=3)`, reduce `n_estimators`/`max_depth`, or cap support vectors via the undersampling cap. If still too large, publish the bundles as a GitHub Release asset and have `scripts/fetch_models.py` + the app download them on first run (checksum verified). Document the choice in `docs/ARCHITECTURE.md`.
- Colab/Kaggle: `notebooks/colab_train.ipynb` that clones the repo, installs requirements, mounts data, and runs `scripts/train_all.py`.

**Done when:** all six bundles exist, load via `Predictor.load()`, and `predict_proba` rows sum to 1 (tests).

---

## 10. Phase 5: Evaluation and benchmarking

`evaluate.py` runs on the **untouched test set** (21,892 beats) and writes `artifacts/reports/per_model/<id>.json` and the aggregate `benchmark.json`.

Metrics per model:
1. Accuracy, balanced accuracy, **Macro-F1**, weighted-F1, Cohen's kappa, MCC.
2. Per-class precision, recall (sensitivity), F1, specificity, support.
3. Confusion matrix (counts and row-normalized).
4. **PR-AUC**: per-class one-vs-rest average precision + macro mean; store PR curve points (downsampled to about 200 points) for plotting.
5. Timing: train time; **single-beat inference latency** (median and p95 over 300 single-beat calls after warm-up, ms, CPU, batch=1) and **batch throughput** (beats/s at batch=512).
6. Model size (MB) and parameter count.
7. Robustness / generalization checks (on a stratified 5k test sample, fixed seeds):
   - additive Gaussian noise at SNR 30/20/10/5 dB;
   - baseline wander (low-frequency sinusoid, amplitude 0.05/0.1/0.2);
   - amplitude scaling (0.8x and 1.2x), then re-clipped to [0,1];
   - time shift of ±5 samples.
   Report Macro-F1 under each perturbation and the drop relative to clean.
8. "New-data" generalization: also evaluate the **retrain simulation** (Phase 7 logic) once in CI-free script form: hold out 2k test beats as "new labeled upload", retrain, and compare before/after. Save to `artifacts/reports/retrain_demo.json`.
9. Statistical honesty: bootstrap 95% CIs (200 resamples) for Macro-F1 and for S/V recall.
10. Figures saved as PNG for the report: confusion matrices grid, per-class recall heatmap, F1-vs-latency scatter, robustness curves, training curves for the 3 deep models.

`benchmark.json` schema (stable; the app depends on it):
```json
{
  "generated_at": "...", "test_size": 21892, "class_names": ["N","S","V","F","Q"],
  "recommended_model": "cnn1d",
  "models": { "<id>": {"macro_f1":..., "accuracy":..., "per_class": {...}, "pr_auc": {...},
                       "confusion": [[...]], "train_time_s":..., "latency_ms_median":...,
                       "latency_ms_p95":..., "throughput_bps":..., "size_mb":..., "params":...,
                       "robustness": {...}, "ci95": {...}} }
}
```

**Expected ballpark (sanity check only, not a hard gate):** deep models reach about 97-99% accuracy and Macro-F1 of about 0.85-0.92 on this split; classical models are a few points lower on S/F. If the best Macro-F1 is below 0.80, or accuracy exceeds 99.8%, investigate (bug or leakage) before proceeding.

**Done when:** `make eval` regenerates all reports deterministically (same seed gives the same metrics within a tolerance of 0.005) and the schema test passes.

---

## 11. Phase 6: Streamlit application

Entry: `streamlit run app/Home.py`. Multipage layout via `app/pages/`. Use `st.cache_resource` for loading models, `st.cache_data` for reading artifacts. No network calls at runtime except the optional model download (Section 9). Wide layout, a sidebar model selector with the recommended model pre-selected, and a persistent disclaimer: *"Educational/research prototype. Not a medical device. Not for clinical decisions."*

### Home
Project summary, class legend (colors, long names), headline benchmark cards (best Macro-F1, fastest model, best S/V recall), quick links, dataset caveat note.

### 1_EDA
Reads `artifacts/eda/*`. Tabs: Class distribution (linear/log toggle, train vs test) · Mean waveforms (class multi-select, mean ± std band, Plotly) · Sample beats (class select + shuffle) · Features (correlation heatmap, RF/XGB importance top-N slider) · Embedding (PCA/t-SNE) · Preprocessing demo.

### 2_Predict
1. Input: file upload **or** one-click "Use sample data" (shipped demo CSVs).
2. Validate via `read_beats_csv`; show friendly errors/warnings; options: normalize per beat, drop invalid rows.
3. Model selection: one model, or "Compare all six" (table of per-beat predictions side by side plus an agreement indicator).
4. Outputs: summary metrics (beats, predicted class distribution bar/pie, flagged-abnormal count, mean confidence); a results table (index, predicted class, confidence, per-class probabilities; sortable/filterable; abnormal beats highlighted); **beat viewer** (index slider/select, waveform plot colored by the predicted class, probability bar chart, optional true label overlay); latency shown.
5. If labels are present: accuracy, Macro-F1, per-class report, confusion matrix on the uploaded data.
6. Download buttons: predictions CSV and a JSON summary.
7. Safety: row cap 50k, file cap 50 MB, no code execution on uploaded content, no persistence of uploads by default.

### 3_Benchmarks
Reads `benchmark.json`. Sections: leaderboard table (sortable; highlight best per column) · Macro-F1 and per-class recall bars · per-class recall heatmap · confusion matrix with model selector and normalize toggle · PR curves with model/class selector · time-complexity view (train time, latency, throughput, size; F1-vs-latency scatter) · robustness curves · imbalance and feature ablations · bootstrap CIs. A "How to read this" expander explains Macro-F1 vs accuracy.

### 4_Retrain
See Phase 7.

**UX requirements:** loading spinners, no uncaught tracebacks (wrap in `try/except` and show `st.error` with an actionable message), keyboard-friendly, and works at mobile width without breaking layout.

**Done when:** `AppTest` smoke tests (`streamlit.testing.v1`) load every page without exceptions using shipped sample data, and a manual run of the golden path (upload sample → predict → view benchmarks → retrain) works.

---

## 12. Phase 7: In-app retraining (`retrain.py` + `4_Retrain.py`)

**Goal:** the user uploads a **labeled** CSV (188 columns, same format) and gets an improved/adapted model without touching the base models.

**Workflow**
1. Upload and validate (labels in 0..4, at least 200 rows, at least 2 classes; warn on classes with fewer than 10 beats). Show the uploaded class distribution.
2. Choose: **base model** to adapt (any of the six) and **mode**:
   - *Fine-tune / warm-start* (deep: continue from weights with `lr=1e-4`, 5-10 epochs, **replay** of `base_subset.npz` mixed with the new data at a configurable ratio to limit forgetting; XGBoost: continue boosting via `xgb_model=`; RF/SVM: refit on merged data since they cannot warm-start, with the same hyperparameters).
   - *Retrain from scratch on merged data* (base subset + new data).
   - Options: epochs cap (≤ 15), merge ratio, class-weighting on/off, random seed.
3. Internal protocol: stratified split of the **new data** into 80% train / 20% holdout (`seed`). Base replay is added to train only. Early stopping on a validation slice taken from the train part.
4. Training with a live progress UI (`st.progress` + epoch table + loss curve), hard timeout (default 10 minutes), cancellable (a flag checked per epoch).
5. Evaluation, shown as **before vs after** deltas on: (a) the uploaded-data holdout, (b) the shipped `test_subset.npz` (to expose catastrophic forgetting). Show Macro-F1, per-class recall, a confusion matrix, and an automatic verdict ("improved on new data, regression on N-class recall of x%").
6. Actions: **Activate** (use for predictions in this session), **Download model bundle** (zip with `meta.json`), **Discard**. Saved under `artifacts/user_models/<id>/` with `source="user"`, `parent_id`, and the training-data hash. Base bundles are **never overwritten**.
7. Streamlit Community Cloud storage is ephemeral: show a banner explaining that user models vanish on restart and should be downloaded.
8. A "Upload previously downloaded bundle" option restores a user model into the registry (validate `meta.json`; load only joblib/state_dict files from the bundle, not arbitrary pickles from untrusted sources: show a warning, and restrict this feature behind a checkbox "I trust this file").

**Done when:** tests cover fine-tune and from-scratch for one classical and one deep model on synthetic data in under 60 s; the base bundle hash is unchanged after retraining; the timeout and cancel paths are tested.

---

## 13. Phase 8: Optional stretch features (only after everything else passes)

Do these only after the Final Acceptance Checklist is green; keep them behind the existing UI without breaking it.
1. **Continuous ECG upload:** a single-lead CSV (one column) plus sampling rate → resample to 125 Hz → band-pass 0.5-40 Hz → R-peak detection (`scipy.signal.find_peaks` on a squared derivative or the `neurokit2` algorithm if added to requirements) → window each beat to 187 samples aligned like the training data (verify alignment using the EDA R-peak index finding) → classify and plot a rhythm strip with colored beat markers.
2. **Grad-CAM / saliency** on the 1D-CNN to highlight which part of the beat drove the decision.
3. **Patient-wise validation** using the raw MIT-BIH records from PhysioNet through `wfdb` (DS1/DS2 split) to quantify the optimism of the beat-level split. Report separately; never mix with the main benchmark.
4. ONNX export for the CNN and a latency comparison.

---

## 14. Quality rules and anti-leakage checklist

- Split first, then everything else. Scalers, feature selectors, SMOTE and undersamplers: `fit` on the train split only.
- Hyperparameter tuning and early stopping use the validation split. The test set is touched **only** by `evaluate.py`. Add a test that `train.py` never imports test data (the loader function used in training must refuse the test path).
- Fixed seeds everywhere (NumPy, Python, Torch, XGBoost, sklearn); record them in `meta.json`.
- Resample/augment training data only after the split.
- Handle zero-padded tails consistently (never trim in some paths and not others).
- Inference uses exactly the bundle's `preprocessor`; add a golden test that predicting through the saved bundle equals predicting through the in-memory trained model (within 1e-5).
- Type hints on public functions, docstrings on modules, `ruff` clean, no notebooks with outputs committed (`nbstripout`).
- No pickle loading from user uploads except the explicit trusted-bundle option.
- Logging via `logging`, not `print`, in `src/`.

---

## 15. Testing, CI and Final Acceptance Checklist

**Tests (`pytest`)**: loaders and shapes; split stratification and sizes; features (shape, finite, deterministic); each model fit/predict/save/load on 300 synthetic beats; interface contract (`predict_proba` sums to 1); registry; `read_beats_csv` good and bad cases (wrong width, NaN, header, label out of range); metrics against hand-computed values; benchmark schema; retraining paths; leakage spy; `AppTest` smoke for every page.

**CI (`.github/workflows/ci.yml`)**: Python 3.11, install requirements (CPU torch), `ruff check`, `pytest -q` using synthetic data only (no Kaggle), under 10 minutes.

**Final Acceptance Checklist (report pass/fail for each):**
- [ ] `docs/REUSE_AUDIT.md` exists and the reuse decisions were applied.
- [ ] Fresh clone → `pip install -r requirements.txt` → `streamlit run app/Home.py` works **without raw CSVs**.
- [ ] Six models trained under the leak-free protocol; bundles load via `Predictor`.
- [ ] `benchmark.json` contains all metrics in Section 10 for all six models; CIs and robustness included.
- [ ] EDA artifacts and all five required plots exist (class imbalance, mean beats per class, feature importance/correlation, confusion matrices, time/latency).
- [ ] Predict page: sample data, real upload, labeled upload, comparison mode, downloads all work; bad files give friendly errors.
- [ ] Retrain page: warm-start and from-scratch paths work, before/after shown, base models untouched, bundle download works.
- [ ] `pytest` and `ruff` pass locally and in CI.
- [ ] README includes: overview, dataset caveats, setup, `make` targets, results table (copied from `benchmark.json`), screenshots, deployment steps, limitations, disclaimer, references.
- [ ] Deployed on Streamlit Community Cloud (or a documented one-command local run via `make app` if deployment is not possible), with the URL in README.

---

## 16. Deployment notes (Streamlit Community Cloud)

- Main file path `app/Home.py`; Python 3.11 in the app settings.
- Keep the repo small: no raw CSVs, models total < 150 MB (or fetch from a Release at first run).
- Use `st.cache_resource` for models so memory stays bounded; load models lazily (only the selected one) because Community Cloud has limited RAM (about 1 GB): keep resident models to at most 2.
- `.streamlit/config.toml`: `maxUploadSize = 50`, theme colors.
- Set `PYTHONHASHSEED`, torch threads (`torch.set_num_threads(2)`) in `app/components.py` to keep latency stable.

---

## 17. Documentation and project deliverables (from the proposal)

- `README.md` (as above) and `docs/ARCHITECTURE.md` (diagram, contracts, decisions: size budget, SVM confidence, retraining semantics).
- `docs/REPORT_OUTLINE.md`: Abstract → Introduction/problem → Dataset and caveats → Methodology (preprocessing, features, imbalance, six models) → Experimental setup → Results (tables/figures from `artifacts/reports`) → Robustness and generalization → Application and retraining → Limitations and ethics (non-inter-patient split, not a medical device, class Q heterogeneity) → Conclusion/future work → References (the four in the proposal: Moody & Mark 2001; Kachuee et al. 2018; Goldberger et al. 2000; ANSI/AAMI EC57:2012).
- `docs/DEMO_SCRIPT.md`: a 5-7 minute video flow: problem (30 s) → EDA page (60 s) → Predict with the sample CSV and the beat viewer (90 s) → Benchmarks walk-through (90 s) → Retrain demo with before/after (90 s) → limitations and wrap-up (30 s).

---

## 18. Suggested order of commits

1. `phase 0: reuse audit`
2. `phase 1: env, data loaders, shipped subsets, tests`
3. `phase 2: EDA artifacts`
4. `phase 3: preprocessing, features, imbalance`
5. `phase 4: models and training pipeline` (classical first, then deep)
6. `phase 5: evaluation and benchmark reports`
7. `phase 6: streamlit app pages 1-3`
8. `phase 7: retraining page`
9. `phase 8: docs, CI, README, deploy`
10. (optional) `stretch: continuous ECG upload, Grad-CAM`

If any phase cannot meet its "Done when" criteria, stop, write the blocker and the options into `docs/BLOCKERS.md`, and continue with the next independent phase instead of silently lowering the bar.
