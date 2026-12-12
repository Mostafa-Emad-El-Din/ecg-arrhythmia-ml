# Reuse audit

This audit records the project at commit [`7ad635f`](https://github.com/Mostafa-Emad-El-Din/ecg-arrhythmia-ml/tree/7ad635f176d11264e926fa1dbc1a9d348fdf8113), before the Streamlit entry point and `src/ecgml` were added. Paths in the table refer to that snapshot. Streamlit reuses the original Python signal and network primitives.

| Area | Status on main | Location and decision |
|---|---|---|
| Data loader and split | Exists | Reuse `src/data_loader.py` numeric parsing and beat validation. Wrap fixed sizes and independent training and evaluation paths. |
| EDA | Exists | `src/eda.py` generates static plots. Add portable interactive artifacts and duplicate accounting. |
| Preprocessing and engineered features | Exists | Extend the vectorized `src/preprocessing.py` feature extractor. Keep the existing browser input contract. |
| Class imbalance | Partial | `src/preprocessing.py` provides weights and SMOTE. Add training-only caps, dampened weights and configurable deep loss strategies. |
| RBF SVM | Partial | `src/models_classical.py` defaults to a Nyström approximation in full runs. Use exact RBF with a training cap, validation search and temperature. |
| Random Forest and XGBoost | Exists | Preserve estimator types and train new bundles with the configured feature pipeline. |
| MLP, 1D-CNN, 1D-CNN + BiLSTM | Exists | Reuse the networks from `src/models_deep.py` and adapt the trainer for epoch callbacks and isolated replay. |
| Training and evaluation | Partial | `src/train.py` and `src/evaluate.py` already split before fitting. Add reproducible configuration, uncertainty, PR curves, timing, and perturbation families. |
| Model files | Partial | `web/public/models/` contains all six inference-only ONNX exports. Train new joblib and PyTorch bundles for the Streamlit registry and adaptation. |
| Web UI and retraining | Partial | `web/src/app/page.tsx` and `backend/main.py` implement separate Next.js and FastAPI deployments. `src/retrain.py` adapts the hybrid only and needs raw train data. Add session-isolated adaptation for all six. |
| Streamlit and CI | Missing | Add the five Streamlit pages and Python 3.11 CI. |
| Environment | Partial | Original README targets Python 3.12 with bounded dependency ranges. Pin dependencies for the Streamlit workflow while retaining the legacy requirements. |

The previous split used 59,536 training and 14,884 validation beats after reserving an upload pool. The committed report uses 21,892 test beats. The original code fits on training and selects on validation. The data has no patient IDs, and the previous pipeline did not count exact cross-split duplicates. The legacy retrain view evaluates on the original validation split. The new procedure also evaluates on a held-out portion of the uploaded beats.

| Existing model | Accuracy | Macro-F1 |
|---|---:|---:|
| Nyström RBF approximation | 0.857 | 0.653 |
| Random Forest | 0.968 | 0.837 |
| XGBoost | 0.978 | 0.895 |
| MLP | 0.965 | 0.832 |
| 1D-CNN | 0.960 | 0.825 |
| CNN + BiLSTM | 0.971 | 0.868 |

Rounded legacy values from `reports/benchmark_results.json`. The Streamlit app reads only its newly generated reports.
