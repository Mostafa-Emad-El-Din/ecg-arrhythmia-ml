# Acceptance check

| Item from the implementation plan | Result |
|---|---|
| Repository audit and reuse | Pass. The Python model and signal primitives are reused alongside the prior web and API entry points. |
| Starts without raw CSVs | Pass. App tests and artifact verification use only shipped files. The local server and browser session also started successfully. |
| Six trained models and Predictor | Pass. All six were trained on the segregated training split and are loadable. The model bundles total 22.6 MB. |
| Full benchmark schema | Pass. Reports cover 21,892 frozen test rows. They contain per-class scores, precision–recall, timing, 11 perturbations per model, bootstrap intervals, and the separate adaptation study. |
| EDA and report plots | Pass. Generated figures cover class counts, waveforms, embeddings, feature correlation and importance, confusion matrices, recall, latency, robustness, and learning curves. |
| Predict page | Pass. AppTest validates labeled and unlabeled inputs, file upload, malformed input, compare-all, and export controls. Browser testing verified a CSV download. |
| Retrain page | Pass. The browser completed an XGBoost adaptation, compared both holdout sets, downloaded a signed checkpoint, activated it, and predicted with it. Synthetic tests cover warm-start and scratch for XGBoost and MLP, an unchanged base bundle, restoration, timeout, and cancellation. |
| Local lint and tests | Pass. Ruff passed. The clean checkout passed 35 tests and skipped 15 optional legacy tests that require original raw data or checkpoints. |
| GitHub Actions | Configured on Python 3.12. The workflow runs lint, all tests, and portable artifact checks. |
| Documentation | README, metrics, dataset caveats, workflow commands, a dashboard screenshot, architecture, report outline, and demo script are available. |
| Community Cloud | Private deployment on Streamlit Community Cloud using Python 3.12. The live check covered every page, six-model prediction, and an XGBoost adaptation followed by prediction. [Open the hosted app](https://cardiotrace-team8.streamlit.app/). |

The shipped model library versions determine the deployment version. XGBoost and PyWavelets use Python 3.12 builds to match the trained bundles. Adaptive uploads are held temporarily by the worker, and its documented replay ratio and holdout protections are independent of the frozen benchmark.
