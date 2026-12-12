# CardioTrace architecture

```mermaid
flowchart LR
  Raw[Official MIT-BIH CSVs] --> Train[Reserved demo pool and stratified train/validation split]
  Raw --> EDA[Precomputed exploration]
  Train --> Fit[Five model bundles]
  Fit --> Eval[Frozen official test benchmark]
  Fit --> Registry[Read-only base registry]
  EDA --> App[Streamlit]
  Eval --> App
  Registry --> App
  Upload[Labeled upload] --> Adapt[Isolated retraining worker]
  Train --> Replay[Shipped training replay]
  Replay --> Adapt
  Adapt --> Session[Session model registry]
  Session --> App
```

`Predictor.load(model_id)` reads the registry and opens the matching bundle. `Predictor.predict(X)` accepts a float32 matrix of untrimmed 187-sample beats. It returns AAMI indices, a five-column score array, class names, maximum score, and batch latency. `read_beats_csv` validates a bounded numeric CSV and retains its source line numbers.

Each bundle has a preprocessor and metadata. Classical models serialize a joblib estimator and deep models serialize a PyTorch state dictionary, architecture metadata, and their preprocessor. The RBF model converts decisions to temperature-scaled pseudo-confidence using validation only. Base recommendations rank final Macro-F1 and break ties using mean S/V recall. A limited two-entry shared cache holds base predictors and preset models load on demand.

The official train CSV provides 500 demo beats before splitting the remaining rows 80/20. The resulting 69,643 training beats fit preprocessing and weights. Validation selects SVM parameters, deep checkpoints, and boosting iterations. Data files share the same 187-sample convention including padded zeros. The official test CSV supplies the final benchmark and the shipped test subset. The EDA compares all source files and reports exact waveform overlap. There are no patient IDs in the input files.

Adaptation holds out uploaded waveforms before adding replay, checks duplicate waveforms across its partitions, and excludes exact upload overlap from the reference test subset. It evaluates the same holdouts before and after training. The worker receives a temporary copy of the numerical input and deletes it after loading. Timeout, cancel, and staged completion keep session models out of the shared base registry. XGBoost adds trees, deep models continue from a state dictionary, and the forest and SVM refit. The app creates user checkpoint files only in session storage.

Downloaded checkpoint zips use HMAC authentication. On Community Cloud, configure a persistent, random `CARDIOTRACE_BUNDLE_KEY` server secret if checkpoint restoration must survive a container restart. A local deployment can keep its generated key under ignored session storage. A restored model becomes active within the session that imported it.

The Streamlit runtime uses Python 3.12 so its pinned XGBoost and PyWavelets releases match the training environment. The full requirements in `requirements-legacy.txt` are for the pre-existing Next.js export and FastAPI workflows. The Streamlit app reads its shipped files at startup and runs without any runtime data download.

The Kaggle data card gives the processed dataset an unknown license. The MIT-BIH source database uses the Open Data Commons Attribution License. Keep the source attributions with shipped examples and review the relevant terms before distributing the processed samples beyond the private research workspace. [Kaggle data card](https://www.kaggle.com/shayanfazeli/heartbeat/) · [PhysioNet MIT-BIH source](https://physionet.org/content/mitdb/1.0.0/)
