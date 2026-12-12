# CardioTrace · ECG Research Lab

CardioTrace is Team 8's Streamlit research app for classifying segmented, single-lead ECG heartbeats into the five AAMI classes. It includes exploratory plots, five base classifiers, an S-tuned XGBoost preset, held-out benchmarks, CSV prediction, and in-app adaptation with replay.

**Educational/research prototype. Not a medical device. Not for clinical decisions.**

New to ECG classification or presenting the project? Read the [CardioTrace model guide](docs/MODEL_GUIDE.md) for the demo, model explanations, source code, and fitted settings.

The [SVDB transfer study](reports/svdb/README.md) compares waveform preparation, mixed training and heartbeat timing on held-out recordings. It runs separately from the app.

## Run locally

Use Python 3.12. The checkout contains the fitted bundles, their reports, demo CSVs, and replay data.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app/Home.py
```

Open the address printed by Streamlit. With GNU Make, use `make app` after installing the dependencies.

| Page | What you can do |
|---|---|
| Home | See the leading models, an example beat, and the AAMI class legend. |
| Explore data | Inspect class imbalance, mean and individual beats, signal quality, feature relationships, embeddings, and smoothing. |
| Predict | Choose built-in ECG samples or upload a CSV, compare the five base models, try the moderate S-tuned XGBoost preset, and export CSV or JSON. |
| Benchmarks | Compare Macro-F1, per-class recall, PR curves, confusion matrices, CPU cost, robustness, and ablations. |
| Retrain | Adapt a base model on labeled data, compare it on two holdouts, and activate, export or restore the model. |

A prediction CSV contains 187 finite amplitude columns per beat at 125 Hz. An optional 188th column contains the class as an integer. The app accepts up to 50,000 data rows and 50 MB per CSV. Retraining requires at least 200 labeled rows from at least two classes.

| ID | Code | AAMI class |
|---|---|---|
| 0 | N | Normal |
| 1 | S | Supraventricular ectopic |
| 2 | V | Ventricular ectopic |
| 3 | F | Fusion |
| 4 | Q | Unknown or paced |

## Before and after tuning

Open **Benchmarks → Before and after** for the five paired comparisons. In **Predict**, the Active model menu keeps the five originals and the moderate XGBoost preset. Only candidates meeting the [release criteria](docs/OPTIMIZATION.md) have an **Optimized** option. The default remains original XGBoost.

Download the [25 class comparisons](artifacts/reports/multiclass.csv) or inspect the [validation trials, confusion matrices and uncertainty intervals](artifacts/reports/multiclass.json).

## Official test benchmark

<!-- BENCHMARK_START -->
Measured on 21,892 official test beats.

| Model | Macro-F1 | Accuracy | S recall | V recall | Median CPU (ms) |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.916 | 0.984 | 0.728 | 0.941 | 1.63 |
| Random Forest | 0.881 | 0.978 | 0.667 | 0.919 | 7.76 |
| RBF SVM | 0.862 | 0.969 | 0.779 | 0.947 | 2.00 |
| 1D-CNN | 0.679 | 0.888 | 0.653 | 0.928 | 0.35 |
| MLP | 0.657 | 0.867 | 0.761 | 0.901 | 0.16 |
<!-- BENCHMARK_END -->

The Kaggle CSVs are beat-level and lack patient identifiers. The packaged split does not establish an inter-patient protocol, and its scores are likely optimistic relative to a patient-wise evaluation. Class N accounts for about 83% of the original training rows. Macro-F1 gives each class equal weight. Bootstrap intervals resample beats. Class Q groups heterogeneous signals.

## Reproduce the experiment

```sh
python -m pip install -r requirements-dev.txt
python -m scripts.download_data
python -m scripts.build_shipped_data
python -m scripts.run_eda
python -m scripts.train_all --models all
python -m scripts.evaluate_all
python -m scripts.run_studies
python -m scripts.export_for_app
python -m pytest -q
python -m ruff check
```

For manual dataset placement, download the Kaggle archive and place `mitbih_train.csv` and `mitbih_test.csv` in `data/raw/`. Use `configs/default.yaml` to change the seed, training settings, and perturbation sample sizes. Run `make setup`, `make data`, `make eda`, `make train`, `make eval`, `make validate`, `make test`, and `make lint` for the corresponding commands. The test suite uses synthetic fixtures and the shipped bundles.

For offline ECG image research, install `wfdb==6.3.0` and run `python -m scripts.train_image_model path/to/mit-bih-arrhythmia-database-1.0.0` to rebuild the image model. Its record-level partition keeps records 201 and 202 from the same subject together in the test set. [Image research experiment](docs/MODEL_GUIDE.md#ecg-image-research-experiment)

## Deploy to Streamlit Community Cloud

Deploy the `main` branch with `app/Home.py` as the entry point and Python **3.12**. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

For model downloads that can be restored after a Cloud container restarts, set a random server-only `CARDIOTRACE_BUNDLE_KEY` in Streamlit Secrets. The rest of the app works from the checkout alone. Follow the on-screen message to download the checkpoint before leaving the session.

[Open CardioTrace on Streamlit Community Cloud](https://cardiotrace-team8.streamlit.app/).

## Streamlit preview

![CardioTrace Streamlit dashboard](docs/streamlit-home.jpg)

## Experiment plots

![Class balance and the minority categories](artifacts/eda/figures/class_distribution.png)

The generated [confusion matrix grid](artifacts/reports/figures/confusion_matrices.png) and [latency comparison](artifacts/reports/figures/f1_vs_latency.png) summarize the same evaluation.

## Project notes

See the [reuse audit](docs/REUSE_AUDIT.md), [architecture](docs/ARCHITECTURE.md), [report outline](docs/REPORT_OUTLINE.md), [demo script](docs/DEMO_SCRIPT.md), [acceptance check](docs/ACCEPTANCE.md), and [data attribution](docs/DATA_ATTRIBUTION.md). The [optional FastAPI service](docs/INFERENCE_API.md) has separate dependencies.

Data and methods are documented by [Fazeli's Kaggle data card](https://www.kaggle.com/datasets/shayanfazeli/heartbeat), [Moody and Mark's MIT-BIH database](https://physionet.org/content/mitdb/1.0.0/), and [Kachuee, Fazeli and Sarrafzadeh](https://arxiv.org/abs/1805.00794).

[Ten-model transfer comparison on SVDB, INCART lead II and MIT-BIH](reports/transfer/README.md)
