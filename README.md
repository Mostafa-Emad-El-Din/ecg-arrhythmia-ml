# CardioTrace · ECG Research Lab

CardioTrace classifies segmented ECG heartbeats into five AAMI categories. This submission uses **MIT-BIH only**. All five tuned models are included. The application starts without training or downloading any data.

**Educational research prototype. Do not use for clinical decisions.**

## Run locally

On Windows with Python 3.12 installed, extract the entire ZIP and double-click **Start-CardioTrace.bat**. The first launch installs the dependencies into a local virtual environment. For manual setup, run these commands in the project directory using Python 3.12.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app/Home.py
```

Open the address printed by Streamlit. With GNU Make, use `make app` after installing the dependencies.

| Page | What you can do |
|---|---|
| Home | See the leading models, an example beat, and the AAMI class legend. |
| Explore data | Inspect class imbalance, mean and individual beats, signal quality, feature relationships, embeddings, and smoothing. |
| Predict | Choose built-in ECG samples or upload a CSV, compare all five tuned models, and export CSV or JSON. |
| Benchmarks | Compare Macro-F1, per-class recall, PR curves, confusion matrices, CPU cost, robustness, and ablations. |
| Retrain | Optionally adapt a preset using reserved MIT-BIH training beats, compare it on two holdouts, and activate, export or restore the model. |

A prediction CSV contains 187 finite amplitude columns per beat at 125 Hz. An optional 188th column contains the class as an integer. The app accepts up to 50,000 data rows and 50 MB per CSV. Prediction uploads never enter training. The optional retraining demo uses the built-in MIT-BIH sample.

| ID | Code | AAMI class |
|---|---|---|
| 0 | N | Normal |
| 1 | S | Supraventricular ectopic |
| 2 | V | Ventricular ectopic |
| 3 | F | Fusion |
| 4 | Q | Unknown or paced |

## Five web models · official MIT-BIH test results

All models use the original 187-sample waveforms at 125 Hz. The training CSV contains 87,554 beats. The split reserves 500 beats for the demo, 69,643 for fitting and 17,411 for validation. The official 21,892 test beats are used for evaluation. The split is beat-level. Missing patient identifiers prevent verification of patient independence.

| Web model | Accuracy | Macro-F1 | S precision | S recall | False S | V recall |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost · S-tuned (moderate) | 98.36% | 91.43% | 91.01% | 76.44% | 42 | 93.78% |
| RBF SVM · Optimized | 97.59% | 89.13% | 72.13% | 79.14% | 170 | 94.89% |
| Random Forest · Optimized | 98.13% | 90.54% | 89.69% | 73.56% | 47 | 95.23% |
| MLP · Optimized | 98.11% | 89.81% | 82.25% | 77.52% | 93 | 95.37% |
| 1D-CNN · Optimized | 97.78% | 89.25% | 73.59% | 75.18% | 150 | 94.61% |

The default XGBoost detected 425 of 556 S beats with 42 false S predictions. The SVM detected 440 with 170 false S predictions. Macro-F1 gives equal weight to all five classes. False S counts every non-S beat labeled S.

Open **Predict**, select **Sample labeled beats**, check **Compare all five presets** and click **Run predictions**. Those 100 examples are balanced for the demo. **Benchmarks** shows the full test results. Select a sidebar model for its confusion matrix.

[Full results](artifacts/reports/web.json) · [Model guide](docs/MODEL_GUIDE.md) · [Demo script](docs/DEMO_SCRIPT.md) · [Tuning study](docs/OPTIMIZATION.md)

To recompute the web comparison, place the official test CSV at `data/raw/mitbih_test.csv` and run `python -m scripts.evaluate_web`. This loads the five saved models without fitting. The original model IDs are retained for reproducibility and remain available through Python.

## Archived results for the original classifiers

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

[Original main deployment on Streamlit Community Cloud](https://cardiotrace-team8.streamlit.app/).

## Archived Streamlit preview

![CardioTrace Streamlit dashboard](docs/streamlit-home.jpg)

## Experiment plots

![Class balance and the minority categories](artifacts/eda/figures/class_distribution.png)

The generated [confusion matrix grid](artifacts/reports/figures/confusion_matrices.png) and [latency comparison](artifacts/reports/figures/f1_vs_latency.png) summarize the same evaluation.

## Project notes

See the [reuse audit](docs/REUSE_AUDIT.md), [architecture](docs/ARCHITECTURE.md), [report outline](docs/REPORT_OUTLINE.md), [demo script](docs/DEMO_SCRIPT.md), [acceptance check](docs/ACCEPTANCE.md), and [data attribution](docs/DATA_ATTRIBUTION.md). The [optional FastAPI service](docs/INFERENCE_API.md) has separate dependencies.

Data and methods are documented by [Fazeli's Kaggle data card](https://www.kaggle.com/datasets/shayanfazeli/heartbeat), [Moody and Mark's MIT-BIH database](https://physionet.org/content/mitdb/1.0.0/), and [Kachuee, Fazeli and Sarrafzadeh](https://arxiv.org/abs/1805.00794).
