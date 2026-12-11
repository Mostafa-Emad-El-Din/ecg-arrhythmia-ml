# CardioTrace · ECG Research Lab

CardioTrace is Team 8's Streamlit research app for classifying segmented, single-lead ECG heartbeats into the five AAMI classes. It includes exploratory plots, six CPU inference models, held-out benchmarks, CSV and image prediction, and in-app adaptation with replay.

**Educational/research prototype. Not a medical device. Not for clinical decisions.**

New to ECG classification or presenting the project? Read the [CardioTrace model guide](docs/MODEL_GUIDE.md) for the demo, model explanations, source code, and fitted settings.

## Run locally

Use Python 3.12. The checkout contains the six fitted bundles and their associated reports, demo CSVs, and replay data.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app/Home.py
```

Open the address printed by Streamlit. With GNU Make, use `make app` after installing the dependencies.

| Page | What you can do |
|---|---|
| Home | See the leading models, an example beat, and the AAMI class legend. |
| Explore data | Inspect class imbalance, mean and individual beats, signal quality, feature relationships, embeddings, and smoothing. |
| Predict | Upload a CSV or a cropped ECG image, compare all six models, inspect waveforms and scores, and export CSV or JSON. |
| Benchmarks | Compare Macro-F1, per-class recall, PR curves, confusion matrices, CPU cost, robustness, and ablations. |
| Retrain | Adapt a base model on labeled data, compare it on two holdouts, and activate, export or restore the model. |

A prediction CSV contains 187 finite amplitude columns per beat at 125 Hz. An optional 188th column contains the class as an integer. The app accepts up to 50,000 data rows and 50 MB per CSV. Retraining requires at least 200 labeled rows from at least two classes.

For an image, choose **Predict → Upload image** and select a PNG or JPEG up to 4 MiB. Crop one dark beat on a light background. Enter the duration across the crop and adjust tilt if needed. Select **Extract waveform**, review the recovered trace, then select **Run predictions**. **Use the example image** loads the shipped 0.416-second crop. Streamlit processes images on the server.

Image mode uses an XGBoost model trained on time-shifted, noisy waveform crops. It compares its prediction with the digital XGBoost model after aligning the main deflection. A disagreement produces an **Inconclusive** result. Agreement is a research estimate. On 765 rendered crops from the image model's held-out records, 162 estimates matched the reference label, 130 were incorrect, and 473 were inconclusive. Atrial and fusion beats remain difficult to distinguish from a single crop. [PhysioNet MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)

To rebuild the image artifact, install `wfdb==6.3.0` in the training environment and run `python -m scripts.train_image_model path/to/mit-bih-arrhythmia-database-1.0.0`. The image model uses a record-level partition and keeps records 201 and 202 from the same subject together in the test set. The legacy digital XGBoost artifact uses the original beat-level split.

| ID | Code | AAMI class |
|---|---|---|
| 0 | N | Normal |
| 1 | S | Supraventricular ectopic |
| 2 | V | Ventricular ectopic |
| 3 | F | Fusion |
| 4 | Q | Unknown or paced |

## Official test benchmark

<!-- BENCHMARK_START -->
Measured on 21,892 official test beats.

| Model | Macro-F1 | Accuracy | S recall | V recall | Median CPU (ms) |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.916 | 0.984 | 0.728 | 0.941 | 1.63 |
| Random Forest | 0.881 | 0.978 | 0.667 | 0.919 | 7.76 |
| RBF SVM | 0.862 | 0.969 | 0.779 | 0.947 | 2.00 |
| 1D-CNN + BiLSTM | 0.767 | 0.939 | 0.755 | 0.881 | 1.09 |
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

## Deploy to Streamlit Community Cloud

Deploy the repository's `feature/streamlit-app` branch with main file path `app/Home.py` and Python **3.12**. Set the Streamlit source connection to the GitHub account that administers the repository. A private repo requires Streamlit's private GitHub repository access. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Connecting a private repo](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account)

For model downloads that can be restored after a Cloud container restarts, set a random server-only `CARDIOTRACE_BUNDLE_KEY` in Streamlit Secrets. The rest of the app works from the checkout alone. Follow the on-screen message to download the checkpoint before leaving the session.

The private deployment is available to authorized viewers. [Open CardioTrace on Streamlit Community Cloud](https://cardiotrace-team8.streamlit.app/).

## Streamlit preview

![CardioTrace Streamlit dashboard](docs/streamlit-home.jpg)

## Experiment plots

![Class balance and the minority categories](artifacts/eda/figures/class_distribution.png)

The generated [confusion matrix grid](artifacts/reports/figures/confusion_matrices.png) and [latency comparison](artifacts/reports/figures/f1_vs_latency.png) summarize the same evaluation.

## Project notes

See the [reuse audit](docs/REUSE_AUDIT.md), [architecture](docs/ARCHITECTURE.md), [report outline](docs/REPORT_OUTLINE.md), [demo script](docs/DEMO_SCRIPT.md), [acceptance check](docs/ACCEPTANCE.md), and [data attribution](docs/DATA_ATTRIBUTION.md). The pre-existing [Next.js and FastAPI workflows](docs/LEGACY_FRONTENDS.md) have separate dependencies.

Data and methods are documented by [Fazeli's Kaggle data card](https://www.kaggle.com/datasets/shayanfazeli/heartbeat), [Moody and Mark's MIT-BIH database](https://physionet.org/content/mitdb/1.0.0/), and [Kachuee, Fazeli and Sarrafzadeh](https://arxiv.org/abs/1805.00794).
