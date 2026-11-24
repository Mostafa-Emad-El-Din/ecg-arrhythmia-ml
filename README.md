# CardioTrace · ECG Research Lab

CardioTrace classifies single-lead ECG heartbeat segments into the five AAMI beat categories. The Next.js dashboard runs all six models in the browser through ONNX Runtime. An optional FastAPI service adds db4 denoising, Grad-CAM or gradient saliency, and incremental checkpoint training.

This repository supports coursework and research. The waveform classifier is for research and education only. The downloadable Kaggle CSVs do not expose record or patient IDs, so the packaged split cannot establish patient-independent generalization. PTB transfer is a separate binary benchmark.

## Run the frontend

Use Node.js 22 or newer. The deployed assets include the six trained ONNX models, generated dataset plots, sample CSVs, and benchmark results.

```sh
cd web
npm ci
npm run dev
```

Open [the local dashboard](http://localhost:3000). CSV input uses 187 comma-separated numeric samples per row, with no header. The analyzer accepts at most 1,000 beats in a file. An experiment CSV adds one integer label per row and accepts 10–2,000 beats. The labels are 0 / N (normal), 1 / S (supraventricular ectopic), 2 / V (ventricular ectopic), 3 / F (fusion), and 4 / Q (unclassifiable or paced).

To test **Upload image**, save the [example ECG strip](web/public/samples/sample_ecg_strip.png) and enter **0.416** seconds. Click **Load beat**, check the extracted waveform, and click **Classify beat**. Use a PNG or JPEG cropped to one complete beat, with a dark trace on a light background and a known duration across the crop. The browser reads the image locally. The example is a rendering of a sample beat, and the benchmark is based on digital waveforms.

## Reproduce training and analysis

Use Python 3.12. Create a virtual environment, activate it, and install the requirements.

```sh
python -m venv .venv
python -m pip install -r requirements.txt
```

Download the [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat). Place `mitbih_train.csv`, `mitbih_test.csv`, `ptbdb_normal.csv`, and `ptbdb_abnormal.csv` in `data/raw/`. The raw CSVs and local checkpoint directory are Git-ignored.

```sh
python -m src.eda
python -m src.train --fast-dev-run
python -m src.evaluate --quick
python -m pytest -q
```

For expanded training and full test evaluation, run `python -m src.train --full` and `python -m src.evaluate`. Supply `--epochs` to change the deep training limit. Full training defaults to a Nyström approximation for the RBF SVM. Add `--svm-exact` to fit an exact kernel on a stratified subset.

Fitted weights go to `models/`, and training exports the browser models to `web/public/models/`. To rebuild the browser models from existing checkpoints, run `python -m src.export_browser`. The benchmark JSON records the training mode. The CSV summarizes measured metrics. The notebook at `notebooks/01_eda_and_experiments.ipynb` opens the saved figures and tables.

## Run the FastAPI service

Train the models first and leave the downloaded dataset in `data/raw/` for experimental retraining. Start the API from the repository root.

```sh
python -m uvicorn backend.main:app --port 8000
```

Copy `web/.env.example` to `web/.env.local` to connect the dashboard and restart the frontend. The service allows local frontend origins by default. To serve a deployed frontend, set `ALLOWED_ORIGINS` to its exact HTTPS origin. For authorized experiments, configure the server-only `RETRAIN_API_KEY` and enter that same key in the Retraining tab. Run one worker when using in-memory activation, which lasts until the API process restarts.

For Docker, use `docker build -f backend/Dockerfile -t cardiotrace-api .` from the repository root after generating reports. Mount locally trained `models/` to `/app/models` and `data/raw/` to `/app/data/raw` or make them available on persistent storage. Do not bake experiment secrets into the image.

## Deploy

Set the Vercel project Root Directory to `web`. For a CLI deployment, link the configured project and run `npx vercel deploy --prod` from the repository root. Vercel builds the dashboard and copies the WASM runtime from its pinned npm package. All six browser models work with no API URL. Each model downloads the first time you run it. If you host FastAPI separately, set the frontend variable `NEXT_PUBLIC_API_URL` in Vercel and rebuild.

## Evaluation design

The training CSV is stratified into training, validation, and a reserved experiment-sample pool. Preprocessing and train-time balancing use the training subset. Final metrics use the original held-out Kaggle test CSV, and retraining comparisons use validation data. The online experiment adds a replay sample to uploaded beats and writes a new checkpoint before optional activation.

Sources include the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) and [ECG Heartbeat Classification: A Deep Transferable Representation](https://arxiv.org/abs/1805.00794).
