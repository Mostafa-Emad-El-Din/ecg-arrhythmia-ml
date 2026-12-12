# Optional FastAPI service

Install `requirements-legacy.txt` under Python 3.12 and start the service separately from Streamlit.

```sh
python -m pip install -r requirements-legacy.txt
python -m uvicorn backend.main:app --port 8000
```

The original MIT-BIH training and benchmark commands are `python -m src.train --full` and `python -m src.evaluate`. Put the MIT-BIH CSVs in `data/raw/` and the resulting checkpoints in `models/`. Mount those directories at the matching paths if you build the API with `docker build -f backend/Dockerfile -t cardiotrace-api .`.

Set `RETRAIN_API_KEY` on the API server to enable authorized retraining experiments. Set `ALLOWED_ORIGINS` if an external client calls the service from a browser.
