PYTHON ?= python

.PHONY: setup data eda train eval app test lint validate quick evaluate api web
setup:
	$(PYTHON) -m pip install -r requirements-dev.txt
data:
	$(PYTHON) -m scripts.download_data
	$(PYTHON) -m scripts.build_shipped_data
eda:
	$(PYTHON) -m scripts.run_eda
train:
	$(PYTHON) -m scripts.train_all --models all
eval:
	$(PYTHON) -m scripts.evaluate_all
	$(PYTHON) -m scripts.run_studies
app:
	$(PYTHON) -m streamlit run app/Home.py
test:
	$(PYTHON) -m pytest -q
lint:
	$(PYTHON) -m ruff check
validate:
	$(PYTHON) -m scripts.export_for_app
quick:
	$(PYTHON) -m src.train --fast-dev-run
evaluate:
	$(PYTHON) -m src.evaluate
api:
	$(PYTHON) -m uvicorn backend.main:app --port 8000
web:
	cd web && npm ci && npm run build
