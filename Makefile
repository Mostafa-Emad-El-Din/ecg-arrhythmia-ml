PYTHON ?= python

.PHONY: eda quick train evaluate test api web
eda:
	$(PYTHON) -m src.eda
quick:
	$(PYTHON) -m src.train --fast-dev-run
train:
	$(PYTHON) -m src.train --full
evaluate:
	$(PYTHON) -m src.evaluate
test:
	$(PYTHON) -m pytest -q
api:
	$(PYTHON) -m uvicorn backend.main:app --port 8000
web:
	cd web && npm ci && npm run build
