export UV_PROJECT_ENVIRONMENT ?= $(HOME)/.venvs/p06-licence-mlops
export PYTHONPATH := src
export MLFLOW_DISABLE_AGENT_HINT := 1
export MLFLOW_TRACKING_URI ?= sqlite:///$(CURDIR)/data/mlflow.db
PY := uv run python
.PHONY: setup panel train serve drift loadtest docs test lint typecheck smoke
setup:
	uv sync
panel:
	$(PY) -c "from licmlops import panel; panel.build_panel().to_parquet('data/panel.parquet')"
train:  ## panel -> models -> MLflow -> registry alias champion, then serving features and reference sample
	$(PY) -m licmlops.train
	$(PY) -m licmlops.features_latest
	$(PY) -m licmlops.loadtest_prep
serve:
	uv run uvicorn licmlops.serve:app --host 127.0.0.1 --port 8000
drift:  ## month-by-month replay (real and planted shift)
	$(PY) -m licmlops.replay_run
loadtest:  ## needs `make serve` running
	uv run locust -f loadtest/locustfile.py --headless -u 24 -r 8 -t 40s --host http://127.0.0.1:8000 --csv results/loadtest --only-summary
docs:
	$(PY) -m licmlops.docs
smoke:
	$(PY) -m licmlops.smoke
test:
	uv run pytest -q
lint:
	uv run ruff check src tests && uv run ruff format --check src tests
typecheck:
	uv run mypy src
