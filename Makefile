PY ?= .venv/bin/python

.PHONY: setup data test lint

setup:   ## environment
	uv venv --python 3.12 && uv pip install -e ".[dev,api]"

data:    ## download + unzip the all-mixed dataset (1.7 GB)
	scripts/download_data.sh

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src scripts tests
