PY ?= python3

.PHONY: train tune setup

train:
	$(PY) -m src.main

tune:
	$(PY) -m src.main --params_search

setup:
	$(PY) -m pip install -r requirements.txt
