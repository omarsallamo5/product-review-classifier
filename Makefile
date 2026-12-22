# One-command pipeline.  Each step is independent and re-runnable.
PY ?= python

.PHONY: help install data clean sample train tune finalize figures notebook test gui all

help:
	@echo "make install    install pinned dependencies"
	@echo "make data       download the raw dataset (~116 MB)"
	@echo "make clean      parse + clean + split  -> data/processed/reviews_clean.csv.gz"
	@echo "make sample     draw the modelling sample -> data/processed/model_sample.csv.gz"
	@echo "make train      train + cross-validate every model"
	@echo "make tune       GridSearchCV every model, refit on the full training split"
	@echo "make finalize   fit the winner, save models/best_model.joblib, build the table"
	@echo "make figures    regenerate every figure in figures/"
	@echo "make gui        launch the bonus GUI on http://127.0.0.1:8000"
	@echo "make all        everything above, in order"

install:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m src.download_data

clean:
	$(PY) -m src.make_dataset

sample:
	$(PY) -c "from src.data import sample_dataset; sample_dataset(force=True)"

train:
	$(PY) -m src.train

tune:
	$(PY) -m src.tune

finalize:
	$(PY) -m src.finalize
	$(PY) -m src.learning_curve

figures:
	$(PY) -m src.figures

notebook:
	$(PY) -m src.build_notebook

test:
	$(PY) -m unittest discover -s tests -v

gui:
	$(PY) -m src.gui.app

all: data clean sample train tune finalize figures
