.PHONY: install train test lint app notebook all

install:
	pip install -r requirements-dev.txt && pip install -e .

train:
	python -m shelflife.train

test:
	pytest

lint:
	ruff check src tests app scripts

app:
	streamlit run app/streamlit_app.py

notebook:
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_modeling.ipynb

all: install train test

checks:
	python scripts/check_against_real_data.py
