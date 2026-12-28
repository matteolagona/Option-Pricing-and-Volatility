.PHONY: install data history comparison test notebooks clean

install:
	pip install -e ".[dev]"

data:
	python -m option_pricing.data
	python -m vol_surface.data_loader

history:
	python -m vol_surface.historical_data

comparison:
	python -m vol_surface.model_comparison

test:
	pytest tests/ -v

notebooks:
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache htmlcov .coverage
