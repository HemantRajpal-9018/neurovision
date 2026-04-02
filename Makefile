.PHONY: install dev test lint format clean demo docs

install:
	pip install -e .

dev:
	pip install -e ".[all]"

test:
	pytest tests/ -v --tb=short

lint:
	ruff check neurovision/ tests/

format:
	ruff format neurovision/ tests/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf build/ dist/ *.egg-info .pytest_cache .mypy_cache

demo:
	python demo/gradio_app.py

docs:
	@echo "Documentation is in docs/"
