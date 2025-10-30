.PHONY: install test lint format clean docker-build docker-run help

help:
	@echo "CogPerf Makefile Commands:"
	@echo "  make install       - Install dependencies"
	@echo "  make test          - Run tests"
	@echo "  make test-cov      - Run tests with coverage"
	@echo "  make lint          - Run linters"
	@echo "  make format        - Format code"
	@echo "  make clean         - Clean build artifacts"
	@echo "  make docker-build  - Build Docker image"
	@echo "  make docker-run    - Run Docker container"
	@echo "  make api           - Start API server"
	@echo "  make benchmark     - Run benchmarks"

install:
	pip install -r requirements.txt
	pip install -e .
	pre-commit install

test:
	pytest tests/ -v

test-cov:
	pytest tests/ -v --cov=cogperf --cov-report=html --cov-report=term

lint:
	ruff check cogperf/ tests/
	mypy cogperf/ --ignore-missing-imports

format:
	black cogperf/ tests/
	ruff check --fix cogperf/ tests/

clean:
	rm -rf build/ dist/ *.egg-info
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -rf htmlcov/ .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

docker-build:
	docker build -t cogperf:latest .

docker-run:
	docker run -p 8000:8000 -v $(PWD)/models:/app/models cogperf:latest

docker-compose-up:
	docker-compose up -d

docker-compose-down:
	docker-compose down

api:
	uvicorn cogperf.api.server:app --reload --port 8000

benchmark:
	python -m cogperf.examples.benchmark \
		--model_path ./trained_models/best_model.pt \
		--test_data ./test_features.npy \
		--output_dir ./benchmarks
