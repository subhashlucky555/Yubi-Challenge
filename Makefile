.PHONY: install run test bench ui verify-policy clean docker-build docker-run

PYTHON ?= python

install:
	$(PYTHON) -m pip install --no-cache-dir -r requirements.lock

run:
	PYTHONPATH=src $(PYTHON) -m vigilvoice.main eval-run --calls 500 --bench-turns 5000 --output-dir reports --run-tests

test:
	PYTHONPATH=src $(PYTHON) -m pytest -v

bench:
	PYTHONPATH=src $(PYTHON) -m vigilvoice.main bench --turns 20000

ui:
	PYTHONPATH=src $(PYTHON) -m vigilvoice.main serve --host 0.0.0.0 --port 8000

verify-policy:
	PYTHONPATH=src $(PYTHON) -m vigilvoice.main verify-policy

docker-build:
	docker build -t vigilvoice:latest .

docker-run:
	docker run --rm vigilvoice:latest

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache reports htmlcov .coverage
