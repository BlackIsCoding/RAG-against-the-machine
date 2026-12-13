install:
	pip install uv
	uv sync

run:
	@uv run python3 -m src manuel

clean:
	@rm -rf .mypy_cache src/__pycache__

lint:
	@-uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
	@uv run flake8 .
.PHONY: install clean run lint