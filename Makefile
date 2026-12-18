install:
	pip install uv
	uv sync

run:
	@uv run python3 -m src manuel

debug:
	@uv run python3 -m pdb src/__main__.py manuel

clean:
	@rm -rf .mypy_cache src/__pycache__

lint:
	@-uv run mypy src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
	@uv run flake8 src
.PHONY: install clean run lint