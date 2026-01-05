# Repository Guidelines

## Project Structure & Module Organization
- `simple_code.py` contains the main prototype logic.
- `media_pipe_test.py` is a standalone experiment for MediaPipe-related checks.
- `pyproject.toml` defines the package metadata and Python version.
- `README.md` is currently empty; update it when adding user-facing documentation.

## Build, Test, and Development Commands
- `python simple_code.py`: run the main script locally.
- `python media_pipe_test.py`: run the MediaPipe test script.
- `python -m venv .venv && source .venv/bin/activate`: create and activate a local virtualenv.

## Coding Style & Naming Conventions
- Use Python 3.11 features; keep code compatible with `requires-python = ">=3.11"` in `pyproject.toml`.
- Follow PEP 8: 4-space indentation, `snake_case` for functions/variables, `PascalCase` for classes.
- Keep scripts simple and single-purpose; prefer small helper functions over long inline blocks.

## Testing Guidelines
- No test framework is configured yet.
- If adding tests, place them under a `tests/` directory and name files `test_*.py`.
- Suggested command once tests exist: `python -m pytest`.

## Commit & Pull Request Guidelines
- Current history shows short, scoped messages like `init: 初始化專案`; use `type: summary` style (e.g., `feat: add rPPG extraction`).
- For PRs, include a concise description, reproduction steps, and any relevant sample outputs or screenshots.

## Configuration & Data Notes
- Keep large data files and model artifacts out of the repo; document expected paths if needed (for example, `data/raw/`).
- Record any environment variables or external dependencies in `README.md` or a new `docs/` note.
