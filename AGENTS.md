# Repository Guidelines

## Domain & Focus
- This project trains and evaluates neural ODE-style models for cooling-system dynamics; it is a Python deep-learning codebase, not a frontend.

## Project Structure & Module Organization
- Core Python modules live in the repo root and `aj_ode/` (model definitions, training loops, ODE solvers, and YAML configs in `aj_ode/transformations/`).
- Shared helpers and small components sit in `common/`; experiment orchestration happens in `main.py` and `optimization.py`.
- Datasets are in `data/`; treat the CSVs as read-only inputs.
- Experiment outputs, checkpoints, and plots belong in `results/` (use subfolders per run).
- Shell entrypoints reside in `scripts/` (training variants, optimization); prefer updating/adding scripts over ad-hoc commands.

## Environment, Build, and Run
- Use Python 3.9+ with a virtual environment.
- Install dependencies via `pip install -r requirements.txt` (or `pip install torch numpy tensorboard_logger` if no lockfile is present yet).
- Train models with the provided scripts, e.g., `bash scripts/train_aj_ns.sh` (similar for `train_aj_cde.sh`, `train_aj_rnn.sh`, `train_one-cell.sh`); on Windows use WSL/Git Bash.
- Run optimization experiments with `bash scripts/optimization.sh` or `python optimization.py` and the desired arguments.
- Quick smoke: `python main.py --help` to inspect available ODE/training flags; use `--save` to direct outputs into a run-specific folder.

## Coding Style & Naming
- Python: 4-space indentation; snake_case for functions/variables, PascalCase for classes.
- Keep modules focused (model definition vs. data prep vs. training loop vs. evaluation utilities).
- Prefer explicit types/docstrings for public functions; add brief shape/units notes where tensor semantics are non-obvious.
- Minimize new dependencies; stick to PyTorch, NumPy, and the standard library unless justified.

## Testing & Validation
- Place tests under `tests/` (pytest) mirroring module paths; seed randomness for deterministic runs.
- For new models/ops, include shape/gradient sanity checks and short-data training smoke tests.
- When fixing bugs, add focused reproduction cases using small synthetic sequences or subsets of the CSVs.

## Experiment Logging
- Reuse `tensorboard_logger` hooks already in training; log new metrics with consistent names.
- Keep checkpoints/plots in `results/<run-name>`; avoid committing large artifacts unless essential for review.

## Commit & PR Guidelines
- Commit messages: concise, imperative (e.g., `Add adjoint solver option`).
- Before PRs, run the relevant training/optimization scripts you touched and note configs/seeds used.
- Call out potential stability/performance impacts; link related issues/papers when helpful.

## Security & Data
- Do not commit secrets; keep credentials out of configs and scripts.
- Validate config inputs/paths and guard file writes to avoid clobbering datasets or results.
- Respect data licensing; document external assets in `README.md` when added.
