# RGB+NIR Thenar rPPG Heart Rate Estimation

[English](README.md) | [繁體中文](README-zh-TW.md)

This repository shares a streamlined RGB+NIR hand rPPG pipeline for heart rate estimation on the thenar region. It includes a reproducible session format, modular processing code, evaluation scripts, and example input/output conventions for a compact research demo workflow.

## Highlights
- Modular pipeline: session loading -> ROI tracking -> rPPG heart rate estimation -> metric evaluation
- Three methods: RGB-only, NIR-only, and RGB+NIR fusion via ICA
- Standardized outputs: window-level HR estimates and per-method summary statistics

## Repository Layout
- `src/`: core modules for I/O, signal processing, metrics, and the pipeline
- `scripts/`: runnable entry points for the demo pipeline and metric calculation
- `data/`: lightweight sample data and derived artifacts only
- `docs/`: data format notes and metric definitions
- `notebooks/`: compact research walkthroughs and experiment notes
- `legacy/`: historical scripts kept outside the main demo path
- `rec/`: local recording sessions, typically kept out of version control
- `huggingface-dataset/`: sanitized non-raw dataset workspace prepared for public release

## Requirements
- Python 3.11+
- Dependencies managed with `uv`; see `pyproject.toml` for the current package list

## Setup
```bash
uv venv
source .venv/bin/activate
uv sync
```

## Data Format
See `docs/data_format.md` for the expected session layout.

## Usage
### 1) Run the full pipeline
```bash
python scripts/run_pipeline.py --session rec/session_YYYYMMDD_HHMMSS --output outputs
```

If `--session` is omitted, the pipeline automatically selects the latest session under `rec/`.

### 2) Compute metrics (for example, MAE / RMSE)
```bash
python scripts/run_metrics.py --pred outputs/session_YYYYMMDD_HHMMSS/fusion_metrics.csv --gt data/sample/gt_hr.csv
```

## Outputs
- `*_metrics.csv`: window-level HR and signal quality metrics
- `summary.csv`: aggregated statistics for each method

## Notes on Documentation Language
The root README is available in English, but some supporting documents such as `docs/data_format.md`, `docs/metrics.md`, and `notebooks/README.md` are still written in Traditional Chinese.

## Metric Definitions
See `docs/metrics.md` for the current metric definitions.

## Issues and Discussions
Feel free to use GitHub Issues or Discussions to report problems, ask questions, or share ideas.
