# Predicting the Bearing Capacity of Biopolymer-Modified Soils

This repository contains a Python analysis adapted from the workflow shared in [issue #1](https://github.com/mobinaizadi400451004/bearing_capacity_biopolymer_/issues/1). It compares a particle swarm optimized artificial neural network (PSO-ANN) with gradient boosting regression to predict ultimate bearing capacity.

## Methods

- **PSO-ANN:** a two-hidden-layer neural network whose weights are optimized with particle swarm optimization.
- **Gradient boosting:** a regression model trained on numerical features, followed by feature-importance and one-variable sensitivity plots.
- **Evaluation:** an 80/20 train/test split and R², MAE and RMSE metrics. MAE and RMSE are in kPa.
- **Preprocessing:** both models use the same numerical features and split. Missing values are imputed using training-set means; the PSO-ANN inputs and target are scaled using training-set statistics.

The issue's original PSO-ANN included `q_allow_kpa`, which is approximately one third of the target in all 1,000 rows of the default dataset (within rounding). This is target leakage. The current script excludes that column, `bearing_capacity_index_bci`, identifiers, and the other columns listed in `DROP_COLS` from both models. It also fits preprocessing on the training set only. Its results therefore differ from the original workflow. Other features and data provenance still need independent review for leakage; a single random split is not sufficient for independent validation. This is a research workflow, not a validated engineering design tool.

## Getting started

Python 3.10 or newer is recommended. Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Two datasets provided by the project owner are included in `data/`:

- `biopolymer_bearing_capacity_1000.csv` — the default dataset, with `q_ult_kpa` as the target.
- `bearing_capacity_biopolymer_1000.csv` — an alternative dataset with different columns and `BearingCapacity` as the target.

The script selects the first available dataset in the order above, then checks the same filenames in the repository root. The target column must be `q_ult_kpa` (or `BearingCapacity`). Sensitivity plots require `biopolymer_dosage_pct` and `curing_time_days`; those names are absent from the alternative dataset. The datasets' provenance, units and full data dictionaries still need to be documented.

Run:

```bash
python analysis.py
```

The script prints model metrics and writes plots and `gbr_feature_importance.csv` to the current directory. Training the PSO model may take some time. A random seed is set, though results can still vary with software and hardware versions.

The `results/` directory preserves four CSV files supplied by the project owner: two scenario analyses and two feature-importance tables. Their exact generating code, data version and run settings are not documented, so they should not be assumed to reproduce the current script's output. The duplicate copy of the alternative dataset was omitted.

## Outputs

- `gbr_residual_histogram.png` and `gbr_actual_vs_predicted.png`
- `model_comparison_summary.png` and `gbr_feature_importance.png`
- `sensitivity_biopolymer_dosage.png` and `sensitivity_curing_time.png` when the corresponding features are present
- `gbr_feature_importance.csv`

## Project status

The script was adapted from the code posted in the issue. Dataset provenance, the original execution environment, and the relationship between the supplied results and script remain to be verified.
