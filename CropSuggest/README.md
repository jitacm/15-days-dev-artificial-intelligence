# CropSuggest — Complete

An experimental, JSON-first crop-label recommendation and agricultural decision-support project. No web interface, graphical application or server is required.

## Run locally

Python 3.10+ with dependencies installed:

```bash
python -m pip install -r requirements.txt
python train_advanced.py
python main.py --input examples/request.json --output reports/prediction.json
python -m unittest discover -s tests -v
```

Training produces a trusted local `models/crop_suggest_complete.joblib` and `reports/advanced_metrics.json`. Prediction always prints JSON to stdout and optionally writes a file. For first-run convenience, use `python main.py --train-if-missing`. Modify the example JSON to supply your own measurements. See [input guide](examples/README.md). File paths in the request resolve relative to the request file; commands above assume you are in the repository root.

For full model comparison and tuning, use `python train_advanced.py --mode full`. This is slower than quick mode, which reuses the notebook-selected hyperparameters. If you want the optional XGBoost comparison, install `requirements-optional.txt` and pass `--mode full --xgboost`. Train and load artifacts in the same Python environment; do not load joblib or pickle files from untrusted sources.

## Notebook

Open [notebooks/CropSuggest_Complete.ipynb](notebooks/CropSuggest_Complete.ipynb) in Jupyter and run in order. It includes its own historical snapshots and examples, evaluation and model experiments. The Python modules provide the repeatable JSON workflow with these same bundled data snapshots. The original [baseline notebook](notebooks/CropSuggest.ipynb), [EDA notebook](notebooks/CropSuggest_EDA.ipynb), training and visualization scripts remain available.

## Features

| Component | Included implementation |
|---|---|
| Crop classification | 22 crop labels, feature engineering, calibrated random forest, top-k scores, confidence and out-of-distribution checks |
| Model evaluation | Holdout comparison, macro F1, balanced accuracy, top-3 accuracy, log loss, Brier score, class reports and full-mode CV/tuning |
| Explanations | Exact Shapley contributions over seven raw input features |
| Regional context | Historical district production/yield and Maharashtra seasonal calendar; optional official season-specific APY CSV |
| Yield | Chronological national yield estimates and district-year historical baseline; optional farm-held-out measured-yield regression |
| Markets | Historical Nagpur mandi series with chronological validation; optional sourced, regular price series |
| Weather | Recorded example snapshot, optional Open-Meteo refresh with explicit coordinates |
| Irrigation | Weather-based crop-water scenario and manual water-budget calculation |
| Soil and fertilizer | Read actual lab Soil Health Card; comparison against user-supplied local guidelines |
| Crop rotation | General diversification context and optional sourced regional guidance |
| Profitability | User-provided low/base/high yield, price and cost scenarios; no invented farm profit |
| Disease | Experimental four-class maize feature-vector classifier; optional supervised images grouped by plant |
| Assistant | Sourced, local FAQ retrieval in English, Hindi and Marathi; optional knowledge JSON |
| Farm-specific models | Optional measured regional and yield CSVs with grouped-farm holdout |
| JSON workflow | Strict input/output, modular errors, local model persistence, tests and example requests |

## Project structure

```text
CropSuggest/
  main.py                      JSON prediction entry point
  train_advanced.py            Train and evaluate advanced bundle
  src/advanced/                Reusable modules for each feature
  src/load_data.py             Original baseline dataset loader
  src/train.py, src/predict.py Original baseline functions
  train_model.py               Original benchmark
  legacy_main.py               Original console experiment
  visualize.py                 Original EDA visualization
  notebooks/                   Complete notebook + original notebooks
  data/raw/dataset.csv         Original 2,200-row dataset
  data/public/                 Real historical snapshots and provenance
  examples/                    Request, example response, metrics, input guide
  models/                      Locally generated model bundles
  reports/                     Locally generated metrics and predictions
  tests/                       Original + advanced automated tests
  docs/README_Baseline.md      Archived original project guide
  requirements.txt             Dependencies
  requirements-optional.txt    Optional XGBoost
```

## Evaluation (retrospective)

Actual quick-mode run using the original balanced 2,200-row dataset, 1,760 training rows and 440 stratified holdout rows:

| Crop classifier | Holdout top-1 accuracy |
|---|---:|
| Legacy decision tree | 97.95% |
| Raw random forest reference | 99.55% |
| Engineered random forest, uncalibrated | 99.32% |
| Selected calibrated random forest | 98.86% |

The calibrated model provides ranked scores, but did **not** improve holdout accuracy or log loss over the raw RF reference in this experiment. Selected model top-3 accuracy was 100% on this particular holdout. The dataset has no farm identifiers or dates and consists of augmented records; these numbers are not real-world suitability, field performance, or future yield validation.

The experimental maize disease classifier achieved 72.5% on 40 held-out image feature vectors (96 training vectors). Results are not field diagnostic accuracy. The package does not include raw PlantVillage photos. See the actual example metrics JSON for other evaluations.

15 automated tests, including the two original training/visualization tests, passed in the packaging environment. Optional custom-data pipelines are tested with clearly synthetic fixtures only; they require real sourced records for operational use. Full mode is available to repeat model selection; the modular quick mode was the end-to-end run verified for this distribution.

## Data and limitations

See [dataset guide](data/DATASET.md), [public snapshots](data/public/README.md) and [source metadata](data/public/sources.json). Historical records are not current conditions. Original N/P/K scales and rainfall period are not specified by the dataset; soil laboratory results and today's rainfall are not automatically interchangeable with those predictors. Crop rankings are label associations rather than a proven planting prescription. Local guidelines, real inputs, agricultural expertise and independent farm validation are essential.

No invented training records or estimates substitute for missing data. Optional unavailable modules return an explanatory status. Weather refresh is disabled by default; enabling it sends only the specified coordinates and weather parameters to Open-Meteo and requires network access. The recorded snapshot is not current. Market source units must be verified before converting to INR/kg. Profitability is a scenario calculation, not a guarantee.

See [CONTRIBUTING.md](CONTRIBUTING.md) for contributing and original project guidance.
