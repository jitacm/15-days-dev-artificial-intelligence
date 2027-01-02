![FlowerSense — Flower species classification](assets/banner.svg)

# FlowerSense — Iris species classifier

A reproducible, end-to-end scikit-learn project that predicts Iris Setosa, Versicolor or Virginica from four measurements in centimetres. Includes a trained model, command-line prediction, Jupyter notebook, processed data, visual reports and automated tests.

## Dataset and workflow

The original [Iris dataset](data/DATASET.md) is bundled as `data/raw/dataset.csv` (150 rows). The raw CSV is never modified. One exact duplicate is removed before splitting, leaving 149 unique rows. Data validation rejects missing, nonnumeric, nonfinite, nonpositive or conflicting observations.

| Species | Training | Test | Total |
|---|---:|---:|---:|
| Iris Setosa | 40 | 10 | 50 |
| Iris Versicolor | 40 | 10 | 50 |
| Iris Virginica | 39 | 10 | 49 |
| Total | 119 | 30 | 149 |

![Training and test distribution](reports/figures/split_distribution.png)

1. Load and validate the local data.
2. Remove exact repeats, then split 80/20 with stratification and seed 42.
3. Use five stratified folds **within the training set** to tune four classifiers and a dummy baseline (28 configurations).
4. Fit any scaling within each training fold using a scikit-learn Pipeline.
5. Select the highest mean macro F1 candidate; ties follow candidate order. GridSearchCV refits it using the full training partition.
6. Evaluate the selected model once on the holdout, report per-class and overall metrics, and export the fitted pipeline.
7. Reuse the saved model for inference without training again.

Features: `sepal_length`, `sepal_width`, `petal_length`, `petal_width` (all cm). Target: `species`.

## Installation

Python 3.10+ is supported by the source and dependency ranges; the included model was generated with Python 3.12.16 and scikit-learn 1.8.0. From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux activate with `source .venv/bin/activate`. For reproducing the bundled model's dependency versions using Python 3.12, install `requirements-tested.txt` after the regular requirements. If installed scikit-learn differs from the artifact version, retrain locally before prediction.

## Run the project

### Train, compare and save

```bash
python -m src.train
```

This creates/replaces all generated outputs in `models/`, `reports/` and `data/processed/`. You can also run `python main.py --train`. Source data stays unchanged.

### Predict using the saved model

```bash
python main.py
python main.py --predict 5.1 3.5 1.4 0.2
```

Example: Iris Setosa. The CLI prints estimated per-species probabilities as well. These are not guaranteed or externally calibrated confidence levels, and SVC's predicted class can differ from the largest estimated probability. Only load trusted local joblib artifacts.

### Explore and train in Jupyter

```bash
python -m notebook notebooks/FlowerSense.ipynb
```

Choose the project environment kernel, then run all cells. The notebook already contains results produced by running its Python cells; re-running it retrains and updates the outputs.

## Measured results

| Candidate | CV mean macro F1 | CV mean accuracy |
|---|---:|---:|
| SVM | 96.2963% | 96.52% |
| Logistic regression | 96.2926% | 96.56% |
| KNN | 95.61% | 95.72% |
| Random forest | 93.47% | 94.02% |
| Dummy baseline | 16.77% | 33.62% |

![Model comparison](reports/figures/model_comparison.png)

Selected model: **SVM (RBF kernel, C=1, gamma=scale) with StandardScaler**. CV macro F1 standard deviation: 7.41 percentage points. Selection was based on macro F1, not accuracy or test metrics.

| Metric | Result |
|---|---:|
| Training accuracy | 97.48% |
| Test accuracy | 96.67% (29/30) |
| Test macro precision | 96.97% |
| Test macro recall | 96.67% |
| Test macro F1 | 96.66% |

![Test confusion matrix](reports/figures/confusion_matrix.png)

See `reports/metrics.json`, `reports/model_comparison.csv`, `reports/cv_trials.csv`, `reports/classification_report.csv`, `reports/test_predictions.csv` and `reports/confusion_matrix.csv` for full-precision results and traceability.

## Project structure

```text
FlowerSense/
  main.py
  src/
    load_data.py
    train.py
    predict.py
  data/
    raw/dataset.csv
    processed/train.csv
    processed/test.csv
    DATASET.md
  models/
    flower_model.joblib
    metadata.json
  notebooks/
    FlowerSense.ipynb
  reports/
    metrics.json
    class_distribution.csv
    model_comparison.csv
    cv_trials.csv
    classification_report.csv
    confusion_matrix.csv
    test_predictions.csv
    figures/
  tests/
    test_ml.py
  requirements.txt
  requirements-tested.txt
  README.md
```

Processed CSVs include the zero-based original source row index for auditing; it is not a model feature. The serialized model includes its fitted scaler and estimator.

## Testing

```bash
python -m unittest discover -s tests -v
```

Tests regenerate results in a temporary directory, verify no duplicate or source row overlap, stratification and reproducibility, training-only scaling, input/data validation, saved model round-trip, known species predictions, report consistency and preservation of original data.

## Limitations and responsible interpretation

This is a small educational dataset. One error changes holdout accuracy by 3.33 percentage points. The near tie in CV does not establish that SVM is universally better. The original baseline project already used this dataset, so the current holdout is internal rather than independent external validation. Future model changes should be evaluated on newly collected specimens. Predictions cover only three known Iris species, not arbitrary flowers or photographs. Estimated class probabilities are not guarantees.

## Attribution

[Iris](https://archive.ics.uci.edu/dataset/53/iris) — R. A. Fisher, UCI Machine Learning Repository, via scikit-learn; [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [dataset provenance](data/DATASET.md). Thanks to the JIT ACM Student Chapter for hosting the 15 Days Dev Challenge 2026 and to the original project contributors. See [CONTRIBUTING.md](CONTRIBUTING.md) for the original contribution guide.
