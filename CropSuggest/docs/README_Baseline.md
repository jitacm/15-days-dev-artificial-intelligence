![CropSuggest — Crop recommendation](../assets/banner.svg)

# CropSuggest — Crop recommendation

![Python 3.10+, Pandas, Scikit-learn, Jupyter Notebook ](../assets/badges.svg)

Follow a soil and weather record through a decision tree to see which crop label it predicts. This exercise illustrates how a classifier learns associations in agricultural data.

> **Usage note** — Educational prediction only. Consult a local agricultural expert before farming decisions.

## Table of Contents

- [Project Overview](#project-overview) · [Problem Statement](#problem-statement) · [Project Objectives](#project-objectives)
- [Real-World Applications](#real-world-applications) · [Learning Outcomes](#learning-outcomes) · [Technology Stack](#technology-stack)
- [Machine Learning Algorithm](#machine-learning-algorithm) · [System Workflow](#system-workflow) · [Dataset Description](#dataset-description)
- [Project Folder Structure](#project-folder-structure) · [File Guide](#file-guide) · [Existing Features](#existing-features)
- [Installation Guide](#installation-guide) · [How to Run](#how-to-run) · [Example Input and Output](#example-input-and-output)
- [Model Evaluation](#model-evaluation) · [Code Architecture](#code-architecture) · [Contribution Opportunities](#contribution-opportunities)
- [Future Enhancements](#future-enhancements) · [Known Limitations](#known-limitations) · [Testing Instructions](#testing-instructions)
- [Troubleshooting](#troubleshooting) · [Frequently Asked Questions](#frequently-asked-questions) · [Contributing](#contributing)
- [Learning Resources](#learning-resources) · [Acknowledgements](#acknowledgements)

## Project Overview

Comparing classroom soil profiles and exploring how environmental observations relate to recorded crops are practical contexts for this exercise. Use the terminal to see a prediction, then follow the [notebook](../notebooks/CropSuggest.ipynb) to see the data behind it. Both use the bundled CSV and fit locally on a CPU.

## Problem Statement

A single nutrient reading cannot represent a growing environment. Learn a sequence of splits over seven measurements and test whether it reproduces the recorded crop labels.

## Project Objectives

- Identify how seven field measurements relate to `label`.
- Train a reproducible decision tree baseline.
- Examine record counts by crop and interpret accuracy.

## Real-World Applications

Comparing classroom soil profiles and exploring how environmental observations relate to recorded crops. The records are augmented and balanced by crop.

## Learning Outcomes

Distinguish a decision threshold from a recommendation supported by a field study. Explain the difference between fitting on training rows and measuring performance on the holdout.

## Technology Stack

| Tool | Purpose | Use here |
|---|---|---|
| Python 3.10+ | Application logic | Terminal workflow and relative file paths |
| Pandas | Tabular data | Load 2,200 rows and select predictors |
| Scikit-learn | Model and metric | Decision tree and accuracy |
| Matplotlib | Visual exploration | Record counts by crop |
| Jupyter Notebook | Interactive study | Run each step and inspect intermediate values |

## Machine Learning Algorithm

**Decision tree** · At each node a decision tree tests whether a measurement is below a threshold. It selects a split that lowers weighted Gini impurity, **1 − Σ pᵢ²**, where pᵢ is the share of crop i in a node. The most common crop at the final leaf wins. Thresholds capture interactions directly but can also memorise noisy records.

## System Workflow

```mermaid
flowchart TD
    A["Crop Recommendation Dataset"] --> B["Read local CSV"]
    B --> C["Seven field measurements"]
    C --> D["Reserve 440 test rows"]
    D --> E["Fit Decision tree"]
    E --> F["Measure accuracy"]
    F --> G["Predicted crop"]
```

## Dataset Description

[Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) · Atharva Ingle, Kaggle · [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) with a copy in `data/Apache-2.0.txt`.

The publisher augmented Indian rainfall, climate and fertilizer datasets. Each row associates conditions with a crop. Crop_recommendation.csv is included byte for byte under a local filename. No site identifiers, collection dates or yield outcomes are supplied.

| Property | Value |
|---|---|
| Records | 2,200 |
| Columns | 8 including target |
| Baseline inputs | 7 source fields |
| Predictors | `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall` |
| Target | `label` |
| Labels | apple, banana, blackgram, chickpea, coconut, coffee, cotton, grapes, jute, kidneybeans, lentil, maize, mango, mothbeans, mungbean, muskmelon, orange, papaya, pigeonpeas, pomegranate, rice, watermelon |

| Field | Type | Meaning and units |
|---|---|---|
| N | integer | Nitrogen content ratio, scale unspecified |
| P | integer | Phosphorus content ratio, scale unspecified |
| K | integer | Potassium content ratio, scale unspecified |
| temperature | decimal | Temperature in degrees Celsius |
| humidity | decimal | Relative humidity in percent |
| ph | decimal | Soil pH, dimensionless |
| rainfall | decimal | Rainfall in mm, period unspecified |
| label | text | Associated crop name, target |


No blank cells. The 22 labels each have 100 examples. See the [dataset guide](../data/DATASET.md) and [raw table](../data/raw/dataset.csv).

### First two observations

```text
 N  P  K  temperature  humidity       ph   rainfall label
90 42 43    20.879744 82.002744 6.502985 202.935536  rice
85 58 41    21.770462 80.319644 7.038096 226.655537  rice
```

## Project Folder Structure

```text
CropSuggest/
  .gitignore
  README.md
  assets/badges.svg
  assets/banner.svg
  data/Apache-2.0.txt
  data/DATASET.md
  data/processed/.gitkeep
  data/raw/dataset.csv
  main.py
  models/.gitkeep
  notebooks/CropSuggest.ipynb
  reports/figures/.gitkeep
  requirements.txt
  src/__init__.py
  src/load_data.py
  src/predict.py
  src/train.py
```

## File Guide

| Path | Responsibility |
|---|---|
| `main.py` | Train, evaluate and display the predicted crop |
| `src/__init__.py` | Mark the local source package |
| `src/load_data.py` | Read the table and select seven field measurements |
| `src/train.py` | Split rows, construct Decision tree and measure accuracy |
| `src/predict.py` | Format one model input and return its output |
| `notebooks/CropSuggest.ipynb` | Inspect the data, plot record counts by crop and try a held-out record |
| `data/raw/dataset.csv`, `data/DATASET.md` | Source values, dictionary and provenance. See `data/Apache-2.0.txt` for the licence |
| `assets/banner.svg` | Local vector illustration and accompanying `assets/badges.svg` technology strip |
| `requirements.txt`, `.gitignore` | Installation dependencies and local file exclusions |
| `README.md`, `CONTRIBUTING.md` | Usage and development guides |
| `.gitkeep` files | Reserve processed data, model and figure folders without shipping trained models |

## Existing Features

- **Terminal** — load the CSV, show its shape, train the estimator, report the test metric and display a single prediction.
- **Notebook** — preview records, inspect column types, missing counts and descriptive statistics, plot record counts by crop and compare a prediction with the recorded value.
- **Inputs** — Enter the seven readings in the order shown. N, P and K follow the source scale.

## Installation Guide

Use Python 3.10 or newer with pip and Git. From an existing checkout, navigate to `CropSuggest/`. For a new checkout run

```bash
git clone https://github.com/jitacm/15-days-dev-artificial-intelligence.git
cd 15-days-dev-artificial-intelligence/CropSuggest
```

Create the environment with `python -m venv .venv` (or `python3 -m venv .venv` on Linux or macOS).

| Shell | Activate |
|---|---|
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| Linux or macOS | `source .venv/bin/activate` |

```bash
python -m pip install -r requirements.txt
```

## How to Run

Run the following commands separately from the project folder.

```bash
python main.py
```

Each launch trains a fresh model in memory. Enter the seven readings in the order shown. N, P and K follow the source scale.

```bash
python -m notebook notebooks/CropSuggest.ipynb
```

Select the environment's Python kernel, restart and run all cells in order. The chart appears in the notebook. Use a fresh kernel when switching projects because each has its own `src` package.

## Example Input and Output

After the dataset preview and evaluation, the terminal session looks like this.

```text
N ratio: 85
P ratio: 45
K ratio: 40
Temperature (C): 24
Relative humidity (%): 80
Soil pH: 6.5
Rainfall (mm): 205
Predicted crop: rice
```

The decision path ends at a leaf that predicts the rice label. This example is educational only.

## Model Evaluation

**Accuracy: 97.95%** · 1,760 training rows · 440 test rows · seed 42.

Stratification keeps the proportions of each class similar on both sides. Accuracy is the number of correct predictions divided by the number tested. 431 of 440 held-out records matched their supplied labels. This tests label agreement only.

Measured with Python 3.12, pandas 2.2.3 and scikit-learn 1.8.0. Different versions can change ties and rounding. Keep the holdout separate when developing improvements.

## Code Architecture

`load_data()` resolves the CSV relative to its module. `select_data()` returns inputs and target. `split_data()` reserves the test set before `make_model()` creates an unfitted estimator. Only the training partition enters `fit()`. Then `evaluate()` scores the held-out rows and `predict()` handles a single example. Exclude crop labels and any summaries computed from test crops when building input features.

## Contribution Opportunities

- **Data preprocessing** — Locate negative or missing N, P and K values.
- **Exploratory data analysis** — Summarise the records available for each crop.
- **Feature engineering** — Compare an N to P ratio against the raw baseline.
- **Machine learning** — Show which crop labels the tree interchanges.
- **Data visualization** — Show pH distributions for selected crops.
- **User interface** — Handle humidity outside zero to 100 percent.
- **Testing** — Check the mapping of the three soil nutrients.
- **Documentation** — Explain which units are documented and which are unknown.
- **Performance** — Measure node count and prediction time at several depths.
- **Code quality** — Associate labels, units and keys in a single structure.

## Future Enhancements

Check measurement scales and provenance before combining new field records. Additional proposals include forest comparison, neighbour comparison, pruning study, multiple labels, seasonal records, regional validation. See the contribution guide for expected behaviour and checks.

## Known Limitations

The records are augmented and balanced by crop. A random row split does not test new farms or seasons. No evidence of yield, profitability or local crop suitability follows from predicting a label. Educational prediction only. Consult a local agricultural expert before farming decisions.

## Testing Instructions

1. Run the terminal example above and compare its metric and prediction.
2. Enter a nonnumeric pH. The process should stop without printing a crop label.
3. Restart the notebook and run every cell. Check for 2,200 rows, 440 held-out examples, a plot of record counts by crop and the same evaluation result.
4. Confirm that the run leaves the raw file unchanged with `git diff -- data/raw/dataset.csv`.

## Troubleshooting

| Symptom | Check |
|---|---|
| Missing module | Activate the environment and run `python -m pip install -r requirements.txt`. |
| Missing dataset | Restore `data/raw/dataset.csv` and preserve the project hierarchy. |
| Interpreter mismatch | Check `python --version` and recreate the environment with Python 3.10+. |
| Wrong notebook imports | Restart in this folder with the matching kernel and run the imports cell first. |
| Unexpected result | Enter the seven readings in the order shown. N, P and K follow the source scale. Compare against the example before editing the data. |

## Frequently Asked Questions

**Can I plant the predicted crop?**

Use the result only for study. Ask a local agricultural expert to assess field conditions and crop suitability.

**Are N, P and K fertiliser doses?**

The publisher describes ratios without a specified conversion. Do not interpret them as application rates.

## Contributing

The [contribution guide](CONTRIBUTING.md) lists 30 proposals and review criteria. Contributions across features and projects are welcome. Your pull request is your submission.

## Learning Resources

[Python tutorial](https://docs.python.org/3/tutorial/) · [Pandas guide](https://pandas.pydata.org/docs/user_guide/) · [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) · [Decision tree reference](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)

## Acknowledgements

[Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) · Atharva Ingle, Kaggle · [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) with a copy in `data/Apache-2.0.txt`. Thanks to the maintainers of Python, pandas, scikit-learn, Matplotlib and Jupyter, and to the JIT ACM Student Chapter for hosting the 15 Days Dev Challenge 2026.


## Optional reproducible model benchmark

Run `python train_model.py --seed 42 --artifact models/benchmark.joblib` to compare candidate models on five training folds, select by macro F1 (higher is better), and evaluate the selected fitted model on the unchanged seed-42 holdout. Results go to `reports/figures/training_metrics.json` by default; both the artifact and report are local outputs. Only load joblib artifacts you trust. The original terminal demo remains unchanged. Reported holdout accuracy is not proof of real-world generalization.

### Training notebook

Open `notebooks/CropSuggest.ipynb` after installing requirements, then restart the kernel and run all cells. It reuses `train_model.benchmark` for CV/model selection, plots training-fold scores, reports final holdout metrics and verifies model export/reload in a temporary directory. Launch Jupyter from CropSuggest/ or its notebooks/ folder.
