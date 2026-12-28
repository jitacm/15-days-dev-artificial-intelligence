![FlowerSense — Flower species classification](assets/banner.svg)

# FlowerSense — Flower species classification

![Python 3.10+, Pandas, Scikit-learn, Jupyter Notebook](assets/badges.svg)

A ruler gives four measurements for an iris specimen. Find which labelled flowers are closest to it and see how a vote among five neighbours turns measurements into a species name.



## Table of Contents

- [Project Overview](#project-overview) · [Problem Statement](#problem-statement) · [Project Objectives](#project-objectives)
- [Real-World Applications](#real-world-applications) · [Learning Outcomes](#learning-outcomes) · [Technology Stack](#technology-stack)
- [Machine Learning Algorithm](#machine-learning-algorithm) · [System Workflow](#system-workflow) · [Dataset Description](#dataset-description)
- [Measuring Guide](#measuring-guide) · [Project Folder Structure](#project-folder-structure) · [File Guide](#file-guide)
- [Existing Features](#existing-features) · [Installation Guide](#installation-guide) · [How to Run](#how-to-run)
- [Example Input and Output](#example-input-and-output) · [Model Evaluation](#model-evaluation) · [Code Architecture](#code-architecture)
- [Contribution Opportunities](#contribution-opportunities) · [Future Enhancements](#future-enhancements) · [Known Limitations](#known-limitations)
- [Testing Instructions](#testing-instructions) · [Troubleshooting](#troubleshooting) · [Frequently Asked Questions](#frequently-asked-questions)
- [Contributing](#contributing) · [Learning Resources](#learning-resources) · [Acknowledgements](#acknowledgements)

## Project Overview

Organising measurements in botany labs and checking entries in teaching collections are practical contexts for this exercise. Use the terminal to see a prediction, then follow the [notebook](notebooks/FlowerSense.ipynb) to see the data behind it. Both use the bundled CSV and fit locally on a CPU.

## Problem Statement

Petal and sepal dimensions overlap between species. Comparing nearby labelled measurements gives a reproducible baseline when a single length threshold would be ambiguous.

## Project Objectives

- Identify how four measurements in cm relate to `species`.
- Train a reproducible k-nearest neighbors baseline.
- Examine petal length versus width and interpret accuracy.

## Real-World Applications

Organising measurements in botany labs and checking entries in teaching collections. The table has a repeated measurement row and three equally represented classes.

## Learning Outcomes

Connect the distances in four dimensions with the two dimensions visible in the scatter plot. Explain the difference between fitting on training rows and measuring performance on the holdout.

## Technology Stack

| Tool | Purpose | Use here |
|---|---|---|
| Python 3.10+ | Application logic | Terminal workflow and relative file paths |
| Pandas | Tabular data | Load 150 rows and select predictors |
| Scikit-learn | Model and metric | K-nearest neighbors, scalers, CV tuning, tree & logistic comparisons |
| Matplotlib | Visual exploration | Species counts, pairwise grid, confusion matrix, interactive point plot |
| Jupyter Notebook | Interactive study | Run each step and inspect intermediate values |

## Machine Learning Algorithm

**K-nearest neighbors** · KNN stores training measurements. For each candidate it computes **distance = √Σ(xᵢ − zᵢ)²** and selects the five shortest distances. The most frequent species wins. This suits a small labelled collection and allows curved boundaries. Features with a larger numerical spread can dominate the vote.

## System Workflow

```mermaid
flowchart TD
    A["Iris"] --> B["Read local CSV"]
    B --> C["Audit & four measurements in cm"]
    C --> D["Reserve 30 test rows"]
    D --> E["Fit K-nearest neighbors"]
    E --> F["Measure accuracy & per-class metrics"]
    F --> G["Predicted species, vote share & species card"]
```

## Dataset Description

[Iris](https://archive.ics.uci.edu/dataset/53/iris) · R. A. Fisher, UCI Machine Learning Repository, via scikit-learn · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Each row records one flower. All 150 rows come from sklearn.datasets.load_iris, which uses the corrected measurements. The CSV uses short headers and expands each target code to its species name.

| Property | Value |
|---|---|
| Records | 150 |
| Columns | 5 including target |
| Baseline inputs | 4 source fields |
| Predictors | `sepal_length`, `sepal_width`, `petal_length`, `petal_width` |
| Target | `species` |
| Labels | Iris Setosa, Iris Versicolor, Iris Virginica |

| Field | Type | Meaning and units |
|---|---|---|
| sepal_length | decimal | Length of outer floral part, cm |
| sepal_width | decimal | Width of outer floral part, cm |
| petal_length | decimal | Petal length, cm |
| petal_width | decimal | Petal width, cm |
| species | text | Iris species name, target |


No blank cells. One repeated row is retained from the original data (`5.8, 2.7, 5.1, 1.9, Iris Virginica`, appearing twice). See the [dataset guide](data/DATASET.md) and [raw table](data/raw/dataset.csv).

### First two observations

```text
 sepal_length  sepal_width  petal_length  petal_width     species
          5.1          3.5           1.4          0.2 Iris Setosa
          4.9          3.0           1.4          0.2 Iris Setosa
```

## Measuring Guide

Iris flowers look like they have six petals, arranged in two distinct whorls of three:

- **Sepals (outer whorl, called *falls*)** — the three outer segments that typically spread horizontally or arch downward to act as a landing platform for pollinators. In *Iris* species, sepals are generally larger than the inner petals and often carry a contrasting colour patch (signal) near the base.
- **Petals (inner whorl, called *standards*)** — the three true inner petals that sit between the sepals and usually stand more upright or curve inward toward the centre of the flower. In *Iris setosa*, the inner petals are strongly reduced (about 1–2 cm long and 0.3–0.4 cm wide) compared with the large outer sepals.

Measure length from the base of the segment to its furthest tip, and width across the widest span perpendicular to the length, using a centimetre ruler (cm). Do not confuse the three flattened **style branches** arching over the sepals with petals.

*Botanical morphology reference: Flora of North America (eFloras.org) — [Iris setosa](http://www.efloras.org/florataxon.aspx?flora_id=1&taxon_id=200028212), [Iris versicolor](http://www.efloras.org/florataxon.aspx?flora_id=1&taxon_id=200028227), and [Iris virginica](http://www.efloras.org/florataxon.aspx?flora_id=1&taxon_id=242101722).*

### Labelled example mapping four readings to four prompts

Using the first observation from `data/raw/dataset.csv` (`Iris Setosa`):

| Order | Reading (cm) | Floral part | Terminal prompt | Feature column |
|---|---|---|---|---|
| 1 | `5.1` | Outer sepal (fall), base to tip | `Sepal length (cm)` | `sepal_length` |
| 2 | `3.5` | Outer sepal (fall), widest span | `Sepal width (cm)` | `sepal_width` |
| 3 | `1.4` | Inner petal (standard), base to tip | `Petal length (cm)` | `petal_length` |
| 4 | `0.2` | Inner petal (standard), widest span | `Petal width (cm)` | `petal_width` |

Always supply measurements in this exact order: sepal length, sepal width, petal length, petal width. When importing a CSV file with `--csv`, columns are matched by header name instead of column position.

## Project Folder Structure

```text
FlowerSense/
  .gitignore
  CONTRIBUTING.md
  README.md
  assets/badges.svg
  assets/banner.svg
  data/DATASET.md
  data/processed/.gitkeep
  data/raw/dataset.csv
  main.py
  models/.gitkeep
  notebooks/FlowerSense.ipynb
  reports/figures/.gitkeep
  requirements.txt
  src/__init__.py
  src/load_data.py
  src/predict.py
  src/train.py
  tests/test_flowersense.py
```

## File Guide

| Path | Responsibility |
|---|---|
| `main.py` | Terminal workflow, schema-driven cm prompts, in-place recovery, species cards, CSV import, session prediction log, comparisons, and interactive Matplotlib plot |
| `src/__init__.py` | Mark the local source package |
| `src/load_data.py` | Read the table, select predictors, audit missing/nonpositive measurements, compute species ranges, and list repeated flowers |
| `src/train.py` | Split rows, construct KNN, standard/min-max scaling pipelines, petal ratio & sepal footprint features, class metrics, neighbour votes, lookup benchmark, stratified CV tuning, decision tree & logistic baselines |
| `src/predict.py` | Format one model input with predictor column names and return its output |
| `notebooks/FlowerSense.ipynb` | EDA (counts, petal ranges, repeated rows), pairwise grid, confusion matrix, baseline evaluation, and model comparisons |
| `tests/test_flowersense.py` | Standard-library `unittest` suite covering schema, recovery, dataset integrity, species cards, CSV import, records, distance fixtures, scaling, tuning, and comparisons |
| `data/raw/dataset.csv`, `data/DATASET.md` | Source values, dictionary, rights and provenance |
| `assets/banner.svg` | Local vector illustration and accompanying `assets/badges.svg` technology strip |
| `requirements.txt`, `.gitignore` | Installation dependencies and local file exclusions |
| `README.md`, `CONTRIBUTING.md` | Usage and development guides |
| `.gitkeep` files | Reserve processed data, model and figure folders without shipping trained models |

## Existing Features

- **Terminal** — load the CSV, show its shape, audit measurements, train the baseline estimator, report accuracy, prompt in centimetres with in-place recovery, and display the predicted species, neighbour vote share, and a sourced species card.
- **Optional CLI modes** — `--audit` prints the measurement audit, `--compare` prints scaling/normalisation/feature/metric/benchmark/CV-tuning/tree/logistic comparisons, `--csv <path>` imports specimens by column name regardless of column order, `--save-records <path>` exports logged predictions with units, and `--interactive` opens a Matplotlib plot where dragging/clicking updates coordinates and predicted species.
- **Notebook** — preview records, inspect column types and measurement audit, plot species counts, compute petal length ranges, list repeated rows without dropping them, draw a consistent-colour pairwise grid and holdout confusion matrix, and run the shared evaluation/comparison helpers.
- **Inputs** — Supply sepal length, sepal width, petal length and petal width in centimetres, in that order.

## Installation Guide

Use Python 3.10 or newer with pip and Git. From an existing checkout, navigate to `FlowerSense/`. For a new checkout run

```bash
git clone https://github.com/jitacm/15-days-dev-artificial-intelligence.git
cd 15-days-dev-artificial-intelligence/FlowerSense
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

Optional flags:

```bash
python main.py --audit
python main.py --compare
python main.py --csv path/to/specimens.csv --save-records data/processed/predictions.csv
python main.py --interactive
```

Each launch trains a fresh model in memory. Supply sepal length, sepal width, petal length and petal width in centimetres, in that order.

```bash
python -m notebook notebooks/FlowerSense.ipynb
```

Select the environment's Python kernel, restart and run all cells in order. All charts appear in the notebook. Use a fresh kernel when switching projects because each has its own `src` package.

## Example Input and Output

After the dataset preview and evaluation, the terminal session looks like this.

```text
Accuracy: 100.00%
Enter the four iris measurements in centimetres (cm), in the order shown below:
Sepal length (cm): 5.1
Sepal width (cm): 3.5
Petal length (cm): 1.4
Petal width (cm): 0.2
Predicted species: Iris Setosa
Neighbour vote: 100% vote share (5/5 neighbours)
Species card — Iris Setosa (Beach-head iris)
  Scientific name: Iris setosa Pallas ex Link
  Description: Dark blue-violet to red-purple flowers with large outer sepals (about 4-6 cm long, 3-5 cm wide) and strongly reduced, narrow inner petals (about 1-2 cm long, 0.3-0.4 cm wide) tipped with a short bristle. Native to northern wet meadows, ponds, and coastal habitats in Alaska, eastern Canada, and parts of Asia.
  Source: Flora of North America (eFloras.org) — http://www.efloras.org/florataxon.aspx?flora_id=1&taxon_id=200028212
```

If a blank or nonnumeric entry is typed at any prompt, FlowerSense reports the problem and re-prompts for that exact measurement so you can correct it in place.

## Model Evaluation

**Accuracy: 100.00%** · 120 training rows · 30 test rows · seed 42.

Stratification keeps the proportions of each class similar on both sides. Accuracy is the number of correct predictions divided by the number tested. All 30 held-out flowers were labelled correctly on this split. A different sample might contain more borderline flowers.

Measured with Python 3.12, pandas 2.2.3 and scikit-learn 1.8.0. Different versions can change ties and rounding. Keep the holdout separate when developing improvements. All scalers (`StandardScaler`, `MinMaxScaler`), cross-validation neighbour tuning, and the scaled multiclass logistic regression pipeline fit preprocessing strictly inside training partitions/folds.

## Code Architecture

`load_data()` resolves the CSV relative to its module. `select_data()` returns inputs and target. `audit_measurements()` flags missing or nonpositive values without altering raw data. `split_data()` reserves the test set before `make_model()` creates an unfitted estimator. Only the training partition enters `fit()` (and `Pipeline` wraps every scaler inside training folds). `evaluate()`, `class_metrics_report()`, `benchmark_neighbor_lookup()`, `tune_neighbors()`, `compare_knn_and_tree()`, and `evaluate_logistic_baseline()` provide reproducible evaluation and comparisons. `predict()` and `predict_with_votes()` handle single examples with consistent column order. `main.py` keeps schema-driven prompts, sourced species cards, CSV import by header name, independent session prediction records, and the interactive Matplotlib plot separate from model fitting.

## Contribution Opportunities

All 25 proposals listed in [CONTRIBUTING.md](CONTRIBUTING.md) (8 Beginner, 13 Intermediate, 4 Advanced) are implemented across `src/load_data.py`, `src/train.py`, `main.py`, `notebooks/FlowerSense.ipynb`, `tests/test_flowersense.py`, and `README.md`.

## Future Enhancements

Explore additional external validation sets (preserving attribution and licensing), confidence calibration, and packaging a clean CLI entry point while keeping CPU execution fast and beginner-friendly.

## Known Limitations

The table has a repeated measurement row and three equally represented classes. A single small test split can look perfect even when unusual specimens are hard to classify. Unknown species still receive a known label. Interactive Matplotlib dragging requires a GUI-capable Matplotlib backend.

## Testing Instructions

1. Run the standard-library unit tests:
   ```bash
   python -m unittest discover -s tests
   ```
2. Run the terminal example above and compare its metric, vote share, species card, and prediction.
3. Enter a blank or nonnumeric width. The terminal reports the problem and lets you correct that prompt in place.
4. Restart the notebook kernel and run every cell. Check for 150 rows, 50 observations per species, 30 held-out examples, pairwise plots, confusion matrix summing to 30, and consistent evaluation results.
5. Confirm that the run leaves the raw file unchanged with `git diff -- data/raw/dataset.csv`.

## Troubleshooting

| Symptom | Check |
|---|---|
| Missing module | Activate the environment and run `python -m pip install -r requirements.txt`. |
| Missing dataset | Restore `data/raw/dataset.csv` and preserve the project hierarchy. |
| Interpreter mismatch | Check `python --version` and recreate the environment with Python 3.10+. |
| Wrong notebook imports | Restart in this folder with the matching kernel and run the imports cell first. |
| Unexpected result | Supply sepal length, sepal width, petal length and petal width in centimetres, in that order. Compare against the example before editing the data. |

## Frequently Asked Questions

**Why five neighbours?**

Five provides a simple fixed baseline. It has not been tuned to this split. Use `python main.py --compare` or `tune_neighbors()` to inspect stratified CV scores across candidate values of `k`.

**Can I submit a photograph?**

This model uses measurements in centimetres. A photo has no physical scale by itself.

## Contributing

The [contribution guide](CONTRIBUTING.md) lists 25 proposals and review criteria. Contributions across features and projects are welcome. Your pull request is your submission.

## Learning Resources

[Python tutorial](https://docs.python.org/3/tutorial/) · [Pandas guide](https://pandas.pydata.org/docs/user_guide/) · [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) · [K-nearest neighbors reference](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)

## Acknowledgements

[Iris](https://archive.ics.uci.edu/dataset/53/iris) · R. A. Fisher, UCI Machine Learning Repository, via scikit-learn · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Botanical species descriptions and floral morphology references from [Flora of North America (eFloras.org)](http://www.efloras.org/flora_page.aspx?flora_id=1): [Iris setosa](http://www.efloras.org/florataxon.aspx?flora_id=1&taxon_id=200028212), [Iris versicolor](http://www.efloras.org/florataxon.aspx?flora_id=1&taxon_id=200028227), and [Iris virginica](http://www.efloras.org/florataxon.aspx?flora_id=1&taxon_id=242101722). Thanks to the maintainers of Python, pandas, scikit-learn, Matplotlib and Jupyter, and to the JIT ACM Student Chapter for hosting the 15 Days Dev Challenge 2026.
