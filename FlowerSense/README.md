![FlowerSense — Flower species classification](assets/banner.svg)

# FlowerSense — Flower species classification

![Python 3.10+, Pandas, Scikit-learn, Jupyter Notebook](assets/badges.svg)

A ruler gives four measurements for an iris specimen. Find which labelled flowers are closest to it and see how a vote among five neighbours turns measurements into a species name.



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
| Scikit-learn | Model and metric | K-nearest neighbors and accuracy |
| Matplotlib | Visual exploration | Petal length versus width |
| Jupyter Notebook | Interactive study | Run each step and inspect intermediate values |

## Machine Learning Algorithm

**K-nearest neighbors** · KNN stores training measurements. For each candidate it computes **distance = √Σ(xᵢ − zᵢ)²** and selects the five shortest distances. The most frequent species wins. This suits a small labelled collection and allows curved boundaries. Features with a larger numerical spread can dominate the vote.

## System Workflow

```mermaid
flowchart TD
    A["Iris"] --> B["Read local CSV"]
    B --> C["Four measurements in cm"]
    C --> D["Reserve 30 test rows"]
    D --> E["Fit K-nearest neighbors"]
    E --> F["Measure accuracy"]
    F --> G["Predicted species"]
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


No blank cells. One repeated row is retained from the original data. See the [dataset guide](data/DATASET.md) and [raw table](data/raw/dataset.csv).

### First two observations

```text
 sepal_length  sepal_width  petal_length  petal_width     species
          5.1          3.5           1.4          0.2 Iris Setosa
          4.9          3.0           1.4          0.2 Iris Setosa
```

## Project Folder Structure

```text
FlowerSense/
  .gitignore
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
```

## File Guide

| Path | Responsibility |
|---|---|
| `main.py` | Train, evaluate and display the predicted species |
| `src/__init__.py` | Mark the local source package |
| `src/load_data.py` | Read the table and select four measurements in cm |
| `src/train.py` | Split rows, construct K-nearest neighbors and measure accuracy |
| `src/predict.py` | Format one model input and return its output |
| `notebooks/FlowerSense.ipynb` | Inspect the data, plot petal length versus width and try a held-out record |
| `data/raw/dataset.csv`, `data/DATASET.md` | Source values, dictionary, rights and provenance |
| `assets/banner.svg` | Local vector illustration and accompanying `assets/badges.svg` technology strip |
| `requirements.txt`, `.gitignore` | Installation dependencies and local file exclusions |
| `README.md`, `CONTRIBUTING.md` | Usage and development guides |
| `.gitkeep` files | Reserve processed data, model and figure folders without shipping trained models |

## Existing Features

- **Terminal** — load the CSV, show its shape, train the estimator, report the test metric and display a single prediction.
- **Notebook** — preview records, inspect column types, missing counts and descriptive statistics, plot petal length versus width and compare a prediction with the recorded value.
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

Each launch trains a fresh model in memory. Supply sepal length, sepal width, petal length and petal width in centimetres, in that order.

```bash
python -m notebook notebooks/FlowerSense.ipynb
```

Select the environment's Python kernel, restart and run all cells in order. The chart appears in the notebook. Use a fresh kernel when switching projects because each has its own `src` package.

## Example Input and Output

After the dataset preview and evaluation, the terminal session looks like this.

```text
Sepal length (cm): 5.1
Sepal width (cm): 3.5
Petal length (cm): 1.4
Petal width (cm): 0.2
Predicted species: Iris Setosa
```

The five nearest training measurements favour Setosa.

## Model Evaluation

**Accuracy: 100.00%** · 120 training rows · 30 test rows · seed 42.

Stratification keeps the proportions of each class similar on both sides. Accuracy is the number of correct predictions divided by the number tested. All 30 held-out flowers were labelled correctly on this split. A different sample might contain more borderline flowers.

Measured with Python 3.12, pandas 2.2.3 and scikit-learn 1.8.0. Different versions can change ties and rounding. Keep the holdout separate when developing improvements.

## Code Architecture

`load_data()` resolves the CSV relative to its module. `select_data()` returns inputs and target. `split_data()` reserves the test set before `make_model()` creates an unfitted estimator. Only the training partition enters `fit()`. Then `evaluate()` scores the held-out rows and `predict()` handles a single example. Keep species names out of distances and preserve the measurement order.

## Contribution Opportunities

- **Data preprocessing** — Flag missing or nonpositive petal and sepal dimensions.
- **Exploratory data analysis** — Compare minimum and maximum petal length per species.
- **Feature engineering** — Add a length-to-width feature with a zero guard.
- **Machine learning** — Report precision and recall for each species.
- **Data visualization** — Draw a labelled count chart for the dataset.
- **User interface** — Explain the expected units and recover from invalid entries.
- **Testing** — Check the species names returned for known fixtures.
- **Documentation** — Describe how to distinguish petal from sepal dimensions.
- **Performance** — Compare brute force and tree lookup times.
- **Code quality** — Generate flower prompts from the measurement names.

## Future Enhancements

Verify measurements and fit any future scaler on training rows only. Additional proposals include neighbour tuning, decision boundaries, logistic baseline, interactive measurement plot. See the contribution guide for expected behaviour and checks.

## Known Limitations

The table has a repeated measurement row and three equally represented classes. A single small test split can look perfect even when unusual specimens are hard to classify. Unknown species still receive a known label. 

## Testing Instructions

1. Run the terminal example above and compare its metric and prediction.
2. Enter a nonnumeric width. The terminal should report the conversion problem.
3. Restart the notebook and run every cell. Check for 150 rows, 30 held-out examples, a plot of petal length versus width and the same evaluation result.
4. Confirm that the run leaves the raw file unchanged with `git diff -- data/raw/dataset.csv`.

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

Five provides a simple fixed baseline. It has not been tuned to this split.

**Can I submit a photograph?**

This model uses measurements in centimetres. A photo has no physical scale by itself.

## Contributing

The [contribution guide](CONTRIBUTING.md) lists 25 proposals and review criteria. Contributions across features and projects are welcome. Your pull request is your submission.

## Learning Resources

[Python tutorial](https://docs.python.org/3/tutorial/) · [Pandas guide](https://pandas.pydata.org/docs/user_guide/) · [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) · [K-nearest neighbors reference](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)

## Acknowledgements

[Iris](https://archive.ics.uci.edu/dataset/53/iris) · R. A. Fisher, UCI Machine Learning Repository, via scikit-learn · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Thanks to the maintainers of Python, pandas, scikit-learn, Matplotlib and Jupyter, and to the JIT ACM Student Chapter for hosting the 15 Days Dev Challenge 2026.



# FlowerSense 🌸

FlowerSense is a Machine Learning project that classifies Iris flowers into three species using the K-Nearest Neighbors (KNN) algorithm.

## Features
- Loads the Iris dataset from a local CSV file.
- Trains a KNN classification model.
- Evaluates model accuracy.
- Generates a confusion matrix.
- Generates a classification report.
- Saves and loads the trained model using Joblib.

## Technologies
- Python
- Pandas
- Scikit-learn
- Joblib

## Dataset
150 samples and 4 input features:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

Target classes:
- Iris Setosa
- Iris Versicolor
- Iris Virginica

## Run the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python main.py
```

## Model
Algorithm: K-Nearest Neighbors (KNN)

Number of Neighbors: 5

Train-Test Split: 80:20

Random State: 42
