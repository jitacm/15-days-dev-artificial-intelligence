![PricePredict — House price prediction](assets/banner.svg)

# PricePredict — House price prediction

![Python 3.10+, Pandas, Scikit-learn, Jupyter Notebook ](assets/badges.svg)

How much can the size and layout of a home tell us about its recorded price? Enter five property measurements to see a numerical estimate and the typical size of an error on held-out houses.

> **Usage note** — A model estimate in source units, not a property valuation.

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

Exploring residential listings and auditing differences between recorded and estimated prices are practical contexts for this exercise. Use the terminal to see a prediction, then follow the [notebook](notebooks/PricePredict.ipynb) to see the data behind it. Both use the bundled CSV and fit locally on a CPU.

## Problem Statement

Two homes with the same area can differ in layout and parking. A simple additive model estimates a continuous value from those differences while leaving neighbourhood and amenity effects open for study.

## Project Objectives

- Identify how five property counts and measurements relate to `price`.
- Train a reproducible linear regression baseline.
- Examine area versus price and interpret mean absolute error.

## Real-World Applications

Exploring residential listings and auditing differences between recorded and estimated prices. A high price may reflect location or amenities omitted from the five inputs.

## Learning Outcomes

Relate the fitted price to the area scatter and distinguish a price from an error. Explain the difference between fitting on training rows and measuring performance on the holdout.

## Technology Stack

| Tool | Purpose | Use here |
|---|---|---|
| Python 3.10+ | Application logic | Terminal workflow and relative file paths |
| Pandas | Tabular data | Load 545 rows and select predictors |
| Scikit-learn | Model and metric | Linear regression and mean absolute error |
| Matplotlib | Visual exploration | Area versus price |
| Jupyter Notebook | Interactive study | Run each step and inspect intermediate values |

## Machine Learning Algorithm

**Linear regression** · Ordinary least squares fits an intercept and five slopes. The estimate is **b₀ + b₁ × area + … + b₅ × parking**. Training minimises the sum of squared residuals. Each slope describes a change with other inputs held fixed. This is easy to inspect, but extreme prices and correlated counts can distort the fit.

## System Workflow

```mermaid
flowchart TD
    A["Housing Prices Dataset"] --> B["Read local CSV"]
    B --> C["Five property counts and measurements"]
    C --> D["Reserve 109 test rows"]
    D --> E["Fit Linear regression"]
    E --> F["Measure mean absolute error"]
    F --> G["Estimated price (source units)"]
```

## Dataset Description

[Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) · M Yasser H, Kaggle · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

The file has no age, exact location or property ID. Each row describes a residential property with a recorded price. The included file is the unchanged Housing.csv under a local filename. The publisher does not establish currency, area units, valuation date or geographic scope.

| Property | Value |
|---|---|
| Records | 545 |
| Columns | 13 including target |
| Baseline inputs | 5 source fields |
| Predictors | `area`, `bedrooms`, `bathrooms`, `stories`, `parking` |
| Target | `price` |
| Labels | Continuous price. No discrete target categories. |

| Field | Type | Meaning and units |
|---|---|---|
| price | integer | Recorded price in source units, target |
| area | integer | Property area in source units |
| bedrooms | integer | Bedroom count |
| bathrooms | integer | Bathroom count |
| stories | integer | Number of storeys |
| mainroad | text | Main road access, yes/no |
| guestroom | text | Guest room, yes/no |
| basement | text | Basement, yes/no |
| hotwaterheating | text | Hot water heating, yes/no |
| airconditioning | text | Air conditioning, yes/no |
| parking | integer | Parking spaces |
| prefarea | text | Preferred area flag, yes/no |
| furnishingstatus | text | furnished, semi-furnished or unfurnished |


No blank cells. Several amenities are categorical and do not enter the baseline. See the [dataset guide](data/DATASET.md) and [raw table](data/raw/dataset.csv).

### First two observations

```text
   price  area  bedrooms  bathrooms  stories mainroad guestroom basement hotwaterheating airconditioning  parking prefarea furnishingstatus
13300000  7420         4          2        3      yes        no       no              no             yes        2      yes        furnished
12250000  8960         4          4        4      yes        no       no              no             yes        3       no        furnished
```

## Project Folder Structure

```text
PricePredict/
  .gitignore
  README.md
  assets/badges.svg
  assets/banner.svg
  data/DATASET.md
  data/processed/.gitkeep
  data/raw/dataset.csv
  main.py
  models/.gitkeep
  notebooks/PricePredict.ipynb
  reports/figures/.gitkeep
  requirements.txt
  src/__init__.py
  src/batch.py
  src/load_data.py
  src/predict.py
  src/train.py
  tests/test_batch.py
```

## File Guide

| Path | Responsibility |
|---|---|
| `main.py` | Train, evaluate and display the estimated price (source units) |
| `src/__init__.py` | Mark the local source package |
| `src/load_data.py` | Read the table and select five property counts and measurements |
| `src/train.py` | Split rows, construct Linear regression and measure mean absolute error |
| `src/predict.py` | Format one model input and return its output |
| `src/batch.py` | Read a CSV of listings, flag unusable rows and estimate the rest |
| `tests/test_batch.py` | Batch prediction tests |
| `notebooks/PricePredict.ipynb` | Inspect the data, plot area versus price and try a held-out record |
| `data/raw/dataset.csv`, `data/DATASET.md` | Source values, dictionary, rights and provenance |
| `assets/banner.svg` | Local vector illustration and accompanying `assets/badges.svg` technology strip |
| `requirements.txt`, `.gitignore` | Installation dependencies and local file exclusions |
| `README.md`, `CONTRIBUTING.md` | Usage and development guides |
| `.gitkeep` files | Reserve processed data, model and figure folders without shipping trained models |

## Existing Features

- **Terminal** — load the CSV, show its shape, train the estimator, report the test metric and display a single prediction.
- **Batch** — estimate every listing in a local CSV and explain any skipped rows.
- **Notebook** — preview records, inspect column types, missing counts and descriptive statistics, plot area versus price and compare a prediction with the recorded value.
- **Inputs** — Type five values in prompt order. Use the same units as the source table.

## Installation Guide

Use Python 3.10 or newer with pip and Git. From an existing checkout, navigate to `PricePredict/`. For a new checkout run

```bash
git clone https://github.com/jitacm/15-days-dev-artificial-intelligence.git
cd 15-days-dev-artificial-intelligence/PricePredict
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

Each launch trains a fresh model in memory. Type five values in prompt order. Use the same units as the source table.

To estimate several listings, pass a CSV whose header includes `area`, `bedrooms`, `bathrooms`, `stories` and `parking`. Column order does not matter and other columns are ignored.

```bash
python main.py --batch listings.csv
```

Rows are numbered from 1 without the header and keep their input order. A row with a missing, non-numeric or negative value, or an area of zero, is reported and skipped. For example

```text
Estimated prices (source units):
Row 1: 6,058,267.45
Row 2: skipped (area is missing)
Estimated 1 of 2 listings.
```

```bash
python -m notebook notebooks/PricePredict.ipynb
```

Select the environment's Python kernel, restart and run all cells in order. The chart appears in the notebook. Use a fresh kernel when switching projects because each has its own `src` package.

## Example Input and Output

After the dataset preview and evaluation, the terminal session looks like this.

```text
Area (source units): 6000
Bedrooms: 3
Bathrooms: 2
Stories: 2
Parking spaces: 1
Estimated price (source units): 6,058,267.45
```

This is the fitted estimate for the entered layout. The difference from a real sale could be large.

## Model Evaluation

**Mean absolute error: 1,127,483.35** · 436 training rows · 109 test rows · seed 42.

A random split is used for the continuous target. MAE averages the absolute difference between each estimate and recorded price. Lower is better. The result is an average error in source price units, not an error bound for a particular house.

Measured with Python 3.12, pandas 2.2.3 and scikit-learn 1.8.0. Different versions can change ties and rounding. Keep the holdout separate when developing improvements.

## Code Architecture

`load_data()` resolves the CSV relative to its module. `select_data()` returns inputs and target. `split_data()` reserves the test set before `make_model()` creates an unfitted estimator. Only the training partition enters `fit()`. Then `evaluate()` scores the held-out rows and `predict()` handles a single example. Exclude price from all predictors, including any future derived columns.

## Contribution Opportunities

- **Data preprocessing** — List nonstandard yes/no values by housing column.
- **Exploratory data analysis** — Report house counts by number of spaces.
- **Feature engineering** — Include the yes/no area preference without assuming coordinates.
- **Machine learning** — Report RMSE beside MAE in price units.
- **Data visualization** — Show the spread of floor areas in labelled bins.
- **User interface** — Reject fractional and negative bedroom counts.
- **Testing** — Check how inputs map to named columns.
- **Documentation** — Explain parking and preferred area fields using a listing.
- **Performance** — Measure single-row versus vectorised housing prediction.
- **Code quality** — Keep input text beside the property field it describes.

## Future Enhancements

Check units and investigate unusual area values before encoding amenities. Additional proposals include tree regression, forest baseline, housing validation folds, model reuse. See the contribution guide for expected behaviour and checks.

## Known Limitations

A high price may reflect location or amenities omitted from the five inputs. The model can extrapolate to implausible values and cannot establish the market price of a particular home. A model estimate in source units, not a property valuation.

## Testing Instructions

1. Run the terminal example above and compare its metric and prediction.
2. Enter text for the area. The process should stop with a conversion message.
3. Restart the notebook and run every cell. Check for 545 rows, 109 held-out examples, a plot of area versus price and the same evaluation result.
4. Confirm that the run leaves the raw file unchanged with `git diff -- data/raw/dataset.csv`.

## Troubleshooting

| Symptom | Check |
|---|---|
| Missing module | Activate the environment and run `python -m pip install -r requirements.txt`. |
| Missing dataset | Restore `data/raw/dataset.csv` and preserve the project hierarchy. |
| Interpreter mismatch | Check `python --version` and recreate the environment with Python 3.10+. |
| Wrong notebook imports | Restart in this folder with the matching kernel and run the imports cell first. |
| Unexpected result | Type five values in prompt order. Use the same units as the source table. Compare against the example before editing the data. |

## Frequently Asked Questions

**Can I use an address?**

The table contains a preferred-area flag but no addresses. The baseline uses numeric fields only.

**Why do identical layouts get the same estimate?**

The fitted linear rule cannot see any difference outside its five inputs.

## Contributing

The [contribution guide](CONTRIBUTING.md) lists 25 proposals and review criteria. Contributions across features and projects are welcome. Your pull request is your submission.

## Learning Resources

[Python tutorial](https://docs.python.org/3/tutorial/) · [Pandas guide](https://pandas.pydata.org/docs/user_guide/) · [Scikit-learn](https://scikit-learn.org/stable/user_guide.html) · [Linear regression reference](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)

## Acknowledgements

[Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) · M Yasser H, Kaggle · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Thanks to the maintainers of Python, pandas, scikit-learn, Matplotlib and Jupyter, and to the JIT ACM Student Chapter for hosting the 15 Days Dev Challenge 2026.
