# Iris

[Local CSV](raw/dataset.csv) · [Project guide](../README.md)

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


## Coverage and quality

No blank cells. One repeated row is retained from the original data. The table has a repeated measurement row and three equally represented classes. A single small test split can look perfect even when unusual specimens are hard to classify. Unknown species still receive a known label.

## Exploration

Compare petal widths across species and check whether repeated rows represent distinct specimens.

## Preprocessing ideas

Verify measurements and fit any future scaler on training rows only. Preserve the source file. Keep derived tables under `data/processed/` and document their units and transformations.

## Attribution

Credit R. A. Fisher, UCI Machine Learning Repository, via scikit-learn for [Iris](https://archive.ics.uci.edu/dataset/53/iris). The transformations for this copy are described above. Retain source and licence information with redistributed copies. 

## Current training policy

The original CSV retains all 150 rows. The training workflow verifies input quality and drops a single exact repeat, then splits 149 unique rows into 119 training and 30 testing rows using stratification (seed 42). The generated split CSVs contain original zero-based row IDs for auditing, not model features. Five-fold model selection and all fitted preprocessing use the training partition only.
