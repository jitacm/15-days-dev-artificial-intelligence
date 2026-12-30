![AnomalyWatch banner](assets/images/banner.jpg)

# AnomalyWatch · Unusual operating conditions

**Understand unusual machine behavior through data.**

Artificial Intelligence / Unsupervised learning · JIT ACM Student Chapter · 15 Days Dev Challenge 2026  
25 December 2026 – 8 January 2027

[Overview](#overview) · [Setup](#setup) · [Usage](#usage) · [Algorithm](#algorithm) · [Architecture](#architecture) · [Inputs](#inputs) · [Evaluation](#evaluation) · [Notebook](#notebook) · [Testing](#testing) · [Troubleshooting](#troubleshooting) · [Contributing](#contributing) · [References](#references)

## Overview

Which sensor combinations separate quickly under random partitioning? Learn without failure labels and measure how often outlier alerts coincide with failures.

This local lab is designed for engineering students studying unsupervised learning. The goal is to trace one input from its original representation to an interpretable result and reproduce the experiment on a laptop.

## Setup

Use a modern 64-bit CPU and Python 3.11. As a planning estimate allow 4–8 GB of system RAM. This is a working allowance, not a measured minimum. No GPU or API key is required. Internet access is needed for the initial package installation. The 10,000-row dataset is included. The forest stays in memory.

Fork [jitacm/15-days-dev-artificial-intelligence](https://github.com/jitacm/15-days-dev-artificial-intelligence). Replace YOUR-USERNAME with your GitHub account. From a fork use the following commands. If using the ZIP, extract it and start at the final cd line from the folder containing the five projects.

```sh
git clone https://github.com/YOUR-USERNAME/15-days-dev-artificial-intelligence.git
cd 15-days-dev-artificial-intelligence
cd AnomalyWatch
```

Use a separate Python 3.11 environment in this directory. Check that python resolves to 3.11 before creating it.

```sh
python -m venv .venv
```

|Shell|Activation|
|---|---|
|Windows PowerShell|`.venv\Scripts\Activate.ps1`|
|Windows Command Prompt|`.venv\Scripts\activate.bat`|
|macOS or Linux|`source .venv/bin/activate`|




```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Usage

**Workspace** · Overview → Sensor Explorer → Anomaly Detection → Machine Inspection → Model Evaluation → About

Inspect Torque in Sensor Explorer and compare its histogram with the correlation matrix. In Anomaly Detection set 0.04, train, and expand an alert by UDI. In Machine Inspection submit 300 K, 310 K, 1500 rpm, 40 Nm and 60 min. Compare the margin with zero and inspect Model Evaluation.

The Review queue in Anomaly Detection lists the most unusual held-out readings first. Enter how many you can check and download the list as CSV. It names the sensor furthest from its training median and leaves out the failure labels.

## Algorithm

Isolation Forest isolates sparse points in fewer random splits. The original anomaly score is $2^{-E(h)/c(n)}$ where c normalizes expected path length. A ratio of one yields 0.5. We negate scikit-learn’s decision function so positive values cross its fitted threshold.

### Initialization and training

A training-only median imputer and standard scaler feed 100 isolation trees with seed 42. The initial contamination of 0.04 calibrates a training quantile. It does not fix the held-out alert fraction. Cached models live in process memory. Changing the rate refits the pipeline and changes the cutoff.

## Architecture

The app starts from app.py. The sidebar selects a view on each rerun. Streamlit retains widget or run state in the current session and caches reusable data or models. Restart after editing source data.

```mermaid
flowchart TD
    A0["Raw sequence"] --> A1["Training sensors"]
    A1["Training sensors"] --> A2["Isolation forest"]
    A2["Isolation forest"] --> A3["Held out margins"]
    A3["Held out margins"] --> A4["Failure comparison"]
```

### Dependencies

|Package and compatible versions|Role|
|---|---|
|numpy>=1.26,<2.2|Numerical arrays and reproducible computations|
|matplotlib>=3.8,<4|Notebook figures|
|pytest>=8,<10|Automated checks|
|notebook>=7,<8|Interactive experiments|
|streamlit>=1.52,<2|Local web interface and session state|
|pandas>=2.2,<3|Tabular inputs and analysis|
|pillow>=10|Local image loading|
|plotly>=5.24,<7|Interactive plots|
|scikit-learn>=1.5,<1.9|Statistical estimators or evaluation metrics|
|seaborn>=0.13|Statistical heatmaps|

### Directory and file guide

All paths are relative to AnomalyWatch/. The table lists the shipped files.

|Path|Responsibility|
|---|---|
|.gitignore|Excludes transient environments, logs and run outputs|
|.streamlit/config.toml|Application and sidebar colors|
|CONTRIBUTING.md|Development and review conventions|
|README.md|Usage or input reference|
|app.py|Launch the AnomalyWatch Streamlit interface from the project directory.|
|assets/icons/favicon.png|Window or tab icon|
|assets/images/banner.jpg|Documentation panorama|
|assets/images/empty.jpg|Contextual illustration|
|assets/images/hero.jpg|Introductory artwork|
|assets/logo.svg|Local vector brand mark|
|assets/style.css|Typography, interaction states and spacing|
|data/README.md|Usage or input reference|
|data/raw/ai4i2020.csv|Input table for ai4i2020|
|main.py|Run the sequence holdout experiment.|
|notebooks/AnomalyWatch.ipynb|Executable teaching experiment|
|requirements.txt|Runtime, notebook and testing dependencies|
|src/__init__.py|Understand unusual machine behavior through data.|
|src/anomaly_detector.py|Learn a reference distribution using sensor inputs alone.|
|src/data_loader.py|Check raw UCI records without changing the source file.|
|src/evaluation.py|Compare outliers with a separate failure proxy.|
|src/prediction.py|Positive signed scores indicate observations beyond the fitted cutoff.|
|src/preprocessing.py|Hold back the last fifth of the original sequence.|
|src/review.py|Rank readings for manual checks and compare queue lengths with failures.|
|src/visualization.py|Render workspace controls, result summaries and contextual guidance.|
|tests/test_data_loader.py|Checks schema, numeric, labels, holdout|
|tests/test_model.py|Checks impute, model, shape, value, input, failure modes|
|tests/test_review.py|Checks deviations, queue order, hidden labels, invalid input, queue lengths|

## Inputs

[AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C), UCI Machine Learning Repository (2020), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original synthetic CSV is redistributed unchanged in raw/ai4i2020.csv. See also S. Matzka, *Explainable Artificial Intelligence for Predictive Maintenance Applications* (2020).

10,000 rows × 14 fields. The first row is `1,M14860,M,298.1,308.6,1551,42.8,0,0,0,0,0,0,0`.

|Column|Type and interpretation|
|---|---|
|UDI|Integer row identifier|
|Product ID|String product identifier|
|Type|Quality tier L, M or H|
|Air temperature [K]|Float ambient Kelvin|
|Process temperature [K]|Float process Kelvin|
|Rotational speed [rpm]|Integer revolutions per minute|
|Torque [Nm]|Float newton-metres|
|Tool wear [min]|Integer elapsed tool use in minutes|
|Machine failure|Binary evaluation target|
|TWF|Binary tool wear failure|
|HDF|Binary heat dissipation failure|
|PWF|Binary power failure|
|OSF|Binary overstrain failure|
|RNF|Binary random failure|

Only the five physical measurements enter the model. Preserve row order. Train on rows 1–8,000 and transform 8,001–10,000 using training medians and training standardization. Failure modes are excluded from both fitting and threshold selection. The sequence models simulated conditions rather than a live plant.

See the [standalone input reference](data/README.md). Generated illustrations in assets are decorative and excluded from all learning and evaluation.

## Evaluation

Run from the activated project directory after setup.

```sh
python main.py
```

Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R). Zero denominators return zero. Matrix rows are ground truth and columns are predictions.

The default holdout produced 29 alerts, 4 true positives and 35 missed failures across 2,000 readings. F1 was 0.118. Average precision was 0.157 and sums precision weighted by the change in recall as the threshold varies.

Model Evaluation also lists recall for each failure mode. A mode with no held-out failures shows None, because recall is undefined there. One failure can have several modes or none, so the rows need not add up to 39.

|Mode|Failures|Alerted|Missed|Recall|
|---|---|---|---|---|
|TWF|10|1|9|0.100|
|HDF|0|0|0|None|
|PWF|10|1|9|0.100|
|OSF|21|2|19|0.095|
|RNF|0|0|0|None|

### Queue length

An alert count of 29 is one place to stop in a ranked list. Model Evaluation compares other lengths. Lift is precision divided by the share of failures in all held-out rows, so 1 matches checking at random.

|Checks|Failures found|Failures missed|Precision|Recall|Lift|
|---|---|---|---|---|---|
|29|4|35|0.138|0.103|7.07|
|50|10|29|0.200|0.256|10.26|
|100|17|22|0.170|0.436|8.72|
|200|27|12|0.135|0.692|6.92|
|400|35|4|0.087|0.897|4.49|

The first 100 readings include 8 of 10 power failures but 3 of 10 tool wear failures. Contamination moves the cutoff and not the order, so these rows stay the same at any setting. They use the held-out labels, so treat them as a description of this holdout. Choosing a length from them and reporting the same rows as a result would leak the evaluation data.

Deviation = (reading − training median) / (training interquartile range / 1.349). It looks at one sensor at a time. The forest uses combinations, so a high score can have small deviations.

## Notebook

Run `python -m jupyter notebook` in the activated environment. Open [the experiment](notebooks/AnomalyWatch.ipynb), select the environment's Python kernel, restart and run the cells in order. The first cell resolves imports from the project root or notebooks folder. Figures are calculated at runtime.

The first 80% provides medians, scale parameters and training partitions. Reserve the final rows for comparison. Check the number of missed failures alongside average precision.

## Testing

Run `python -m pytest` from AnomalyWatch/. These automated checks use local inputs. The manual checklist below describes expected behavior. Restore defaults between independent cases.

|ID|Check|Input or action|Expected observation|
|---|---|---|---|
|T01|Open|Default|10000 rows|
|T02|Inspect|Air temperature|Kelvin units|
|T03|Explore|Torque|Histogram|
|T04|Summary|All sensors|Five measurements|
|T05|Correlate|Matrix|Five axes per dimension|
|T06|Fit|0.04|29 held-out alerts|
|T07|Compare|0.10|At least as many alerts|
|T08|Review|Choose UDI|Single record|
|T09|Inspect|Median inputs|Signed score|
|T10|Validate|Negative wear|Error|
|T11|Evaluate|Default|2000 comparisons|
|T12|Check|Zero Kelvin|Validation error|
|T13|Evaluate|0.04, failure modes|HDF and RNF recall show None|
|T14|Queue|50 checks|50 ranked rows without failure labels|
|T15|Evaluate|100 checks|17 failures found, 22 missed|

## Troubleshooting

- Check `python --version` and `python -m pip --version` in the active shell. For missing packages reinstall with the requirements command. Use a fresh local environment if dependencies conflict.
- Launch from the folder containing this README. Preserve file names, case and relative paths. After data errors recover the original files from a clean copy.
- Close other notebooks if memory is tight. Restart the process to clear in-memory state. Load only trusted local artifacts.
- If the schema check fails, restore the original UTF-8 CSV including unit suffixes. Keep input temperatures in Kelvin. Check that speed and wear are in the correct fields.

## Responsible use

Synthetic measurements drift over the sequence. Outliers include benign conditions and ordinary readings can accompany failures. These alerts cannot authorize maintenance actions. Use non-sensitive examples. Remove identifying details from shared outputs, notebook cells and screenshots. Results describe only the configured experiment.

## Contributing

Stop the app or open a second activated shell in the project folder. Start a branch before editing. Inspect the staged diff for generated data and secrets.

```sh
git switch -c work/short-description
python -m pytest
git add -p
git diff --cached
git commit -m "Describe the verified behavior change"
git push -u origin HEAD
```

Stage any intended new files explicitly by path. Open a pull request from the pushed branch to the upstream repository. **The pull request is the submission.**

See [CONTRIBUTING.md](CONTRIBUTING.md) for development conventions, evidence and review practices.

## References

[UCI AI4I](https://doi.org/10.24432/C5HS5C) · [Isolation Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html) · [Python 3.11](https://docs.python.org/3.11/) · [Jupyter](https://jupyter.org/)

### Acknowledgements

Thanks to the JIT ACM Student Chapter, the maintainers of the libraries listed above and the benchmark creators credited in Inputs.
