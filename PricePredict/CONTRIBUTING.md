# Contributing to PricePredict

JIT ACM Student Chapter · 15 Days Dev Challenge 2026. See [README](README.md), [data guide](data/DATASET.md), and [notebook](notebooks/PricePredict.ipynb).

Use Python 3.11 or 3.12; create a virtual environment and install requirements. Run the CLI, Streamlit app and tests as described in the README. Use focused branches and pull requests; preserve source attribution and explain changes with verifiable evidence.

## Experiment integrity

- Preserve the original CSV and source units. Never infer currency, area unit, property location or market date.
- Keep price out of all input features, including derived ones. Exact predictor groups must stay in one split.
- Fit transforms and models on train only; tune/select on validation. Never choose a model using test performance.
- Report continuous regression MAE/RMSE/R² alongside residual diagnostics; confusion matrix/ROC AUC belong only to the separate probability-based band classification task.
- Record seeds, settings, data fingerprint and measured output changes. Do not fabricate training history.
- Add tests covering malformed inputs, group leakage, class boundaries, target leakage and saved-model reproduction.

## Verification

```sh
python train.py
python main.py
python -m pytest -q
python -m streamlit run app.py
```

Notebook retraining writes into notebook_run/ so it does not overwrite the application run. Review differences in reports and metrics; retain unfavorable results and relevant qualifications. Avoid committing unnecessary environment files, caches or unrelated outputs.

Future work may include group cross-validation on development-only rows, robust quantile prediction intervals, external independently collected test data (with source permissions), and calibrated price-band probabilities.
