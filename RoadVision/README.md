![RoadVision banner](assets/images/banner.jpg)

# RoadVision — Traffic Sign Classification

JIT ACM Student Chapter · 15 Days Dev Challenge 2026

Real scikit-learn training, cyclic learning, held-out testing, reproducible image analysis and an interactive Streamlit lab. This is a **12-class cropped GTSRB sign classifier**, not a sign detector or autonomous driving system.

## Quick start

Use 64-bit Python 3.11 or 3.12. From the extracted RoadVision folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On macOS/Linux activate with `source .venv/bin/activate`. The delivered trained pipelines and reports work without downloading the dataset. Only load trusted joblib files produced by this project. scikit-learn is pinned to the version used for serialized models.

## Train the models yourself

```sh
python prepare_data.py
python train.py --epochs 24 --trees 100
python main.py
python -m pytest -q
python -m notebook
```

Open `notebooks/RoadVision.ipynb` for an interactive experiment. Set `RETRAIN = True` in the notebook to fit fresh models into its separate notebook_run directory. The Streamlit Training page also supports retraining in the main model/report directories. A new run overwrites generated outputs; keep a copy if you want to compare experiments. CLI defaults match the delivered run.

The raw official dataset downloads about 349 MiB and creates a roughly 52 MiB cache. Allow several GB for dependencies and working files. Offline users may place the three unmodified official ZIP archives in `data/raw/`. Raw images and the prepared image cache are intentionally excluded from the delivered ZIP; official sources are documented in data/README.md. The included split manifest and prediction files identify every original input.

## Experimental design

- Target: one of 12 original GTSRB class IDs, mapped explicitly to consecutive indices.
- Inputs: full sign crop resized with Pillow BOX to 32 × 32 RGB. Pixel bytes are scaled to [0,1].
- Features: 324 overlapping, L2-Hys-normalized gradient orientation descriptors plus 192 spatial mean RGB features (516 total). This captures shape, orientation, color and spatial pattern.
- Split: 13,740 train, 3,390 validation, 5,610 official test images. Class-specific physical training tracks never cross train and validation. The official test is a separate published split.
- Scaling: StandardScaler fitted only on train; Extra Trees and prior baseline do not need scaling.
- Model/checkpoint choice: highest validation macro F1. The official test is not used to choose a model or stop an epoch. All frozen candidates are evaluated on the same test for comparison.
- Seed: 42. Class imbalance is visible in reports; Extra Trees uses balanced class weights.

| Estimator | Purpose |
|---|---|
| Dummy prior | No-skill baseline; records the class prior |
| Logistic regression | Regularized linear probabilistic multiclass model |
| Extra Trees | Nonlinear randomized decision-tree ensemble |
| Cyclic SGD | Log-loss linear classifier trained incrementally with a triangular learning rate, low 0.0005 / high 0.005, half-cycle 4 epochs |
| MLP | Two hidden layers (128, 64), Adam optimizer and incremental epochs |

Cyclic SGD and MLP record training/validation accuracy, macro F1 and log loss each epoch. The best validation checkpoint is retained. Other estimators are fit once; they do not have invented epoch curves. The cyclical learning rate applies to SGD only.

## Actual evaluation and relationship to inputs

Open `reports/RoadVision_Report.html` from within the extracted project (keep its charts folder beside it). It shows the measured model comparison, train-vs-validation/test behavior, class distributions, train-only brightness/contrast/color relationships and PCA, learning curves, confusion matrices and ROC/precision–recall curves.

- Accuracy, macro precision/recall/F1, weighted F1, balanced accuracy, MCC, multiclass macro/weighted/micro one-vs-rest ROC AUC, macro average precision and log loss.
- Per-class support, precision, recall, F1, one-vs-rest ROC AUC and average precision.
- Confusion matrices are actual rows and predicted columns; normalized rows show recall and confusions.
- ROC and PR use per-class probabilities, not hard predictions. Macro averaging weights every class equally, important for rare signs.
- Prediction CSV files list real image IDs, ground truth, predicted class, success flag and all 12 probabilities.
- The selected model is determined by validation; its top confusions and high-confidence errors are exported. Test metrics are not a guarantee of external generalization.
- Descriptive feature relationships and PCA use training observations only. They are not causal claims or model feature-importance estimates.

## Project files

| Path | Role |
|---|---|
| prepare_data.py | Official download, image decoding, deterministic track-aware split, validated cache |
| src/data_loader.py | Labels, split integrity, dataset hash |
| src/preprocessing.py | Shared image decoding/resizing/scaling |
| src/features.py | sklearn-compatible gradient and RGB descriptor transformer |
| train.py | Real fitting, cyclic schedule, validation selection, test evaluation, artifact saving |
| src/evaluation.py | Metrics, probability alignment, confusion matrices and ROC/PR |
| src/reporting.py | Aggregated charts and HTML report |
| src/prediction.py | Restore trusted sklearn pipeline and infer scores |
| app.py | Streamlit exploration, prediction, training and evaluation |
| main.py | Print saved actual test metrics |
| models/*.joblib | Fitted complete pipelines; best_model.joblib is selected using validation |
| reports/ | Real evaluation JSON, CSV, learning histories, model comparison, split manifest, graphs and HTML |
| notebooks/RoadVision.ipynb | Executable analysis, training and testing notebook |
| tests/ | Preprocessing, feature, leakage, metric, mapping and model artifact checks |

Original supplied CNN weights and history are preserved in models/legacy/ with architecture source src/cnn_model.py. They are not used or included in the new measured comparison; TensorFlow is no longer required.

## Limitations

The trained system recognizes only these 12 sign categories from a tightly cropped image. The test set is one particular benchmark; rare classes may have weak recall. Scores can be high for unrelated images and are not guaranteed calibrated. Never use for real driving decisions.

See [data guide](data/README.md) for attribution and input format. See [CONTRIBUTING](CONTRIBUTING.md) for project development.

### Included measured run

| Model | Validation macro F1 | Official test accuracy | Test macro F1 | Test macro ROC AUC |
|---|---:|---:|---:|---:|
| Prior baseline | 0.0195 | 13.37% | 0.0197 | 0.5000 |
| Logistic regression | 0.9207 | 88.81% | 0.8274 | 0.9890 |
| Extra Trees | 0.8217 | 84.37% | 0.7811 | 0.9796 |
| **Cyclic SGD** | **0.9331** | **90.12%** | **0.8409** | 0.9860 |
| MLP | 0.9119 | 87.91% | 0.8237 | 0.9881 |

Cyclic SGD was selected at epoch 22 of 24 based on validation macro F1. It classified 5,056 of 5,610 official test images correctly, but recalled only 18/60 (30%) of the 20 km/h class and 27/60 (45%) of pedestrians. This illustrates why both per-class and aggregate metrics are included; the model is not production-ready.

Verification: 17 automated tests passed with the official data cache present, including stored probability reproducibility. All six Streamlit pages passed AppTest smoke checks. Every notebook code cell executed successfully in-process with IPython (a separate Jupyter kernel could not start in the restricted build environment). Notebook outputs are real measured results.
