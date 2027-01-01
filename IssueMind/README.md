# IssueMind — Complete
**Local JSON-based duplicate issue retrieval and triage.**

Original educational project: JIT ACM Student Chapter · 15 Days Dev Challenge 2026. This version adds an offline advanced retrieval/reranking pipeline and a complete executable notebook. No new user interface has been added; the existing Streamlit interface is retained only as a legacy optional workflow.

## Quick start (Python 3.10+; 3.11 recommended)

From this folder:

```bash
python -m pip install -r requirements.txt
python train_advanced.py
python main.py --input examples/request.json --output reports/prediction.json
python -m unittest discover -s tests -v
```

Prediction prints JSON to stdout and optionally writes it to a file. Training writes `models/issuemind.joblib` and `reports/model_metrics.json`. Generate the model locally, using the same scikit-learn version for loading. Do not load joblib files from untrusted sources. To train on first use, pass `--train-if-missing`. No weights, external token, GPU, or API request are needed for default training or prediction.

## Notebook

Open `notebooks/IssueMind_Complete.ipynb` in Jupyter:

```bash
python -m jupyter notebook
```

The complete notebook can run from the project folder or independently using an embedded copy of the advanced source and original synthetic data. It compares methods, reports results, runs single and batch JSON requests, and includes an import demonstration. Restart the kernel before running all cells. The original teaching notebook remains intact.

## Features

| Feature | Implementation |
|---|---|
| Word and character TF-IDF | Word bigrams, identifiers, character n-grams and cosine retrieval |
| BM25 | Term-frequency and inverse-document-frequency relevance normalized to a bounded score |
| Hybrid retrieval | Weighted lexical feature blend |
| Pairwise reranking | Logistic regression trained on annotated positive and negative candidate pairs |
| Category-aware reranking | Text-derived predicted category similarity and lexical features; category model cross-fitted by repository on training records |
| Model selection | Repository-disjoint train/validation/test, select by Recall@5 then MRR; threshold selected only on validation |
| Evaluation | Recall@5, MRR, MAP, hit rate, NDCG@5, precision, recall, F1, average precision and confusion matrix |
| Duplicate review | Ranked candidate scores, threshold, related-candidate flags and self exclusion; no automatic merges or closure |
| Explanation | Shared terms, error indicators and numerical pair features; no invented root causes |
| Metadata filters | Repository, open/closed/unknown status, optional category metadata; no metadata labels used as score inputs |
| Issue triage | Text-based category rankings, low-evidence review status and explicit impact flags |
| Issue parsing | Error/version indicators, reproduction and expected/actual text patterns |
| Issue drafts | Preserve provided text; mark missing structured fields without inventing steps |
| Batch analysis | Up to 100 issue requests, per-request errors isolated |
| Local GitHub exports | Convert authorized local GitHub issues JSON to search corpus; skip pull requests, do not invent training labels |
| Custom training | Supplied fully annotated issue/pair CSV; repository-level holdout |
| Optional semantic search | Independent local SentenceTransformer checkpoint search; no auto-download, no decision threshold |
| JSON CLI | Strict finite JSON, output files, model persistence, original baseline and automated tests |

## Results from the bundled dataset

Evaluation uses 500 **synthetic** issue reports across ten fictional repositories and 600 annotated pairs, with 100 duplicate groups. The improved benchmark uses six repositories for training, two for validation and two for final holdout. The current query is excluded from the candidate vocabulary and all other issues in its split (including other query-like reports) are candidates. Category probabilities for training pair features are cross-fitted, so the category predictor that scores a training repository did not fit its records. Ground-truth category and group fields do not enter retrieval features at inference.

| Method | Holdout Recall@5 | Pair F1 (all candidates) |
|---|---:|---:|
| Word TF-IDF | 33.33% | 38.38% |
| Character TF-IDF | 33.33% | 30.93% |
| BM25 | 33.33% | 32.65% |
| Fixed hybrid | 0.00% | 3.80% |
| Supervised lexical | 33.33% | 33.06% |
| Category-aware reranking (selected) | 100.00% | 68.66% |

Selected model: 20 holdout queries, 1,980 possible candidate pairs, 60 annotated positive pairs; MRR 0.70, mean average precision 0.6833, pair precision 62.16%, pair recall 76.67% at the validation-selected threshold. Category prediction obtained 100% accuracy on 100 holdout synthetic reports. These are actual run measurements in the included example metrics file, not field accuracy. Recall@5 refers to the fraction of relevant group peers found in the first five results, **not** duplicate decision accuracy. With a threshold, some relevant results remain below threshold. Reused templates across repositories make the classification task easier than true production text; no genuine GitHub reports have been labeled or used for evaluation. The original baseline's full-pool Recall@5 is 34%; the stricter new protocol is different and should not be compared directly to that historical result.

## JSON usage

```json
{
  "title": "Save button hidden behind the toolbar",
  "description": "The invoice editor menu covers the Save button.",
  "repository": "demo/invoice-editor",
  "top_k": 5
}
```

A repository defaults to same-repository-only search; set `same_repository_only: false` to search globally. An existing issue ID can be specified instead of supplying text; it is excluded from candidates and vocabulary fitting. `filters` can restrict repository, status or category. `method` overrides the validation-selected model. Threshold defaults to the method's validation cutoff; overriding does not change the stored artifact. Below-threshold candidates remain labeled related_review, not duplicates. No-match status does not certify novelty.

See `examples/README.md` for request fields and example outputs. Use `--input examples/batch_request.json` for batch requests.

## Use your own issues

Use an authorized, locally obtained issue export (no GitHub request performed by IssueMind):

```bash
python import_issues.py --input examples/github_export.example.json --repository example/project --output reports/imported.json
python main.py --corpus reports/imported.json --input examples/request.json
```

The shipped export is fictional and demonstrates the schema. To search your own export, adjust the request repository and text to match it. Imported records have blank category and duplicate annotations; they can be searched but are not automatic training labels. The synthetic model's thresholds and category classifier may not generalize to a new corpus. To train on human-reviewed data, create `issues.csv` and `duplicate_pairs.csv` per the [data guide](data/README.md), and run `python train_advanced.py --data-dir PATH --artifact models/custom.joblib --metrics reports/custom_metrics.json`. For prediction pass the matching `--corpus` and `--artifact`. Require independent review and validation before use at scale. This is an in-memory research implementation (training compares each query with every candidate); use bounded local datasets, not millions of issues.

## Optional models / legacy UI

- Optional local MiniLM or another compatible SentenceTransformer directory: install `requirements-optional.txt`, then `python main.py --semantic-model /path/to/trusted/local/checkpoint`. Its independent ranking is experimental and was not evaluated here because there is no checkpoint installed. No model download is initiated by the advanced service.
- Legacy Streamlit package, code, assets and configuration are preserved, not required or changed. If desired install `requirements-legacy-ui.txt` and use `python -m streamlit run app.py`; legacy MiniLM may download weights on first use. Original offline evaluation: `python legacy_main.py`.

## Project structure

```text
IssueMind/
  main.py                       JSON analyzer
  train_advanced.py             model training and evaluation
  import_issues.py              local GitHub issue export import
  src/advanced/                 data, retrieval, training and service modules
  src/                          original baseline modules
  notebooks/                    complete and original notebooks
  examples/                     JSON requests, predictions, metrics and import samples
  data/raw/                     unchanged synthetic issue and pair datasets
  data/README.md                schema and limitations
  tests/                        original regression assertions + advanced tests
  models/                       local artifacts, generated on training
  reports/                      generated metrics and JSON predictions
  app.py, assets/, .streamlit/  original optional UI (unchanged)
  legacy_main.py                original baseline CLI
  docs/README_Baseline.md       original documentation
```

## Responsible use

Model scores are method-specific, not calibrated probabilities. The benchmark is synthetic and no production reliability is established. Automated triage and priority flags are suggestions, and duplicate decisions require maintainer review. Use only issue exports you are authorized to access. Keep private bodies and secrets out of shared output; issue drafts include the provided text. Local file paths, exports and model artifacts should be reviewed before sharing. Original attribution and contribution guidance remain in CONTRIBUTING.md and the archived README.

## Verification of this package

24 automated tests passed (15 new tests plus the 9 original assertions, converted into unittest test cases). All seven notebook code cells were executed successfully in an isolated directory using the embedded offline snapshot; the notebook's ten smoke checks passed. The runtime used Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 and joblib 1.5.3. The optional semantic checkpoint and the legacy UI were not exercised. Train model artifacts locally; the ZIP does not ship pickle/joblib files.
