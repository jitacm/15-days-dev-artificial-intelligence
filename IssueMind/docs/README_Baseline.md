![IssueMind banner](../assets/images/banner.jpg)

# IssueMind · Duplicate issue retrieval

**Discover similar issues before they become duplicates.**

Artificial Intelligence / Natural language processing · JIT ACM Student Chapter · 15 Days Dev Challenge 2026  
25 December 2026 – 8 January 2027

[Overview](#overview) · [Setup](#setup) · [Usage](#usage) · [Algorithm](#algorithm) · [Architecture](#architecture) · [Inputs](#inputs) · [Evaluation](#evaluation) · [Notebook](#notebook) · [Testing](#testing) · [Troubleshooting](#troubleshooting) · [Contributing](#contributing) · [References](#references)

## Overview

How can maintainers find reports of the same symptom when wording differs? Compare lexical and semantic retrieval, inspect false matches and choose an operating threshold.

This local lab is designed for engineering students studying natural language processing. The goal is to trace one input from its original representation to an interpretable result and reproduce the experiment on a laptop.

## Setup

Use a modern 64-bit CPU and Python 3.11. As a planning estimate allow 8–16 GB of system RAM. This is a working allowance, not a measured minimum. No GPU or API key is required. Internet access is needed for the initial package installation. Weight caching and PyTorch can take several GB. TF-IDF needs no model download.

Fork [jitacm/15-days-dev-artificial-intelligence](https://github.com/jitacm/15-days-dev-artificial-intelligence). Replace YOUR-USERNAME with your GitHub account. From a fork use the following commands. If using the ZIP, extract it and start at the final cd line from the folder containing the five projects.

```sh
git clone https://github.com/YOUR-USERNAME/15-days-dev-artificial-intelligence.git
cd 15-days-dev-artificial-intelligence
cd IssueMind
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

For CPU-only Linux or Windows machines, installing the CPU wheel first can save disk space. Run `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu` in the activated environment. On macOS use the ordinary requirements command.


```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Usage

**Workspace** · Overview → Analyze Issue → Issue Explorer → Model Evaluation → About

Select TF-IDF in the sidebar. Open Analyze Issue and enter ‘invoice editor toolbar covers save’. Start at 0.20. Expand ranked cards, then compare repository and category in Issue Explorer. In Model Evaluation compare the thresholded pairs to Recall@5. Clear resets both input fields.

## Algorithm

Cosine similarity is $x·y/(‖x‖‖y‖)$. For vectors (1,0) and (1,1) the score is 0.707. TF-IDF weights rare words and adjacent pairs. MiniLM embeds entire reports using pretrained weights.

### Initialization and training

TF-IDF learns unigram and bigram vocabulary on demand. The optional all-MiniLM-L6-v2 encoder runs on CPU. Its first use fetches Hugging Face weights into the user hub cache, normally ~/.cache/huggingface/hub. Repeated queries reuse an in-memory index keyed by corpus and method. No training command is needed. A failed download produces an error. Select TF-IDF explicitly for offline operation.

## Architecture

The app starts from app.py. The sidebar selects a view on each rerun. Streamlit retains widget or run state in the current session and caches reusable data or models. Restart after editing source data.

```mermaid
flowchart TD
    A0["Query"] --> A1["Normalize"]
    A1["Normalize"] --> A2["Vectorize"]
    A2["Vectorize"] --> A3["Cosine ranking"]
    A3["Cosine ranking"] --> A4["Review"]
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
|sentence-transformers==3.4.1|CPU sentence encoder|
|transformers==4.49.0|Model and tokenizer compatibility|

### Directory and file guide

All paths are relative to IssueMind/. The table lists the shipped files.

|Path|Responsibility|
|---|---|
|.gitignore|Excludes transient environments, logs and run outputs|
|.streamlit/config.toml|Application and sidebar colors|
|CONTRIBUTING.md|Development and review conventions|
|README.md|Usage or input reference|
|app.py|Launch the IssueMind Streamlit interface from the project directory.|
|assets/icons/favicon.png|Window or tab icon|
|assets/images/banner.jpg|Documentation panorama|
|assets/images/empty.jpg|Contextual illustration|
|assets/images/hero.jpg|Introductory artwork|
|assets/logo.svg|Local vector brand mark|
|assets/style.css|Typography, interaction states and spacing|
|data/README.md|Usage or input reference|
|data/raw/duplicate_pairs.csv|Input table for duplicate pairs|
|data/raw/issues.csv|Input table for issues|
|generate_data.py|Construct reproducible reports from product workflows and observed symptoms.|
|main.py|Evaluate the offline baseline.|
|notebooks/IssueMind.ipynb|Executable teaching experiment|
|requirements.txt|Runtime, notebook and testing dependencies|
|src/__init__.py|Discover similar issues before they become duplicates.|
|src/data_loader.py|Validate issue identifiers and directed pairs.|
|src/embeddings.py|Keep the two vector spaces explicit and cache repeated corpus transforms.|
|src/evaluation.py|Hold all query records out of vocabulary fitting and retrieval.|
|src/preprocessing.py|Use only visible issue text.|
|src/similarity.py|Rank candidates without using labels or IDs as features.|
|src/visualization.py|Render workspace controls, result summaries and contextual guidance.|
|tests/test_preprocessing.py|Checks case, missing, schema|
|tests/test_similarity.py|Checks rank, threshold, self, empty, shape, split|

## Inputs

Original synthetic reports for this exercise, generated with deterministic product and symptom combinations. No personal or GitHub account data was collected. No separate third-party data licence applies. Run `python generate_data.py` to overwrite both supplied tables.

**raw/issues.csv** has 500 rows and eight fields. Each product has ten failure scenarios. Four accounts of each defect share a group, while a fifth describes a different problem. The same report structures recur across products.

|Field|Meaning|
|---|---|
|issue_id|Integer primary key starting at 1|
|repository|Fictional demo namespace and product slug|
|title|Short text summary|
|description|Narrative, reproduction steps or question|
|category|One of ten symptom families|
|status|Open or closed, for display|
|created_at|Synthetic ISO date|
|duplicate_group|String class shared by duplicates, blank for 100 singletons|

**raw/duplicate_pairs.csv** contains 600 directed examples. Integer issue_a is a held-out query, integer issue_b identifies a candidate and is_duplicate is a binary target. Example `4,1,1` pairs two invoice reports, while `4,5,0` is a different symptom. No group, date, ID or target enters the features. The balanced pair sample does not represent real duplicate prevalence. Normalize case, extract word tokens and use the joined title and body. Evaluation fits IDF on 400 candidates. Interactive search indexes all 500 records.

See the [standalone input reference](../data/README.md). Generated illustrations in assets are decorative and excluded from all learning and evaluation.

## Evaluation

Run from the activated project directory after setup.

```sh
python main.py
```

Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R). Zero denominators return zero. Matrix rows are ground truth and columns are predictions.

At 0.20 the TF-IDF run found 257 true positives, 189 false positives and 43 false negatives. Recall@5 was 0.340. The semantic run at 0.50 returned Recall@5 of 0.443. Ranking recall averages relevant peers found in five results divided by all relevant peers for each query.

## Notebook

Run `python -m jupyter notebook` in the activated environment. Open [the experiment](../notebooks/IssueMind.ipynb), select the environment's Python kernel, restart and run the cells in order. The first cell resolves imports from the project root or notebooks folder. Figures are calculated at runtime.

Hold out every issue_a before fitting vocabulary. Candidate text uses title and description only. Compare precision and recall as the threshold rises. Recall@5 counts the fraction of group peers retrieved before thresholding.

## Testing

Run `python -m pytest` from IssueMind/. These automated checks use local inputs. The manual checklist below describes expected behavior. Restore defaults between independent cases.

|ID|Check|Input or action|Expected observation|
|---|---|---|---|
|T01|Open overview|Default|500 reports and 100 groups|
|T02|Normalize|INVOICE!!!|Case and punctuation normalized|
|T03|Validate|Blank query|Enter words message|
|T04|Search|invoice editor toolbar covers save|Ranked matches|
|T05|Inspect|Expand first card|Body visible|
|T06|Filter|Threshold 1 with unrelated terms|No matches|
|T07|Clear|Click Clear|Inputs empty|
|T08|Browse|Accessibility|Only category shown|
|T09|Find|Nonexistent token|Empty state|
|T10|Evaluate|TF-IDF at 0.2|600 labeled pairs|
|T11|Switch|MiniLM online|Model loads explicitly|
|T12|Compare|Change cutoff|Ranking recall stays constant|

## Troubleshooting

- Check `python --version` and `python -m pip --version` in the active shell. For missing packages reinstall with the requirements command. Use a fresh local environment if dependencies conflict.
- Launch from the folder containing this README. Preserve file names, case and relative paths. After data errors recover the original files from a clean copy.
- Close other notebooks if memory is tight. Restart the process to clear in-memory state. Load only trusted local artifacts.
- If MiniLM cannot reach the hub, check internet access and cache permissions or select TF-IDF. For no matches check the cutoff and query terms.

## Responsible use

Synthetic phrasing and recurring product names bias retrieval. A strong lexical match can refer to another defect. Always inspect the symptom. Use non-sensitive examples. Remove identifying details from shared outputs, notebook cells and screenshots. Results describe only the configured experiment.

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

[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) · [Python 3.11](https://docs.python.org/3.11/) · [Jupyter](https://jupyter.org/)

### Acknowledgements

Thanks to the JIT ACM Student Chapter, the maintainers of the libraries listed above and the authors of the included synthetic examples.
