# Working on RoadVision

JIT ACM Student Chapter · 15 Days Dev Challenge 2026

## Understand the application

Compare scikit-learn classifiers for cropped traffic signs using shape and color descriptors, track-aware splits and official test metrics.

Read the [technical guide](README.md) and [input contract](data/README.md). Trace a real example from input to output. The main flow is Official tracks → RGB tensors → descriptors → scikit-learn fitting → validation selection → official test predictions. Keep presentation separate from decisions in src.

## Development environment and fork

Fork [jitacm/15-days-dev-artificial-intelligence](https://github.com/jitacm/15-days-dev-artificial-intelligence). Replace YOUR-USERNAME with your GitHub account. From a fork use the following commands. If using the ZIP, extract it and start at the final cd line from the folder containing the five projects.

```sh
git clone https://github.com/YOUR-USERNAME/15-days-dev-artificial-intelligence.git
cd 15-days-dev-artificial-intelligence
cd RoadVision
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


The following full experiment downloads the images and replaces the generated models and reports. To use the shipped run without retraining, skip both python prepare_data.py and python train.py.

```sh
python -m pip install -r requirements.txt
python prepare_data.py
python train.py
python -m streamlit run app.py
```

## Branch, commits and submission

Search open and closed issues and pull requests for related work first. When reporting an issue, give the environment, reproducible input, observed behavior, expected behavior and a minimal reproduction. Link related discussions. Avoid duplicate reports or pull requests.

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

Use concise, imperative commit subjects. Keep related edits together. Avoid formatting churn, unrelated modifications and artificial splitting.

## Code conventions

Follow PEP 8 with four-space indentation, snake_case functions and variables, PascalCase classes and UPPER_CASE constants. Name inputs by meaning and units. Add useful type hints at module boundaries. Document shapes, preconditions, return values and side effects in docstrings. Use pathlib and project-relative paths. Validate malformed inputs at the boundary.

## Reproducibility and data handling

Run python prepare_data.py first. Class tracks stay together in validation. Use byte RGB frames scaled by 255. The notebook can train into its own notebook_run directory, keeping the application weights untouched. Compare per-class errors against support.

Preserve original data, attribution, sample order and split boundaries. Keep private records and credentials outside the repository. Record seeds, parameter values, dependency versions and exact commands. Prevent evaluation leakage by keeping ground truth, test statistics and validation-only information outside the learning inputs. Compare results under the same configuration and report unfavorable results as well. Avoid committing local caches or unsolicited model binaries.

## Notebook and application checks

Run `python -m jupyter notebook`, open notebooks/RoadVision.ipynb and restart the kernel before running all cells in order. Keep explanations close to computations and remove personal paths or stale outputs. For application tests repeat the README workflow and relevant edge cases. Run `python -m pytest` from this directory. Document any skipped verification and its cause.

## Pull request description template

- **Context** — State the observed problem, relevant issue and why it matters.
- **Behavior** — Explain the implementation and any algorithmic trade-offs in your own words.
- **Evidence** — Give the test command, environment, seed, inputs and observed results. Include before and after screenshots for visual changes, with personal information removed.
- **Impact** — Describe effects on reproducibility, input compatibility and known limitations.

## Review, AI assistance and conduct

Submit original, meaningful work that you can explain. Keep AI assistance limited, verify generated code independently and disclose material assistance. Never send private records to an external assistant. Respond respectfully to review questions, describe the revisions and rerun affected checks. Keep discussion specific to the code and welcome contributors of every experience level.
