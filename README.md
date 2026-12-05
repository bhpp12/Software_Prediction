# SCP — Software Change Prediction

Trabalho final da disciplina **Engenharia de Sistemas Inteligentes (CK0444)** — Universidade Federal do Ceará, semestre 2026-2.

**Integrantes:** Bruno Henrique Pacheco Prudêncio - 587906, Matheus Alves Cavalcante - 579229, Júlio Cesár de Lira Marinho

---

## 1. About the Project

### The Problem

In a software project, not all files receive the same amount of attention: some are modified every week, while others remain unchanged for years. Knowing **which files are most likely to be modified soon** helps teams prioritize code reviews, strengthen tests in more unstable areas, and plan the workload for the next release.

This project addresses this problem using machine learning. The task is a **binary classification** problem:

> Given a source code file and its change history over the previous 6 months, predict whether it **will be modified within the next 3 months** (an approximation of the "next release").

### The Core Idea

Git repositories store the entire history of changes. From this history, we extract metrics for each file (how many times it was modified, how many lines were added and removed, how many authors contributed, code complexity, etc.). We then "look into the future" within the historical data: if a file was modified during the following period, the sample receives label 1; otherwise, it receives label 0.

This allows the model to learn the relationship between a file's past behavior and its likelihood of changing again.

### The Analyzed Repository

We used **Django** (https://github.com/django/django), a large, actively maintained project with an extensive history, considering only Python files (`.py`).

The extraction covered the period from **January 2, 2020, to November 27, 2026**.

- Commit de referência do clone: _(preencher com `git -C repos/django rev-parse HEAD`)_
- Data do clone: _(preencher)_

---

## 2. Solution Overview

<<<<<<< HEAD
O trabalho segue a estrutura de três módulos pedida na disciplina:

```
Repositório Git ──PyDriller──> data/raw/history.csv
                                      │  limpeza e tratamento
                                      v
                          data/processed/history_clean.csv
                                      │  janelas de tempo (features + rótulo)
                                      v
                          data/processed/dataset.csv
                                      │  experimentos com validação temporal
                                      v
              models/pms_model.joblib + model_card.json + experiments.csv
=======
The project follows a three-module architecture:

```text
Git Repository ──PyDriller──> data/raw/history.csv
>>>>>>> 9a3c808358a5c4a4147f7e87573c9fd998991a3f
                                      │
                                      │ Cleaning and preprocessing
                                      ▼
                           data/processed/history_clean.csv
                                      │
                                      │ Time windows (features + label)
                                      ▼
                           data/processed/dataset.csv
                                      │
                                      │ Experiments with temporal validation
                                      ▼
               models/pms_model.joblib + model_card.json + experiments.csv
                                      │
                                      ▼
                        api/main.py (FastAPI)  <──  demo.py
```

| Module | Purpose | Location |
|---|---|---|
| **1. Data Pipeline** | Extracts Git history, cleans and processes the data, and builds the dataset | `src/data_pipeline/` |
| **2. Model Pipeline** | Compares candidate models, trains the best-performing model, and generates the model artifact | `src/model_pipeline/` |
| **3. Service** | REST API that loads the model artifact and returns predictions | `api/main.py` |

---

## 3. Project Structure

```text
pms/
├── src/
│   ├── config.py                  # Dataset and model parameters
│   ├── data_pipeline/
│   │   ├── extract.py             # Extraction with PyDriller
│   │   ├── clean.py               # Data cleaning and preprocessing
│   │   ├── build_dataset.py       # Time windows, features, and labels
│   │   └── run.py                 # Executes all three stages
│   ├── eda.py                     # Exploratory data analysis (charts and summary)
│   └── model_pipeline/
│       ├── experiment.py          # Candidate models and temporal validation
│       └── run.py                 # Experiments, best model, and artifact
├── api/main.py                    # FastAPI service
├── demo.py                        # Service demonstration
├── tests/test_api.py              # Automated API tests
├── docs/racional_dados.md         # Dataset selection rationale
├── data/ · models/ · reports/     # Generated pipeline outputs
├── repos/                         # Cloned repositories (not version-controlled)
└── requirements.txt
```

---

## 4. How to Run

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

mkdir repos
git clone https://github.com/django/django repos/django   # Full history, without --depth
```

Em `src/config.py`, deixe `CODE_EXT = (".py",)` para analisar só Python.

```bash
# 1) Data pipeline: extraction -> cleaning -> dataset
python -m src.data_pipeline.run --repo repos/django --since 2020-01-01

# Exploratory data analysis (charts in reports/eda/)
python -m src.eda

# 2) Model pipeline: experiments -> best model -> artifact
python -m src.model_pipeline.run

# 3) Service
uvicorn api.main:app --port 8000
```

Extraction is the slowest stage (several minutes), since it calculates the complexity of each file in every commit.

To rerun only the cleaning and dataset-building stages while reusing the extracted data, use `--skip-extract`. The number of cutoff dates can be changed using `--max-splits`.

After retraining the model, **restart `uvicorn`** (press Ctrl + C and start it again), because the API loads the model artifact only when initialized.

---

## 5. Module 1 — Data Pipeline

### 5.1 Extraction

The `extract.py` script traverses the Git history once using **PyDriller** and generates one row for each (commit, modified source file) pair, containing:

- Commit hash, date, and author.
- Change type (addition, modification, deletion, or rename).
- Previous and new file paths.
- Added and removed lines.
- Cyclomatic complexity.
- Number of lines of code (NLOC).
- Number of files in the commit.

Merge commits are ignored to avoid counting the same change twice.

### 5.2 Cleaning and Preprocessing

| Stage | Records |
|---|---:|
| Raw data (5,082 commits containing `.py` files) | 17,717 |
| After duplicate removal | 17,717 |
| After filtering bulk commits (more than 50 files) | 13,873 |
| After removing tests, documentation, examples, vendor, migrations, and build files | **6,191** |

Main decisions:

- **Production code only.** Test, documentation, example, and generated-file directories were excluded because they follow different development patterns.
- **Bulk commits** (reformatting and refactoring affecting dozens of files) do not indicate that a file is inherently likely to change. Their modifications are discarded; only additions, deletions, and renames are retained to track file lifecycles.
- **Renames.** Each file receives a stable identifier that tracks it across renames, preventing its history from being fragmented. Changes made in maintenance branches under previous paths are attributed to the original file.
- **Path normalization** to the `/` separator prevents directory filters from failing on Windows.
- **Null values** in complexity and NLOC (57 cases, involving empty or unanalyzable files) are replaced with 0, and negative values are clipped to 0.

Result: **661 distinct files** in the cleaned history, covering the period from January 2, 2020, to November 27, 2026.

### 5.3 Time Windows and Labels

For each **cutoff date T**:

- **Features:** file metrics within the window `[T − 6 months, T)`.
- **Label:** `changed_next = 1` if the file was modified within `[T, T + 3 months)`, otherwise 0.
- Only files existing at T are included. Files with no changes during the feature window remain in the dataset with zero-valued metrics, since these are precisely the "stable" examples the model needs to distinguish.

A total of **12 cutoff dates** are generated, at three-month intervals, from **November 27, 2023, to August 27, 2026**.

Since the interval between cutoffs (3 months) matches the label window, the future period of one cutoff never overlaps with the next cutoff, preventing information leakage during validation.

Historical data before 2023 is not discarded: it contributes to `age_days` and `days_since_last_change`.

### 5.4 Features

| Feature | Meaning |
|---|---|
| `n_changes` | Number of commits modifying the file within the 6-month window |
| `lines_added`, `lines_removed`, `churn` | Added lines, removed lines, and their sum |
| `cc_accum` | Accumulated cyclomatic complexity across changes within the window |
| `n_authors` | Number of distinct authors within the window |
| `n_changes_3m` | Number of commits within the last 3 months (recent activity) |
| `cc_last` | Complexity during the most recent change |
| `nloc_last` | Lines of code during the most recent change (file size) |
| `age_days` | File age in days since its first appearance |
| `days_since_last_change` | Number of days since the last modification |

### 5.5 Final Dataset

- **6,996 rows**, 642 distinct files, and 12 cutoff dates (545 files at the first cutoff and 636 at the last).
- **19.1%** of samples have label 1 (files modified within the following 3 months). Across cutoffs, this rate ranges from 12.7% to 24.5%.

### 5.6 Exploratory Data Analysis Findings

Files modified during the following period (label 1) are, on average:

- **Larger** (381 versus 112 lines of code).
- More complex.
- Modified more frequently.
- Touched by more authors (1.36 versus 0.36).
- Less likely to have remained unchanged for a long time (263 versus 735 days since the last modification).

The feature most correlated with the target is `nloc_last` (Spearman 0.399), followed by `cc_last` (0.372) and `cc_accum` (0.359).

The correlation with `days_since_last_change` is negative (−0.350): the longer a file remains unchanged, the less likely it is to be modified.

Charts are available in `reports/eda/`.

---

## 6. Module 2 — Model Pipeline

### 6.1 Temporal Validation

Since this is a time-dependent problem, random splitting is not used.

Instead, we use **expanding-window validation**: the model is trained on older cutoff dates and tested on a later cutoff date.

This reproduces real-world usage, where predictions about the future are made based on past information.

The most recent cutoff (August 27, 2026) is kept separate as a **holdout set** and is not used during model selection.

### 6.2 Candidate Models

Six models were compared:

- A baseline that always predicts the average positive rate (`baseline_prior`).
- Logistic Regression (using `log1p` transformation and standardization due to the heavy-tailed distribution of software metrics).
- Two Random Forest models with different maximum depths.
- Two Gradient Boosting models with different learning rates.

The models use balanced class weights because only 19% of the samples belong to the positive class.

### 6.3 Metrics

- **ROC-AUC:** Measures the probability that the model assigns a higher risk score to a file that changes than to one that does not. A value of 0.5 is equivalent to random guessing.
- **Average Precision (AP):** Summarizes the balance between precision and recall across all thresholds. It is more informative than accuracy for imbalanced datasets. Its baseline reference value is the positive-class rate.
- **Precision, Recall, and F1:** Calculated using a 0.5 threshold. Precision measures how many files predicted to change actually changed; recall measures how many files that changed were identified by the model; F1 is the harmonic mean of precision and recall.

### 6.4 Validation Results (Average Across Temporal Folds)

| Model | AUC | Average Precision | F1 |
|---|---:|---:|---:|
| baseline_prior | 0.500 | 0.196 | 0.000 |
| **logreg (best model)** | **0.808** | **0.531** | **0.511** |
| random_forest_d8 | 0.805 | 0.514 | 0.506 |
| random_forest_d16 | 0.798 | 0.493 | 0.509 |
| hist_gb_lr0.05 | 0.786 | 0.481 | 0.494 |
| hist_gb_lr0.10 | 0.794 | 0.499 | 0.495 |

Logistic Regression achieved the highest average AUC and was selected as the best-performing model.

<<<<<<< HEAD
| Feature | Queda no AUC |
|---|---|
| `nloc_last` | +0,1218 |
| `days_since_last_change` | +0,0390 |
| `n_authors` | +0,0372 |
| `churn` | +0,0320 |
| `n_changes` | +0,0075 |
| `cc_last` | +0,0036 |
| `lines_removed`, `n_changes_3m`, `age_days`, `cc_accum`, `lines_added` | próximas de zero ou negativas |
=======
The difference compared with the shallow Random Forest is small, so the choice is also supported by the linear model's simplicity and interpretability, suggesting that much of the predictive signal is approximately linear.
>>>>>>> 9a3c808358a5c4a4147f7e87573c9fd998991a3f

### 6.5 Final Holdout Evaluation (August 27, 2026)

| Model | AUC | Average Precision | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| baseline_prior | 0.500 | 0.189 | 0.000 | 0.000 | 0.000 |
| **logreg** | **0.805** | **0.527** | **0.496** | **0.372** | **0.742** |

In simple terms, the model identifies approximately **74% of the files that actually change**. Among the files it predicts will change, **37% actually do**, which is approximately twice the baseline rate (18.9%).

Average Precision is 2.8 times higher than the baseline.

This performance is useful for prioritizing code reviews, but it does not replace the development team's judgment: some changes depend on external demands that cannot be inferred from the code itself.

### 6.6 Feature Importance

Measured using permutation importance on the holdout set (the decrease in AUC when a feature is shuffled):

| Feature | AUC Decrease |
|---|---:|
| `nloc_last` | +0.1218 |
| `days_since_last_change` | +0.0390 |
| `n_authors` | +0.0372 |
| `churn` | +0.0320 |
| `n_changes` | +0.0075 |
| `cc_last` | +0.0036 |
| `lines_removed`, `n_changes_3m`, `age_days`, `cc_accum` | Near zero or negative |

File size is by far the most important factor, followed by the time since the last modification, the number of authors, and the volume of changed lines.

Negative importance values, such as that of `cc_accum`, do not necessarily indicate that a feature is poor. It is highly correlated with `nloc_last`, `cc_last`, and `n_changes`, so shuffling it does not worsen the model because the same information remains available through the other features (multicollinearity).

### 6.7 Generated Artifacts

- `models/pms_model.joblib`: Serialized artifact of the best-performing model, trained using all cutoff dates.
- `models/model_card.json`: Model card containing features, threshold, metrics, importance scores, and training date.
- `models/experiments.csv`: Complete comparison table of candidate models.

---

## 7. Module 3 — Service (API)

A **FastAPI REST API** that loads the serialized model during initialization and exposes it through HTTP endpoints.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service status and whether the model has been loaded |
| GET | `/model` | Best-performing model, features, threshold, and holdout metrics |
| POST | `/predict` | Receives metrics for 1 to 1,000 files and returns probabilities and predictions |

### Example POST /predict Request

```json
{
  "files": [
    {
      "file": "django/db/models/query.py",
      "n_changes": 8,
      "lines_added": 300,
      "lines_removed": 100,
      "cc_accum": 400,
      "n_authors": 5,
      "n_changes_3m": 4,
      "cc_last": 200,
      "nloc_last": 1200,
      "age_days": 1500,
      "days_since_last_change": 10
    }
  ]
}
```

### Example Response

```json
<<<<<<< HEAD
{"model": "logreg", "threshold": 0.5,
 "predictions": [{"file": "django/db/models/query.py", "probability_change": 0.9738, "will_change": true}]}
=======
{
  "model": "logreg",
  "threshold": 0.5,
  "predictions": [
    {
      "file": "django/db/models/query.py",
      "probability_change": 0.93,
      "will_change": true
    }
  ]
}
>>>>>>> 9a3c808358a5c4a4147f7e87573c9fd998991a3f
```

The `churn` field is calculated directly by the API (added lines + removed lines).

Negative values or missing fields are rejected with a **422** error through Pydantic validation.

If the model artifact does not exist, prediction requests return **503**.

### Testing Through the Browser

With the server running, open:

**http://127.0.0.1:8000/docs**

This is the automatically generated interactive API documentation.

1. Select an endpoint (`GET /health`, `GET /model`, or `POST /predict`).
2. Click **Try it out**, then **Execute**.
3. The response appears below, along with the HTTP status code (200 = success).

The root endpoint `http://127.0.0.1:8000/` does not serve a page and returns 404. Always use `/docs`.

### Demonstration and Tests

```bash
python demo.py          # With uvicorn running in another terminal
pytest -q tests         # Automated API tests
```

The `demo.py` script queries `/health` and `/model`, sends 10 real files from the most recent cutoff to `/predict`, displays a prediction table sorted by probability alongside the actual results, and confirms that an invalid input returns 422.

---

## 8. Limitations and Threats to Validity

- **Repository dependency.** The results are based on Django; other projects may behave differently and require separate evaluation.
- **Simple target label.** "A change occurred" does not distinguish bug fixes, new features, or minor adjustments.
- **Historical coverage.** Extraction starts in 2020, so files that have not been modified since then are not included. The long historical period reduces this bias but does not eliminate it.
- **Approximate rename tracking** in histories involving multiple branches.
- **Moderate predictive performance.** Software changes depend on external demands (bug fixes, new features, etc.) that the model cannot observe. Therefore, the model is intended to **rank files by risk**, not predict individual cases with certainty.
- **Future work:** Include additional metrics such as code ownership and correlation with bug fixes, test other repositories and programming languages, and compare results using actual release-based validation instead of fixed time windows.

---

## 9. Further Details

The complete rationale behind the dataset selection decisions is available in `docs/racional_dados.md`.
