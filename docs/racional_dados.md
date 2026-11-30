# Dataset Selection Rationale (SCP)

Supporting document: the actual numbers for each filtering stage are available in `reports/cleaning_report.json` and `reports/eda/resumo.txt` after running the pipeline.

## 1. Unit of Analysis

One sample = **(source code file, cutoff date T)**.

Multiple cutoff dates (up to 12, at 3-month intervals) generate multiple project snapshots, increasing the dataset size and enabling temporal validation.

## 2. Time Windows

- **Features:** `[T − 6 months, T)`. **Label:** `[T, T + 3 months)`, with `changed_next = 1` if a modification occurred.
- The 3-month period approximates the release interval of active software projects. These parameters are defined in `src/config.py`.
- Consecutive cutoffs are 3 months apart, so one cutoff's label window does not overlap with the next one (preventing future information leakage during temporal validation).
- Only cutoffs with complete time windows are included (sufficient historical data before and after each cutoff).
- The **12 most recent cutoffs** were used (November 27, 2023, to August 27, 2026) to reflect the project's current state. Earlier historical data (2020 to 2023) is not discarded: it contributes to the file age and time since last modification features and makes it possible to determine which files already existed at each cutoff.

## 3. Included Files

- **Source code** by extension (`CODE_EXT`): only `.py` files. Django includes many vendored `.js` files in its admin interface, which are not part of the project's own source code.
- **Excluded:** tests, documentation, examples, vendor/third_party, node_modules, migrations, build/dist, minified files, and `conftest.py`. Reason: the goal is to predict changes in production code; these directories follow different patterns (generated files and copied dependencies).
- **Existence at cutoff:** only files that exist at T are included (the last event before T must not be DELETE). Files with no modifications during the feature window **remain in the dataset** with zero-valued metrics, since they are precisely the "stable" examples the model needs to distinguish.

## 4. Cleaning and Preprocessing

| Issue | Treatment | Rationale |
|---|---|---|
| Merge commits | `only_no_merge=True` | Prevents counting the same change twice |
| Duplicates (commit, file) | Removed | Data integrity |
| Bulk commits (> 50 files) | MODIFY events discarded; ADD/DELETE/RENAME events retained only for lifecycle tracking | Global reformatting/refactoring does not indicate a file's tendency to change; however, renames are necessary to preserve historical continuity |
| Renames | Stable file ID, tracking RENAME events | Prevents file history from becoming fragmented |
| Maintenance branch commits using old paths | Attributed to the original file | Prevents "ghost files" that would never actually be deleted |
| Windows path separator (`\`) | Normalized to `/` | Ensures directory filters (tests, docs, etc.) work correctly on Windows |
| Null complexity/NLOC values (empty or unanalyzable files) | Replaced with 0 | Absence of code = complexity 0 |
| Negative values | `clip(lower=0)` | Protection against extraction errors |
| Heavy-tailed distributions (churn, cc) | `log1p` + standardization in the linear model; trees do not require this | Software metrics are highly skewed |

## 5. Features

`n_changes`, `lines_added`, `lines_removed`, `churn`, `cc_accum` (accumulated complexity within the window), `n_authors`, `n_changes_3m` (recent activity), `cc_last`, `nloc_last`, `age_days`, `days_since_last_change`.

All features are calculated using only data available before T.

## 6. Threats to Validity

- Results depend on the selected repository; generalization requires testing on other projects.
- The label indicates that "a commit occurred" without distinguishing bug fixes from new features.
- Rename tracking is approximate in histories involving multiple branches.
- With `--since 2020-01-01`, files with no events since that date are not observed. The six-year historical period significantly reduces this bias but does not eliminate it.
- Performance is moderate because software changes depend on external demands that are not observable in the code itself.

## 7. Dataset Selection Statistics

- Repository: Django (https://github.com/django/django), `.py` files only.
- Extraction period: 2020-01-01 to 2026-11-27 | Commits containing `.py` files: 5,082 | Commit × file records: 17,717.
- After filtering bulk commits (>50 files): 13,873 | After removing tests/docs/vendor/build: 6,191.
- Distinct files in the cleaned history: 661 | Dataset rows: 6,996 (642 distinct files) | Cutoffs: 12 (2023-11-27 to 2026-08-27).
- Percentage of label 1: 19.1% (ranging from 12.7% to 24.5%, depending on the cutoff).

## 8. Results

(Extraction period: 2020-01-01 to 2026-11-27)

Six candidate models were compared using expanding-window temporal validation.

The best-performing model was **Logistic Regression** (average validation AUC of 0.808), closely followed by the shallow Random Forest (0.805), a difference within the variation across folds.

On the most recent cutoff (2026-08-27), which was never used during model selection, the model achieved:

- AUC: 0.805
- Average Precision: 0.527
- Precision: 0.372
- Recall: 0.742

In comparison, the baseline achieved an AUC of 0.500 and an Average Precision of 0.189.

In other words, the model identifies approximately 74% of the files that actually change. Among the files predicted to change, 37% actually do, approximately twice the baseline rate.

The most important feature was file size (`nloc_last`), followed by time since the last modification, number of authors, and churn. Larger and more frequently modified files tend to change again.

Performance is moderate, which is expected for a noisy problem, since software changes depend on external demands that are not reflected in the code itself.

Therefore, the model is better suited to **ranking files by risk** (for example, to prioritize code reviews) than to predicting individual cases with certainty.
