# DChecker

A local Python prototype for classifying product reviews as **negative**, **neutral** or
**positive**. The project studies how individual prediction errors change the estimated
share of each class in a collection of reviews. These shares describe the selected rows
only. They cannot establish a brand's reputation or explain customer loyalty.

## Interactive example

[Open the review comparison](https://dorley174.github.io/DChecker/). Select a product
to compare its labels with its predictions. **Show errors only** narrows the table
while the chart keeps the full product selection. The page reads a static snapshot
of 13 held-out examples. It has no upload or training service.

The [labeled sample](data/demo/train.csv) contains 60 synthetic English reviews of
two fictional headphone models. We used 47 for development and reserved 13 for
testing. A [separate CSV](data/demo/reviews.csv) contains 12 new reviews for batch
prediction. See the [annotation guide](docs/annotation.md) for the label definitions,
mixed cases and exclusions.

The [experiment report](docs/demo-results.md) shows why the counts need review.
The model's macro-F1 was 0.348 versus 0.185 for the majority baseline. Both got
five reviews right, and the model missed every negative review. Its modest share
error of 5.13 percentage points hides those mistakes. These synthetic data only
exercise the software.

To preview the page locally, run `python -m http.server 8000 --bind 127.0.0.1 --directory docs`
and open <http://127.0.0.1:8000/>.

## Development setup

Run from the repository root with Python 3.11–3.13 (tested on 3.13).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

On macOS or Linux, activate with `source .venv/bin/activate`. Keep private inputs in
`private/` and generated models and results in `artifacts/`. Both directories are ignored
by Git. Remove personal identifiers before processing a file.

## Train and evaluate

```powershell
python -m dchecker train data/demo/train.csv --test-size 13
```

For the demo this reserves 13 examples to match the planned 47/13 split. For other
files omit `--test-size` to target 20%. Use stable IDs and archive the original CSV
to repeat a run. The default seed is 42. The command replaces files in `artifacts/`.
Use `--output artifacts/run-name` for a separate experiment.

| Output | Contents |
| --- | --- |
| `model.joblib` | Fitted TF-IDF vectorizer and logistic regression in a single pipeline |
| `metrics.json` | Input digest, cleaning counts, seed, split and fold IDs, all 12 CV results, best parameters and both held-out evaluations |
| `held_out.json` | Original held-out texts with reference labels, model predictions and baseline predictions |

Load only trusted, locally trained joblib files. These artifacts may contain sensitive
words or whole reviews. Keep them private.

Model selection uses five common stratified folds within the development sample.
Pilot groups stay in development. When group sizes differ, the split searches for
whole groups close to the target size and class counts. It may be approximate.
Each fold learns its own vocabulary and IDF weights, retaining words like *not* and
*isn't*. The grid crosses word unigrams or unigrams plus bigrams with unweighted or
balanced training and `C` in `{0.1, 1, 10}`. The highest mean validation macro-F1 wins.
Ties prefer unigrams, then no weighting, then smaller C. The baseline uses the most
frequent training label in each fold. The final fit uses all development examples.
The test labels never select a model.

## Local dashboard

After training in the default directory, run `python -m streamlit run app.py`
and open <http://127.0.0.1:8501/>. The server binds to the local computer.
It starts with the 12 example reviews. Upload a UTF-8 CSV (up to 10 MB) to
replace them. Uploads are processed in memory and never sent to the public demo.

- Product and inclusive date filters define the chart denominator. Active date
  filters exclude undated rows. An empty group has no percentages.
- The sentiment selector changes only the table and download. Expand **Read the
  full text** to inspect a review by ID.
- A warning flags fewer than 30 rows as a small sample. This threshold is an
  interface convention. It does not imply statistical reliability above 30.

## Batch prediction

After training, run `python -m dchecker predict data/demo/reviews.csv`. The output is
`artifacts/predictions.csv`. Use `--model` to choose another trusted pipeline and
`--output` to choose a different CSV path. Compare the result with the
[sample export](examples/predictions.csv). These 12 rows have no reference labels
and play no part in evaluation.

The export preserves the review IDs, text, product, date, prediction and row order.
It prefixes spreadsheet formula-like values with an apostrophe to keep them as text.

## Input format

Use a comma-separated UTF-8 file with a header. A byte order mark is accepted.
Quote text containing a comma, a line break or a quotation mark using standard CSV rules.

| Column | Usage |
| --- | --- |
| `text` | Required. Original review text, including punctuation and negations. |
| `review_id` | Optional. If present, supply unique, nonempty IDs. Otherwise IDs use CSV line numbers. |
| `product`, `date` | Optional. Leave unknown values blank. Dates must be valid calendar dates in `YYYY-MM-DD` format. |
| `label` | Required for training. Use `negative`, `neutral`, `positive` or `unresolved`. |
| `pilot`, `mixed`, `group_id` | Optional training annotations. See the [template](data/annotation_template.csv). |

Only review text is used for classification. Ratings and unrecognized columns are
discarded. The reader skips empty texts and counts duplicates across the **entire file**,
ignoring case, differences in whitespace and Unicode compatibility forms. It keeps
the first text and its metadata. Conflicting annotations or invalid dates cause an
error. Unresolved rows are counted and excluded during training. Near-duplicate
groups and removal of personal identifiers require human review.

## Verification

```powershell
python -m pytest
python -m ruff check
python -m ruff format --check
```

The tests retrain the example in a temporary directory, check fold separation and
compare fresh predictions with both the public snapshot and the sample export.
The Streamlit tests also cover an untrained checkout, product and date selection,
and the behavior of the sentiment filter. No public page is updated by training.
