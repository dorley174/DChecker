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

Run `python -m pytest` for the local test suite.
