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
