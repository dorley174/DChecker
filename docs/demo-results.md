# What the synthetic run shows

Both classifiers got 5 of 13 reviews right. The logistic regression predicted **three
negative reviews and missed all four actual negatives**. The aggregate counts look
similar only because false positives offset false negatives. The
[interactive comparison](https://dorley174.github.io/DChecker/) lets you inspect
every row and filter by product.

These results describe a software check on newly constructed English examples.
The two headphone models are fictional. No real review corpus or original historical
training file was used. This is not a test of a brand or of real-world accuracy.

## Reproduce the sample

Run `python -m dchecker train data/demo/train.csv --test-size 13 --seed 42` after
[installation](../README.md#development-setup). All 60 inputs passed validation.
The development set had 19 positive, 14 neutral and 14 negative reviews. The
remaining 13 went into the test set. The 12 rows in `data/demo/reviews.csv` are
independent examples for upload and export.

### Development results

The table gives the mean and population standard deviation of macro-F1 over the
same five validation folds. The final three columns are mean class F1 scores.
The class weights were recalculated inside each training fold when balancing was on.

| Features | Balanced | C | Mean | SD | Negative | Neutral | Positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority | – | – | 0.192 | 0.014 | 0.000 | 0.000 | 0.575 |
| Words | No | 0.1 | 0.192 | 0.014 | 0.000 | 0.000 | 0.575 |
| Words | No | 1 | 0.353 | 0.101 | 0.213 | 0.347 | 0.498 |
| Words | No | 10 | 0.367 | 0.143 | 0.200 | 0.402 | 0.500 |
| Words | Yes | 0.1 | **0.487** | 0.115 | 0.393 | 0.529 | 0.538 |
| Words | Yes | 1 | 0.450 | 0.169 | 0.393 | 0.429 | 0.529 |
| Words | Yes | 10 | 0.426 | 0.140 | 0.393 | 0.369 | 0.514 |
| Words + pairs | No | 0.1 | 0.192 | 0.014 | 0.000 | 0.000 | 0.575 |
| Words + pairs | No | 1 | 0.340 | 0.096 | 0.200 | 0.293 | 0.527 |
| Words + pairs | No | 10 | 0.471 | 0.125 | 0.280 | 0.554 | 0.579 |
| Words + pairs | Yes | 0.1 | 0.457 | 0.184 | 0.270 | 0.569 | 0.533 |
| Words + pairs | Yes | 1 | 0.457 | 0.184 | 0.270 | 0.569 | 0.533 |
| Words + pairs | Yes | 10 | 0.457 | 0.184 | 0.270 | 0.569 | 0.533 |

Balanced unigrams with C = 0.1 ranked first. Adding adjacent word pairs helped
the unweighted model at C = 10 and hurt the balanced model at C = 0.1.
With only nine or ten validation reviews per fold, this ranking is tentative.

### Held-out results

| System | Macro-F1 | Accuracy | Mean absolute share error |
| --- | ---: | ---: | ---: |
| Majority (positive) | 0.185 | 38.5% | 41.03 percentage points |
| Logistic regression | 0.348 | 38.5% | 5.13 percentage points |

The confusion matrix below includes the selected model's precision, recall and F1.
Each row represents one reference class. Columns 2–4 are prediction counts.
The baseline placed all 13 in the positive column.

| Reference | Negative | Neutral | Positive | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Negative | 0 | 3 | 1 | 0.000 | 0.000 | 0.000 |
| Neutral | 1 | 2 | 1 | 0.400 | 0.500 | 0.444 |
| Positive | 2 | 0 | 3 | 0.600 | 0.600 | 0.600 |

| Class | Labeled | Predicted | Predicted minus labeled |
| --- | ---: | ---: | ---: |
| Negative | 4/13 | 3/13 | −7.69 percentage points |
| Neutral | 4/13 | 5/13 | +7.69 percentage points |
| Positive | 5/13 | 5/13 | 0.00 percentage points |

The mean absolute share error averages the absolute differences across all three
classes. One review changes a class share by 7.69 percentage points in this test.

## Inspect the errors

- **Negative to neutral.** T021 describes discomfort, T035 a battery fault and T049
  a dead ear cup. The fitted vocabulary lacks *regret*, *won't*, *dead* and *arrival*.
  Preserving negations during tokenization cannot give an unseen term a learned weight.
- **Negative to positive.** T024 opens with a sarcastic *Great*. The model recognizes
  that word but has no entries for *dropped* or *call*. This is consistent with the
  prediction, though it does not isolate a single cause.
- **Mixed sentiment.** T023 mentions cable length before expressing satisfaction.
  The prediction was negative. The positive verdict in T039 was classified correctly.
  Two examples cannot establish how the model handles mixed sentiment in general.
- **Product summaries.** Arc Air has two negative labels and two negative predictions
  among seven reviews. They refer to entirely different reviews. Arc One has two
  negative labels among six reviews. Its only negative prediction is a neutral comment
  (T044). These tiny groups illustrate cancellation and give no basis for ranking products.

## Remaining research

Verify a permitted data source and the product-to-brand mapping. Pilot the
[annotation rules](annotation.md), check agreement, adjudicate ambiguous cases and
freeze the real corpus and splits before the main evaluation. Plan a paired bootstrap
over held-out groups, a systematic error audit and measurements of local batch latency
and model size on documented hardware. None of these research results can be inferred
from this demonstration.
