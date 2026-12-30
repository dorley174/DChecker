# Labeling product reviews

The [training set](../data/demo/train.csv) and [upload sample](../data/demo/reviews.csv)
are new synthetic English examples about two fictional headphone models. The
60 training rows have 24 positive, 18 neutral and 18 negative labels. The 12
upload rows have no labels and are separate from the training and test split.
Use these files to check the software. They provide no evidence about actual
customers, brands or performance on real reviews.

## Decide on one label per review

Read the whole text before consulting any rating. Follow the author's overall
evaluation, including negation and irony. A star rating alone cannot settle a
label. The IDs below refer to the training set.

| Label | Decision | Example |
| --- | --- | --- |
| `positive` | The writer expresses satisfaction or recommends the product. | T012 describes relief from discomfort. |
| `neutral` | The text describes a fact or use with no clear approval or criticism. | T025 reports a charging time without judging it. |
| `negative` | The writer expresses dissatisfaction, describes a failure or rejects the product. | T024 uses “Great” sarcastically after another dropped call. |
| `unresolved` | A defensible overall judgment is missing and the meaning is ambiguous or contested. | “Lovely sound, painful fit” gives two opposing views with no verdict. |

Set `mixed=1` for praise **and** criticism of the reviewed product. Preserve
an explicit verdict even when the review is mixed. T006 would buy again despite
the bulky case (`positive`). T047 rejects the headphones despite clear sound
(`negative`). Mark the undecided example above `mixed=1` and `unresolved` for
adjudication. Uncertainty alone never makes a review neutral.

## Prepare a real corpus

1. Select one language and one product category. Record the source, version,
   permitted uses and evidence for each product-to-brand link. Leave out brand
   comparisons if the mapping is unverified. Keep private data outside the
   repository. Remove personal identifiers, empty rows and exact duplicates,
   and log exclusion counts.
2. Copy the [UTF-8 CSV template](../data/annotation_template.csv). Give every
   row a unique, stable `review_id` and preserve the de-identified `text`.
   Use verified `product` and `date` (`YYYY-MM-DD`) where known. Fill in
   `label` and set `mixed` and `pilot` to 0 or 1. Keep short reasons in
   `notes` for local review. Only the text is a model input.
3. Check for near-duplicates and assign a shared `group_id` to related copies.
   Leave it blank for a singleton. Keep each group together across partitions
   and folds. Mark about 50 pilot reviews with `pilot=1` and reserve their
   groups for development. Resolve rule differences, especially for neutral
   and mixed cases, then freeze this guide and recheck the pilot labels.
4. Aim for 1,000–2,000 eligible reviews. Have a second reader independently
   label a subset of 200 using a copy with decisions and notes hidden. If only
   one reader is available, repeat the task blind and describe it as a
   consistency check by the same reader.
5. Match by ID and save the original decisions. Report the fraction of exact
   label matches and a cross-tabulation of both sets of labels before resolving
   disagreements. Record each joint decision and its rationale. Count remaining
   `unresolved` rows separately and exclude them from the three-class
   benchmark. Record retained counts by class and freeze the split IDs before
   comparing models.
