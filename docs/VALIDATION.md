# Train/test structure and shared folds

Findings of the team's validation study (adversarial validation and shift
diagnostics, seed 42). No target was used.

## Rules

1. **Validate with folds grouped by normalised text**, stratified by source. Random
   K-fold leaks repeated stock phrases and gives over-optimistic scores.
2. **No time- or source-based split is needed**: the test set has the same source × date
   proportions as train.
3. **Drop `id` as a feature**: train ids are 0–869,895 and test ids start at 869,896.
4. **Sample at random**: the files are sorted by source then date.
5. **`source` and `year` are safe features** (same distribution in train and test).

## Why grouped folds

| | AUC, train vs test classifier |
|---|---|
| all features, all rows | 0.643 |
| unique texts only | 0.505 |

Train and test can only be told apart through repeated short phrases. **No exact text
appears in both files**: every distinct string went entirely to one side. About 21.5% of
train rows have an exact duplicate in train ("Quel est l'avis du Gouvernement ?" appears
21,198 times in train and 5 times in test after normalisation; "Très bien." 145 times in
train and 8,187 in test).

Consequences:

- a model must handle frequent short phrases of the test set from their features alone;
- check errors separately on short texts and on highly repeated texts;
- down-weighting massively repeated texts (e.g. weight = 1 / sqrt(count)) is worth a test.

## The shared folds

`data/folds.csv` (`id`, `fold`, written by `src/prepare_data.py`) splits the 869,896 training rows into 5 folds of
173,978–173,980 rows, grouped by normalised text (lower case, punctuation removed),
stratified by source (25% per source in every fold), seed 42. Join it on `id` so every
teammate's scores are comparable. For data outside the training file (e.g. train + test
together), `experiments/lexicon_student/common.py: make_folds` applies the same recipe.

Any out-of-fold step (stacking, target encoding, scalers fitted on data) must use these
folds, or the out-of-fold predictions leak.
