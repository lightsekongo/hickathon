# Live predictor

The live assessment runs our code on 10,000 new rows. Our final leaderboard files were built on the
whole test set through steps that use all rows at once (chamber-wise rank normalisation, orthogonal
probe combinations, projection on the feature span), so they cannot be replayed row by row. We
**distil** them: one ridge model per target learns to reproduce `valence_final.csv` (0.53) and
`arousal_lang_final.csv` (0.67) from what a new row carries.

| Input block | Content |
|---|---|
| text | TF-IDF word 1-2-grams of `clean_text` (200k terms, sublinear tf) |
| organiser features | all numeric columns, median-imputed, standardised, clipped at ±8 sd, missing indicators |
| chamber and length | chamber dummies, chamber × log length, chamber × log length² |
| EmoBank | valence and arousal from a TF-IDF + ridge model trained **from scratch** on EmoBank's human ratings, token-weighted over 25-word chunks, English speeches only |
| language interactions | French × key lexicon and style features |

Pseudo-targets are our own predictions, never labels; nothing is pretrained (rules, articles 7 and
7 bis). The output scale (mean, sd) is frozen at training time, so a row's prediction does not depend
on the other rows of the batch.

## Fit (once, about 10–20 minutes on a laptop)

```bash
setopt NO_BANG_HIST   # zsh
python -m experiments.live.train \
  --x "$HOME/Desktop/Hi!/x_test_final.csv" \
  --valence outputs/blend/valence_final.csv \
  --arousal outputs/blend/arousal_lang_final.csv \
  --emobank "$HOME/Desktop/Hi!/emobank.csv" \
  --out models/live_predictor.joblib
```

The script holds out 10% of rows (grouped by normalised text), picks the ridge penalty on them and
prints the **fidelity** corr(distilled, final) per target and per chamber. Expected live CCC ≈ public
score × fidelity, if the part we fail to reproduce is noise.

## Predict (live)

```bash
python predict.py --x path/to/x_live.csv --out-dir submissions
```

Outputs `submissions/valence_live.csv` and `submissions/arousal_live.csv` and checks row count, id
order, missing values and range. Runs in a few seconds for 10,000 rows. Exit code 1 if a check fails.

## Tested

On the 10,000-row sample with synthetic targets (8,000 rows to fit, 2,000 unseen to predict):
correlation 0.96 with the synthetic truth on unseen rows, outputs well formed, predictions identical
whether a row is scored alone or in a batch.
