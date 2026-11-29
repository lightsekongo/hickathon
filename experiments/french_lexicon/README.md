# French affective lexicon (Assemblée, Sénat)

Scores the original French text with a public lexicon of human valence and
arousal ratings. A lexicon is a lookup table, not a pretrained model, so it is
compatible with article 7 of the rules.

## Lexicons

| Lexicon | Size | Source | Licence |
|---|---|---|---|
| FAN (Monnier & Syssau, 2014) | 1,031 French words, rated by 469 French adults | Behavior Research Methods 46, supplementary material / HAL hal-03063283 | research use |
| NRC VAD, French translation (Mohammad) | ~20k entries, automatic translation | saifmohammad.com/WebPages/nrc-vad.html | non-commercial research use |

Download manually (no scraping) into `~/Desktop/Hi!/`.

## Run

```bash
python -m experiments.french_lexicon.run \
  --x "$HOME/Desktop/Hi!/x_test_final.csv" \
  --lexicon "$HOME/Desktop/Hi!/FAN.xlsx" \
  --compare outputs/blend/valence_final.csv
```

Columns are detected automatically; otherwise pass `--word-col --v-col --a-col`.

## Reading the diagnostics

* **coverage**: share of French speeches with at least one matched word.
* **redundancy**: correlation with the organisers' `nrc_V_mean` / `nrc_A_mean`
  on French rows. Close to 1 means the lexicon adds nothing.
* **novelty**: correlation with our final prediction on French rows; the
  unexplained share is the part a submission could still exploit.

## Status

Built after the submission budget was exhausted, so its leaderboard effect is
**unmeasured**. It is not used in `valence_final.csv` or in `predict.py`, and is
reported in the paper as a perspective only.
