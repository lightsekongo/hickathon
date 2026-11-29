# Label-free validity checks

Nothing here uses a target. The checks ask what a reviewer would ask of a model that cannot be
compared with labels: is each signal reliable, does it measure the intended dimension, does it
behave like human ratings, and can its leaderboard score be trusted?

| Test | Script | Question |
|---|---|---|
| T1 split-half reliability | `run.py` | How much of each signal is stable within a speech (ceiling on any correlation) |
| T2 convergent / discriminant | `run.py` | Do two valence methods agree more than a valence and an arousal method (Campbell & Fiske 1959) |
| T3 valence-arousal U-shape | `run.py` | Do our signals reproduce the quadratic link found in human norms |
| T4 identical texts | `run.py` | Are the organiser features a pure function of the text; how much text is repeated |
| T8 known groups | `run.py` | Do predictions move as expected for applause, exclamations, procedural formulas |
| T5 calibration | `leaderboard.py` | Pre-registered score predictions vs obtained; evaluator leave-one-out |
| T6 public / private | `leaderboard.py` | Expected gap between the public and the final (private) score |
| T7 ablation | `leaderboard.py` | Contribution of each step to the final score |

## Run

```bash
setopt NO_BANG_HIST   # zsh: the "!" in "Hi!"
python -m experiments.validity.leaderboard --folder outputs/blend --out docs/validity
python -m experiments.validity.run --x "$HOME/Desktop/Hi!/x_test_final.csv" \
  --fan "$HOME/Desktop/Hi!/FAN.tsv" --emobank "$HOME/Desktop/Hi!/emobank.csv" \
  --pred-valence outputs/blend/valence_final.csv --pred-arousal outputs/blend/arousal_lang_final.csv \
  --out docs/validity
```

`run.py` uses a random 60,000 rows by default (`--max-rows 0` for all). Reports are written to
`docs/validity/text_checks.md` and `docs/validity/leaderboard_checks.md`, with figures.

## Data

* FAN: Monnier & Syssau (2014), Behavior Research Methods 46, 1128-1137; 1,031 French words rated for
  valence and arousal by 469 adults. Open copy: concepticon-data, `conceptlists/Monnier-2014-1031.tsv`.
* EmoBank: Buechel & Hahn (2017); the model is trained from scratch here (TF-IDF + ridge).
