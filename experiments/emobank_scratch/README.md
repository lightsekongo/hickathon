# EmoBank from scratch: human ratings, no pretrained model

The competition forbids pretrained models (article 7). This experiment uses human valence/arousal
ratings (EmoBank: 10,062 English sentences, Buechel & Hahn 2017, CC BY-SA 4.0) with a model trained
from scratch: TF-IDF (words 1–2-grams, characters 3–5-grams) fitted on EmoBank only, ridge regression.

| check | valence | arousal |
|---|---|---|
| EmoBank held-out correlation (real human labels) | r = 0.57 | r = 0.37 |

EmoBank is English, so only UK Commons and US Congress speeches are scored (French: 0, no
information). Speeches are cut into ~25-word chunks along sentences, scored, and averaged weighted by
length, as the targets were built. The script writes one orthogonal probe per target against the
current best files; one submission each tells exactly what human ratings add.

```bash
python -m experiments.emobank_scratch.run --emobank ~/Desktop/'Hi!'/emobank.csv
```
