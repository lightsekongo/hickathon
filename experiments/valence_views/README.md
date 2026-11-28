# Multi-view valence (Iliane)

Three views of valence, combined without labels (see `docs/STATE_OF_THE_ART.md`, sections 6, 7 and 10).

| View | What | Grounding |
|---|---|---|
| `V1_lexicon` | provided NRC valence mean; 0-hit speeches get the median, not 0.5 | NRC VAD (Mohammad, 2018) |
| `V2_student` | lexicon student (text Ridge + style boosting + empirical Bayes), read from `outputs/lexicon_student/signals/` | weak supervision, noisy student |
| `V4_axis` | positive-vs-negative axis in a word space learnt on the corpus, one per language, SIF-weighted, rank-normalised per parliament | Hamilton et al. 2016; Rheault et al. 2016; Arora et al. 2017 |
| `mean_views`, `factor_views` | equal-weight mean / one-factor model of the views | Smith & Wallis 2009; latent factor |

```bash
python -m experiments.valence_views.valence      # after the lexicon student, for V2
```

Outputs: `outputs/valence_views/submissions/valence_<view>.csv` (id + valence, probed scale 0.485 / 0.082);
`results/view_correlations.csv`, `results/factor_loadings.csv`, `results/valence_axis_words_{fr,en}.csv`.

Status: tested on a 10,000-speech sample (the axes' extreme words make sense in both languages); full run pending.
