# Arousal signals (Iliane)

Label-free arousal signals grounded in the literature, scikit-learn only. See
`docs/STATE_OF_THE_ART.md`, sections 2, 4, 5, 6 and 10.

**Why.** The NRC arousal lexicon scores about 0.1 on the leaderboard, as expected:
transcripts carry sentiment but little arousal (Cochrane et al., 2022). We build
signals of a different nature, each oriented so that higher = more aroused.

| Signal | What | Grounding |
|---|---|---|
| `A1_vshape` | \|valence − neutral\|, weighted (1 + λ) on the negative side; valence = lexicon student when available | V-shaped valence–arousal relation (Kuppens et al., 2013) |
| `A2_magnitude` | lexical emotional magnitude (provided feature) | distance from neutral in the valence–arousal plane |
| `A3_rhetoric` | exclamations, interruptions, applause, laughter, confrontation, second-person address | emotive rhetoric (Osnabrügge et al., 2021) |
| `A4_peak_end` | valence intensity at the peak + emotional density in the last third | peak–end rule (Fredrickson & Kahneman, 1993) |
| `A5_emotion_axis` | emotion-vs-reason axis in a word space learnt on the corpus, one per language (PPMI + SVD), speeches scored with SIF weights, rank-normalised within each parliament | Gennaro & Ash (2022); Arora et al. (2017) |
| `mean_all` | equal-weight mean of the rank-normalised signals | forecast combination puzzle (Smith & Wallis, 2009) |
| `factor_all` | one-factor model on the five signals | latent-factor consensus |

A single word space for both languages separates French from English before
emotion from reason, so each language gets its own space and seeds.

## Run

From the repository root, after the lexicon student (to use its valence for A1):

```bash
conda activate hi
export HI_DATA_DIR=~/Desktop/'Hi!'
python -m experiments.arousal_signals.signals
```

Options: `--lam` (negativity weight, default 0.5), `--vocab` (words in the axis space,
default 12,000), `--dims` (default 100), `--fit-frac` (share of texts used to learn the
space, default 0.5), `--a-scale MEAN SD` (default: the probed arousal scale 0.52 / 0.07).

## Outputs

- `outputs/arousal_signals/submissions/arousal_<signal>.csv`: `id` + `arousal_chunks_weighted_mean`, at the probed scale, in [0, 1], one file per signal and per combination.
- `results/signal_correlations.csv`, `results/factor_loadings.csv`: how the signals relate (free, computed on the test set).
- `results/emotion_axis_words_fr.csv`, `_en.csv`: the 40 most "emotion" and most "reason" words per language, to check the axis by hand.

## Submission plan

One calibrated submission per signal measures its correlation c with the target.
Submit first the signal the leaderboard has not seen yet and that is least correlated
with what has been tested; with the correlations Σ from `signal_correlations.csv`, the
best combination is w ∝ Σ⁻¹c, shrunk toward equal weights. Without budget for that,
submit `arousal_mean_all.csv`.

## Status

Tested end to end on a 10,000-speech sample (the axes' extreme words make sense in both
languages). Full run pending.
