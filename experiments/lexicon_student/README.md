# Lexicon student (Iliane)

Weak supervision from the NRC lexicon, without any label, scikit-learn only.

## Why

The EDA on all 1,242,708 train and test speeches ([results/eda/summary.md](results/eda/summary.md))
shows that the organisers' lexicon means are noisy pseudo-labels:

| Lexicon words in the speech | Share of speeches | sd of `nrc_V_mean` |
|---|---|---|
| 0 (value hard-coded to 0.5) | 0.7% | 0 |
| 1–3 | 12.9% | 0.148 |
| 4–9 | 21.6% | 0.064 |
| 10–19 | 11.6% | 0.047 |
| 20+ | 53.2% | 0.030 |

Word valence scores spread with sd 0.153 within a speech, while the true lexical mean
varies with sd 0.022 between reliable speeches once the noise σ²/n is removed (arousal:
0.129 and 0.016). Even at n = 20 words the noise of a mean (≈ 0.034) exceeds the real
differences between speeches. The French sources are hit hardest: a quarter of Assemblée
and Sénat test speeches have 1–3 lexicon words, against 3.6% in the House of Commons.

## Method

A student model learns the lexicon score from an **independent view** of each speech,
then is combined with the lexicon per speech.

| Step | What | Why |
|---|---|---|
| Data | random 20% of train + all of test | no label is used: learning from test texts is transductive, not leakage |
| Preprocessing | normalised-text hash, duplicate counts, lexicon hit counts, year, source | groups repeated phrases; 0-hit speeches treated as missing |
| Noise model | per source × length-quintile cell: σ² within, τ² between speeches (empirical Bayes) | how much each lexicon mean can be trusted |
| Weights | 1 / (τ² + σ²/n), divided by the duplicate count | reliable speeches count more; each distinct text counts once |
| Features | TF-IDF word 1–2-grams of the original text (optional char 3–5-grams); families A, D, F, G + year + source | `nrc_*` and `ctx_*` excluded, so the view is independent of the lexicon |
| Models | Ridge on TF-IDF + HistGradientBoosting on tabular features, blended | interpretable word weights + non-linear style and context |
| Validation | 5 folds grouped by normalised text, stratified by source, over train + test | a text and its copies are always held out together |
| Tuning | Ridge alpha on fold 0, blend weight on held-out reliable speeches | no choice made on fitted data |
| Combination | posterior = student + shrink · (lexicon − student), shrink = τ²_s / (τ²_s + σ²/n) | the more lexicon words, the more the speech's own mean counts |
| Calibration | mean + sd · standardised score, clipped to [0, 1], with the probed scale | CCC-optimal |

**Offline evaluation.** Held-out Pearson and RMSE against the lexicon on reliable
speeches (20+ words): how well the student reproduces the lexicon. This cannot measure
the hidden targets. A noise-corrected correlation was tried and dropped: the lexicon
"noise" (which words a speech uses) is a function of the text, so a text model can learn
it, and the estimate exceeded 1. Only the leaderboard measures the targets.

**Expected value.** The NRC + VADER + Hu-Liu blend with transfer to French also reaches
0.47 on valence (Isac's `src/lexicon_ensemble.py`, `src/distill_fr.py`): lexicon
information seems to plateau there. The student denoises and extends the lexicon; it is
worth one valence submission at most, and little for arousal, where the lexicon itself
correlates at ≈ 0.1 with the target.

## Run

From the repository root, with the competition files in `data/` (or `HI_DATA_DIR` set):

```bash
python -m experiments.lexicon_student.eda                       # ~1 min, pandas only
python -m experiments.lexicon_student.student --train-frac 0.05 # quick check
python -m experiments.lexicon_student.student --train-frac 0.2  # full run
```

Options: `--v-scale MEAN SD`, `--a-scale MEAN SD` (default: the probed scales,
valence 0.485 / 0.082, arousal 0.52 / 0.07), `--char`, `--max-features`, `--hgb-iter`,
`--alphas`, `--name`. Seed 42.

## Files

| Path | Content |
|---|---|
| `common.py` | self-contained helpers (paths, loading, text groups, folds, CCC, scaling, submission check), kept apart from `src/` |
| `eda.py` | EDA of the lexicon signal on the full files |
| `student.py` | the student pipeline |
| `results/eda/` | coverage, noise by number of hits, lexicon by source and period, top duplicates, summary (full data) |
| `results/student/` | held-out metrics, top words, noise model per cell, run settings (after a run) |
| `outputs/lexicon_student/` | test signals and submissions (git-ignored) |

## Status

EDA done on the full data. Student tested end to end on a 10,000-speech sample; full run
pending.
