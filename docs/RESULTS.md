# Results: where the model stands and how to continue

Last update: Saturday 28 Nov 2026, 19:30. This page is the summary; the full iteration log with every
submission and every derivation is `docs/MODEL_LOG.md`, the literature behind each signal is
`docs/STATE_OF_THE_ART.md`.

## Leaderboard progression

| step | valence | arousal |
|---|---|---|
| NRC lexicon at the probed scale | 0.47 | 0.08 |
| team `hybrid_arousal.csv` | | 0.19 → 0.25 rescaled |
| our composite + hybrid (`arousal_hybrid_plus_ours.csv`) | | 0.52 |
| shrunk blend (`arousal_blend_w025.csv`) | | 0.57 |
| lexicon + student, solved blend (`valence_combo1.csv`) | **0.48** | |
| + length correction (`arousal_ortho1.csv`) | | **0.59** (predicted 0.587) |

## Current best files

| target | file | leaderboard | how it was built |
|---|---|---|---|
| valence | `outputs/blend/valence_combo1.csv` | **0.48** (predicted 0.484) | 0.47 lexicon file + the lexicon student (`student_lex_V`), optimal blend solved from the two scores |
| arousal | `outputs/blend/arousal_blend_w025.csv` | **0.57** | 0.75 × our composite (A1 V-shape, A3 rhetoric, A5 emotion axis) + 0.25 × team `hybrid_arousal.csv` |
| arousal (to submit) | `outputs/blend/arousal_ortho1.csv` | expected **0.587** | 0.57 file + length correction (probe P5 = −0.14) |

`outputs/` is git-ignored (the data may not be redistributed): ask Iliane for the files, or rebuild
them with the commands below.

## The method in one paragraph

There are no labels, so every improvement is measured on the leaderboard with **orthogonal probes**
(`experiments/blend/orthoprobe.py`). A probe is a candidate signal with everything it shares with
the current best file removed (Gram–Schmidt), submitted at the best file's mean and sd. Its score
C_r tells exactly what it adds: the best combination scores sqrt(C_b² + C_r²), whatever the target's
true scale, and a negative score helps as much as a positive one. Several probes are combined in one
step (`combine` accounts for their correlations). Checked on simulated data (predicted 0.5998,
obtained 0.5997) and on the real leaderboard (valence: predicted 0.484, obtained 0.48).

## What worked, what did not

| signal | result | lesson |
|---|---|---|
| length × best (`probe_len_scale_arousal`) | **−0.14** | the target is a mean over chunks: short speeches have more extreme scores; stretch them |
| valence student, submitted raw | 0.46 alone, **+0.12** orthogonal part | a view can score lower and still help |
| arousal student (Ridge on TF-IDF imitating our composite) | 0.03 | imitating our own signals adds nothing |
| V-shape rebuilt on the denoised valence | not submitted | corr 0.95 with A1, redundant |

Lexical signals are close to exhausted; structural information about how the target is built pays most.

## How to continue

```bash
conda activate hi
export HI_DATA_DIR=~/Desktop/'Hi!'

# 1. new length probes against the current bests (also caches word counts in outputs/blend/lengths.csv.gz)
python -m experiments.blend.length_probes --best-arousal outputs/blend/arousal_ortho1.csv \
    --best-valence outputs/blend/valence_combo1.csv --suffix _v2

# 2. after submitting probes, combine them with the best (one score per probe, same order)
python -m experiments.blend.orthoprobe combine --best outputs/blend/arousal_ortho1.csv \
    --best-score 0.587 --probe outputs/blend/probe_len_curve_arousal_v2.csv --probe-score S1 --name arousal_ortho2

# 3. any new signal of yours: turn it into a probe against the current best
python -m experiments.blend.orthoprobe make --best outputs/blend/arousal_ortho1.csv \
    --candidate path/to/your_signal.csv --name probe_yours
```

Rules that keep the numbers exact:
- a probe must be built against the file it will be combined with (rebuild after every new best);
- submit probes at the best file's own mean and sd (the scripts do this);
- probes whose score is within ±0.03 are rounding noise and are ignored;
- before spending a submission, check offline that the candidate is not already in the best file
  (correlation with the best above 0.9 → skip).

## Queue of probes (most promising first)

| target | probe | why |
|---|---|---|
| arousal | `probe_len_curve_arousal_v2` | next order of the length effect that just worked |
| valence | `probe_len_scale_valence_v2` | same averaging argument |
| arousal | `probe_len_level_arousal_v2` | do short interventions have a different mean? |
| valence | `probe_valence_V4_axis` | corpus-trained positive/negative axis, 99% new |
| arousal | `probe_between_parliaments`, `probe_signed_valence` | metadata and asymmetry (rebuild against the new best first) |
