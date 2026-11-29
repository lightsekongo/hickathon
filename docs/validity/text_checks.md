# Label-free validity checks

Rows used: 10000 (sampling fraction 1.000) from `011519d4-sample_x_test.csv`.
FAN: 1028 words.
  EmoBank-from-scratch held-out r (V): 0.56
  EmoBank-from-scratch held-out r (A): 0.36

## T1 Split-half reliability (first half vs second half of each speech)

| Method | Rows | Half-half r | Spearman-Brown reliability | Max corr with any target |
|---|---|---|---|---|
| FAN valence (French) | 4941 | +0.179 | 0.304 | 0.55 |
| FAN arousal (French) | 4941 | +0.195 | 0.326 | 0.57 |
| EmoBank valence (English, >= 4 words) | 4986 | +0.243 | 0.391 | 0.63 |
| EmoBank arousal (English, >= 4 words) | 4986 | +0.220 | 0.361 | 0.60 |

Reading: reliability is the share of a signal's variance that is stable within the speech. A signal can correlate with the target at most sqrt(reliability), whatever model uses it.

## T2 Convergent and discriminant validity (multitrait-multimethod)

**French speeches** (4941 rows). Same trait, different method (convergent) vs different trait:

| Pair | Valence-valence | Arousal-arousal | Valence-arousal (cross) |
|---|---|---|---|
| NRC (organisers) / FAN | +0.14 | +0.10 | 0.07 |
(FAN within-method r is inflated: valence and arousal share the same evidence weight hits/(hits+5).)

Within-method valence-arousal |r|: NRC (organisers) 0.23, FAN 0.62
Mean convergent r = +0.12; mean cross-trait |r| = 0.07

**English speeches** (5059 rows). Same trait, different method (convergent) vs different trait:

| Pair | Valence-valence | Arousal-arousal | Valence-arousal (cross) |
|---|---|---|---|
| NRC (organisers) / EmoBank | +0.45 | +0.11 | 0.02 |


Within-method valence-arousal |r|: NRC (organisers) 0.06, EmoBank 0.06
Mean convergent r = +0.28; mean cross-trait |r| = 0.02


## T3 Valence-arousal relation: linear and U-shaped parts

Arousal (standardised) regressed on valence and valence^2. A positive quadratic term means both very negative and very positive items are more aroused.

| Data | Level | n | Linear slope | Quadratic term | R2 linear | R2 with quadratic |
|---|---|---|---|---|---|---|
| FAN human ratings | word | 1028 | +0.40 | +0.45 | 0.051 | 0.453 |
| EmoBank human ratings | sentence | 10061 | +0.10 | +0.25 | 0.001 | 0.224 |
| NRC (organisers), >= 5 hits | speech | 7903 | +0.04 | +0.03 | 0.001 | 0.004 |

![valence-arousal](t3_valence_arousal.png)

## T4 Identical texts

| Chamber | Rows | Share of rows whose exact text occurs elsewhere |
|---|---|---|
| assemblee | 2443 | 16.8% |
| senat | 2498 | 25.2% |
| uk_commons | 2613 | 2.3% |
| us_congress | 2446 | 2.2% |
| all | 10000 | 11.5% |

Most repeated: "Quel est l'avis du Gouvernement ?" (215); "Quel est l'avis de la commission ?" (195); "Will the hon. Gentleman give way?" (26); "La parole est à M. le rapporteur." (25); "Favorable." (23)

Organiser features that vary between copies of the same text: **0 of 189**.

Distinct texts: 9013 for 10000 rows (effective sample 90% of rows).

## T8 Known groups

Signal tested: organiser NRC means (no predictions for these ids). Difference in standardised units between the group and the rest of its language, with 95% interval.

| Group | Expected | n | Valence diff | Arousal diff |
|---|---|---|---|---|
| applause cue | V+ A+ | 23 | +0.30 [+0.13, +0.48] | +0.40 [+0.23, +0.58] |
| laughter cue | V+ | 3 | n/a | n/a |
| interruption cue | A+ | 5 | -1.08 [-2.06, -0.10] | -0.60 [-1.70, +0.49] |
| exclamation present | A+ | 1173 | +0.31 [+0.22, +0.40] | +0.22 [+0.16, +0.28] |
| procedural formula | A- (neutral) | 1347 | -0.45 [-0.50, -0.40] | -0.49 [-0.57, -0.41] |
| question present | ? | 2256 | -0.11 [-0.15, -0.07] | +0.22 [+0.18, +0.26] |
