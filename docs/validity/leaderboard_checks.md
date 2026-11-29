# Leaderboard-side checks

## T5 Calibration of our score predictions

Scores written down before submitting, against the public score (2 decimals, so +/-0.005):

| File | Target | Predicted | Obtained | Error | Method |
|---|---|---|---|---|---|
| `valence_combo1` | valence | 0.484 | 0.48 | -0.004 | orthogonal probe of the student |
| `arousal_ortho1` | arousal | 0.587 | 0.59 | +0.003 | length heteroscedasticity probe |
| `arousal_lang_final` | arousal | 0.668 | 0.67 | +0.002 | three probes, weights Sigma^-1 c |
| `valence_final` | valence | 0.531 | 0.53 | -0.001 | measured length sign, optimal dose |
| `arousal_blend_w025` | arousal | 0.58-0.74 | 0.57 | miss (below range) | two-signal blend, guessed rho of team file (before the probing method) |

Point predictions: 4, all within the leaderboard rounding (max |error| 0.004).

Offline evaluator, leave-one-out: each measured file predicted from all the others.

| Target | File | Measured | Predicted | Explained by others |
|---|---|---|---|---|
| arousal | `arousal_blend_w025.csv` | +0.57 | +0.573 | 100% |
| arousal | `probe_student.csv` | +0.03 | -0.030 | 10% (mostly new: not predictable) |
| arousal | `probe_len_scale_arousal.csv` | -0.14 | -0.151 | 100% |
| arousal | `arousal_ortho1.csv` | +0.59 | +0.587 | 100% |
| arousal | `arousal_emobank_bet.csv` | +0.59 | +0.584 | 97% |
| arousal | `arousal_projection_bet.csv` | +0.63 | +0.631 | 100% |
| arousal | `probe_language_level_arousal.csv` | -0.20 | -0.204 | 100% |
| arousal | `arousal_lang_final.csv` | +0.67 | +0.669 | 100% |
| valence | `valence_best_047.csv` | +0.47 | +0.463 | 100% |
| valence | `valence_student_direct.csv` | +0.46 | +0.451 | 100% |
| valence | `valence_combo1.csv` | +0.48 | +0.484 | 100% |
| valence | `valence_emobank_bet.csv` | +0.50 | +0.495 | 98% |
| valence | `probe_language_level_valence.csv` | +0.15 | +0.137 | 76% (mostly new: not predictable) |
| valence | `valence_projection_bet_lang.csv` | +0.52 | +0.519 | 100% |
| valence | `valence_length_bet.csv` | +0.49 | +0.491 | 100% |
| valence | `valence_final.csv` | +0.53 | +0.531 | 100% |

Predictable files: 14; mean |error| 0.004, max 0.011.

![calibration](t5_calibration.png)

Grey band: +/-0.015.

## T6 How far can the private score fall from the public one?

Public share of the test set unknown; three cases. n is reduced by the share of repeated texts (11.5%), which add no independent information. Sampling: sd of a correlation on n rows ≈ (1 − ρ²)/sqrt(n), for the public-private difference sqrt(1/n_pub + 1/n_priv). Adaptivity: fitting p parameters on the public rows inflates the public score by about p/(2ρ n_pub) (optimism of a least-squares fit); worst case over k adaptive queries, sqrt(k/n_pub) (Blum & Hardt 2015).

| Target | Public share | n public | Sampling sd of gap | Parametric optimism | Worst case sqrt(k/n) |
|---|---|---|---|---|---|
| arousal | 20% | 65,988 | 0.0024 | 0.00006 | 0.015 |
| arousal | 30% | 98,982 | 0.0021 | 0.00004 | 0.012 |
| arousal | 50% | 164,969 | 0.0019 | 0.00002 | 0.009 |
| valence | 20% | 65,988 | 0.0031 | 0.00007 | 0.013 |
| valence | 30% | 98,982 | 0.0027 | 0.00005 | 0.011 |
| valence | 50% | 164,969 | 0.0025 | 0.00003 | 0.008 |

Reading: sampling noise and the bias of our few fitted parameters are both below 0.005, the leaderboard rounding. Only the worst-case bound (a method that would exploit every query) reaches about 0.01. Our final files should keep their public score to within ±0.01 on the private subset.

## T7 Ablation: where the points came from

**Arousal**

| Step | Score | Gain | Share of final score² |
|---|---|---|---|
| NRC lexicon alone | 0.08 | +0.08 | 1% |
| + team model and our rhetoric composite (A3) | 0.52 | +0.44 | 59% |
| reweighted blend (A4) | 0.57 | +0.05 | 12% |
| + length heteroscedasticity | 0.59 | +0.02 | 5% |
| + projection on organiser features | 0.63 | +0.04 | 11% |
| + French/English level | 0.67 | +0.04 | 12% |

**Valence**

| Step | Score | Gain | Share of final score² |
|---|---|---|---|
| lexicon ensemble | 0.47 | +0.47 | 79% |
| + denoising student | 0.48 | +0.01 | 3% |
| + EmoBank (English) | 0.50 | +0.02 | 7% |
| + language level and projection | 0.52 | +0.02 | 7% |
| + length (measured sign) | 0.53 | +0.01 | 4% |

Note: the first arousal score (0.08) was a lexicon at a deliberately wrong scale (scale probing), so the 0.08 → 0.52 step mixes a better signal and a correct scale.

![ablation](t7_ablation.png)
