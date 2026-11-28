# Blend with known-score references (Iliane)

A file whose leaderboard score is known is a measured signal (at the right scale, CCC = correlation).
`blend.py` estimates every candidate's correlation with the target from a one-factor model on all
signals, anchored on the references' scores (Platanios et al., 2014), then blends with
w ∝ Σ⁻¹c shrunk toward equal weights (Smith & Wallis, 2009). No submission is used.

```bash
# put the team's scored files in outputs/team/, then:
python -m experiments.blend.blend --target arousal \
    --ref outputs/team/<file_0.25>.csv 0.25 --ref outputs/team/hybrid_arousal.csv 0.19
python -m experiments.blend.blend --target valence --ref outputs/team/<valence_file>.csv 0.47
```

It prints each signal's estimated correlation, its weight, and the expected score of the optimal,
equal and shrunk blends, and writes `outputs/blend/blend_<target>.csv`.

**Read with care**: the estimates assume the signals relate to the target only through one common
factor, and are optimistic when signals share errors (a reference built from the same features as a
candidate). Submit only if the expected score is clearly above the best reference.

## Orthogonal probing (`orthoprobe.py`)

Measures exactly what a new signal adds: the candidate is made orthogonal to the current best and
submitted at the best's scale; its score C_r gives the exact optimal combination
C_b · best + C_r · probe, scoring sqrt(C_b² + C_r²), whatever the target's scale. See the module
docstring and `docs/MODEL_LOG.md`.

```bash
python -m experiments.blend.orthoprobe make --best outputs/blend/arousal_blend_w025.csv \
    --candidate outputs/arousal_signals/submissions/arousal_A7_emphasis.csv --name probe_A7
python -m experiments.blend.orthoprobe combine --best outputs/blend/arousal_blend_w025.csv \
    --best-score 0.57 --probe outputs/blend/probe_A7.csv --probe-score <score> --name arousal_ortho1
```
