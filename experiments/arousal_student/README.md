# Arousal student (Iliane)

Noisy-student distillation of the core arousal composite (A1 V-shaped intensity + A3 emotive
rhetoric + A5 emotion–reason axis) into a Ridge on TF-IDF of the text, out of fold with folds
grouped by normalised text (Xie et al., 2020). See `docs/MODEL_LOG.md`.

```bash
python -m experiments.arousal_signals.signals          # first: the teacher's signals
python -m experiments.arousal_student.distill --team outputs/team/hybrid_arousal.csv
```

Outputs in `outputs/arousal_student/` (probed scale 0.52 / 0.07): `arousal_student.csv`,
`arousal_core_student.csv` (teacher + student, equal weights), `arousal_blend_w025_student.csv`
(25% team file + 75% teacher-and-student). Agreement between teacher and student in
`results/run_info.json`.
