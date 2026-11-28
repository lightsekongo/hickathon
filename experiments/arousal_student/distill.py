"""Distil the arousal composite into a text model (noisy-student self-training).

The core arousal composite (V-shaped intensity A1 + emotive rhetoric A3 + emotion-reason
axis A5) lifted the arousal score from 0.25 to 0.52 inside a blend. Here it becomes a
teacher: a Ridge on TF-IDF of the speech text learns to reproduce it, out of fold, with
folds grouped by normalised text (Xie et al., 2020; Ratner et al., 2017). The student
pools evidence over similar speeches, which smooths the teacher's noise and covers
speeches where the teacher's markers are absent.

Outputs, all at the probed arousal scale (0.52 / 0.07), in outputs/arousal_student/:
    arousal_student.csv            the student alone
    arousal_core_student.csv       teacher and student, equal weights
    arousal_blend_w025_student.csv 25% team file + 75% (teacher + student), the next
                                   step after arousal_blend_w025.csv
and the agreement between teacher and student in results/.

    python -m experiments.arousal_student.distill --team outputs/team/hybrid_arousal.csv
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from ..lexicon_student import common as C

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = C.ROOT / "outputs" / "arousal_student"
SIGNALS = C.ROOT / "outputs" / "arousal_signals" / "submissions"
CORE = ["A1_vshape", "A3_rhetoric", "A5_emotion_axis"]
T0 = time.time()


def stamp(msg: str) -> None:
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def rank_normal(x) -> np.ndarray:
    r = pd.Series(np.asarray(x, float)).rank(method="average").to_numpy()
    return norm.ppf((r - 0.5) / len(r))


def z(x) -> np.ndarray:
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def read_col(path: Path, ids: pd.Series) -> np.ndarray:
    df = pd.read_csv(path)
    col = [c for c in df.columns if c != C.ID][0]
    s = ids.to_frame().merge(df[[C.ID, col]], on=C.ID, how="left", validate="one_to_one")[col]
    if s.isna().any():
        raise ValueError(f"{path.name}: {s.isna().sum()} ids missing")
    return s.to_numpy(float)


def write(ids, score, name: str, out: Path) -> None:
    mean, std = C.PROBED_SCALE["A"]
    pred = C.to_scale(score, mean, std)
    pd.DataFrame({C.ID: ids, C.AROUSAL: pred}).to_csv(out / name, index=False, float_format="%.6f")
    print(f"  wrote {name}: mean {pred.mean():.4f}, std {pred.std():.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--team", default=None, help="team arousal file to blend with (25%)")
    ap.add_argument("--team-weight", type=float, default=0.25)
    ap.add_argument("--max-features", type=int, default=300_000)
    ap.add_argument("--alphas", default="0.3,1,3,10")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    df = C.load_x(C.X_TEST, columns=[], with_text=True)
    tpl = pd.read_csv(C.Y_TEST_TEMPLATE, usecols=[C.ID])
    df = tpl.merge(df, on=C.ID, how="left", validate="one_to_one")
    ids = df[C.ID]
    teacher = z(np.mean([rank_normal(read_col(SIGNALS / f"arousal_{c}.csv", ids)) for c in CORE], axis=0))
    stamp(f"{len(df):,} speeches; teacher = mean of {CORE}")

    X = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.5, max_features=args.max_features,
                        sublinear_tf=True, dtype=np.float32).fit_transform(df[C.TEXT])
    folds = C.make_folds(df)
    group_size = df.groupby(C.TEXT)[C.ID].transform("size").to_numpy(float)
    w = 1.0 / group_size                                       # each distinct text counts once
    stamp(f"TF-IDF {X.shape}; 5 folds grouped by text")

    alphas = [float(a) for a in args.alphas.split(",")]
    va0, tr0 = folds == 0, folds != 0
    scores = {}
    for a in alphas:
        p = Ridge(alpha=a, solver="sparse_cg", max_iter=300, tol=1e-4).fit(
            X[tr0], teacher[tr0], sample_weight=w[tr0]).predict(X[va0])
        scores[a] = float(np.corrcoef(p, teacher[va0])[0, 1])
    alpha = max(scores, key=scores.get)
    student = np.zeros(len(df))
    for f in np.unique(folds):
        va, tr = folds == f, folds != f
        student[va] = Ridge(alpha=alpha, solver="sparse_cg", max_iter=300, tol=1e-4).fit(
            X[tr], teacher[tr], sample_weight=w[tr]).predict(X[va])
    r_ts = float(np.corrcoef(student, teacher)[0, 1])
    stamp(f"alpha {alpha} (fold-0 corr with teacher {scores}); out-of-fold corr student-teacher {r_ts:.3f}")

    core_student = z(z(teacher) + z(student))
    write(ids, student, "arousal_student.csv", OUT)
    write(ids, core_student, "arousal_core_student.csv", OUT)
    info = {"alpha": alpha, "alpha_scores": scores, "corr_student_teacher": r_ts}
    if args.team:
        team_path = C.ROOT / args.team if not Path(args.team).is_absolute() else Path(args.team)
        team = z(read_col(team_path, ids))
        wt = args.team_weight
        final = wt * team + (1 - wt) * core_student
        write(ids, final, "arousal_blend_w025_student.csv", OUT)
        info.update({"team_file": team_path.name, "team_weight": wt,
                     "corr_final_vs_team": float(np.corrcoef(final, team)[0, 1]),
                     "corr_final_vs_teacher_blend": float(np.corrcoef(
                         final, wt * team + (1 - wt) * teacher)[0, 1])})
    (RESULTS / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    stamp("done")


if __name__ == "__main__":
    main()
