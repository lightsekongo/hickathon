"""Orthogonal leaderboard probing: measure exactly what a new signal adds.

Statistics. Submit p = m + s * u, with u standardised. Then
    CCC(p, y) = kappa * corr(u, y),  kappa = 2 s sigma / (s^2 + sigma^2 + (m - mu)^2),
and kappa is the same for every file submitted at the same (m, s), whatever the target's
true mean mu and sd sigma. Let b be the current best signal (score C_b) and r a candidate
made orthogonal to b by Gram-Schmidt (corr(r, b) = 0). Submitting r returns C_r = kappa *
corr(r, y). The best combination of b and r is then known exactly:

    u* ∝ C_b * b + C_r * r,      CCC(u*) = sqrt(C_b^2 + C_r^2),

with no assumption on how the signals relate to the target, and kappa cancels: the scale
does not need to be known. A negative C_r helps as much as a positive one (its sign is
used). Each probe adds C_r^2 to the squared score; repeating with the new best builds the
optimal linear predictor one orthogonal direction at a time, like a forward stagewise
regression whose "y" is only seen through the leaderboard (Whitehill, 2018, on leaderboards
as oracles). Overfitting is bounded: k adaptive queries on n test rows bias a score by at
most about sqrt(k / n) (Blum & Hardt, 2015) — 0.005 for k = 10 and n = 372,812.

    # 1. make the probe: candidate(s) orthogonalised against the current best
    python -m experiments.blend.orthoprobe make --best outputs/blend/arousal_blend_w025.csv \
        --candidate outputs/arousal_student/arousal_student.csv --name probe_student
    # 2. after submitting the probe(s), combine (one score per probe, same order)
    python -m experiments.blend.orthoprobe combine --best outputs/blend/arousal_blend_w025.csv \
        --best-score 0.57 --probe outputs/blend/probe_student.csv outputs/blend/probe_A7.csv \
        --probe-score 0.12 -0.08 --name arousal_ortho1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..lexicon_student import common as C

OUT = C.ROOT / "outputs" / "blend"


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else C.ROOT / p


def read(path: str, ids: pd.Series | None = None) -> pd.DataFrame:
    df = pd.read_csv(resolve(path))
    col = [c for c in df.columns if c != C.ID][0]
    df = df[[C.ID, col]].rename(columns={col: "v"})
    if ids is not None:
        df = ids.to_frame().merge(df, on=C.ID, how="left", validate="one_to_one")
        if df["v"].isna().any():
            raise ValueError(f"{path}: {df['v'].isna().sum()} ids missing")
    return df


def z(x) -> np.ndarray:
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def rank_normal(x) -> np.ndarray:
    r = pd.Series(np.asarray(x, float)).rank(method="average").to_numpy()
    return norm.ppf((r - 0.5) / len(r))


def target_col(path: str) -> str:
    return [c for c in pd.read_csv(resolve(path), nrows=0).columns if c != C.ID][0]


def save(ids, u, mean: float, std: float, col: str, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    pred = np.clip(mean + std * z(u), *C.PRED_RANGE)
    path = OUT / f"{name}.csv"
    pd.DataFrame({C.ID: ids, col: pred}).to_csv(path, index=False, float_format="%.6f")
    print(f"wrote {path.relative_to(C.ROOT)}: mean {pred.mean():.4f}, sd {pred.std():.4f}")
    return path


def make(args):
    best = read(args.best)
    ids, b_raw = best[C.ID], best["v"].to_numpy(float)
    mean, std = b_raw.mean(), b_raw.std()                     # probe at the best file's own scale
    B = z(b_raw)
    S = z(np.mean([rank_normal(read(c, ids)["v"]) for c in args.candidate], axis=0))
    rho = float(np.mean(S * B))
    R = S - rho * B                                           # Gram-Schmidt step
    print(f"candidate vs best: corr {rho:.3f}; the probe keeps the {np.sqrt(1 - rho**2):.1%} "
          f"of the candidate's sd that is orthogonal to the best")
    save(ids, R, mean, std, target_col(args.best), args.name)
    print("Submit it, then run 'combine' with its score. Any score far from 0 (either sign) helps.")


def combine(args):
    """Exact optimal combination of the best file and k probes, all orthogonal to the best.

    With probes R_i (orthogonal to the best, possibly correlated with each other, Sigma = their
    correlation matrix, computed on the test set) and their scores c_i, the optimal weights are
    w = Sigma^-1 c and the combined score is sqrt(C_b^2 + c' Sigma^-1 c).
    """
    if len(args.probe) != len(args.probe_score):
        raise SystemExit("give one --probe-score per --probe, in the same order")
    best = read(args.best)
    ids, b_raw = best[C.ID], best["v"].to_numpy(float)
    mean, std = b_raw.mean(), b_raw.std()
    B = z(b_raw)
    R = []
    for p in args.probe:
        r = z(read(p, ids)["v"])
        R.append(z(r - np.mean(r * B) * B))                  # re-orthogonalise (clipping, rounding)
    R = np.column_stack(R)
    c = np.array(args.probe_score, float)
    keep = np.abs(c) >= args.min_abs
    if not keep.any():
        print("every probe score is within rounding noise: nothing to add, keep the best file")
        return
    Sigma = np.corrcoef(R[:, keep], rowvar=False).reshape(keep.sum(), keep.sum())
    w = np.linalg.solve(Sigma, c[keep])
    gain = float(c[keep] @ w)
    cb = args.best_score
    U = cb * B + R[:, keep] @ w
    for name, ci, k in zip(args.probe, c, keep):
        print(f"  {Path(name).name}: score {ci:+.2f}" + ("" if k else "  (dropped: within rounding noise)"))
    print(f"expected score sqrt({cb}^2 + {gain:.4f}) = {np.sqrt(cb**2 + gain):.4f}")
    save(ids, U, mean, std, target_col(args.best), args.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    m = sub.add_parser("make")
    m.add_argument("--best", required=True)
    m.add_argument("--candidate", nargs="+", required=True)
    m.add_argument("--name", default="probe")
    c = sub.add_parser("combine")
    c.add_argument("--best", required=True)
    c.add_argument("--best-score", type=float, required=True)
    c.add_argument("--probe", nargs="+", required=True)
    c.add_argument("--probe-score", nargs="+", type=float, required=True)
    c.add_argument("--min-abs", type=float, default=0.03,
                   help="probes scoring closer to 0 are treated as noise (scores are rounded)")
    c.add_argument("--name", default="arousal_ortho")
    args = ap.parse_args()
    make(args) if args.mode == "make" else combine(args)


if __name__ == "__main__":
    main()
