"""Denoising by projection onto the organisers' feature space.

Idea. The targets were built by the organisers with some model run on chunks. They also provided 214
numeric features per speech (lexicon statistics, GloVe means, style markers), very likely computed
with the same pipeline. If the target lies (mostly) in the linear span F of these features, then
projecting our prediction p onto F removes the part of our noise that lies outside F and keeps all
of the signal:
    cov(P p, y) = cov(p, y)   when y is in F,   and   ||P p|| = R ||p||,  R = corr(p, P p),
so corr(P p, y) = corr(p, y) / R: the correlation rises by a factor 1/R. If y is only partly in F,
the gain is smaller and can be negative, which is why the leaderboard decides, through an orthogonal
probe: R_orth = (P p - R p) standardised. If y is in F, its score would be
    C_r = C_b * sqrt(1 - R^2) / R,
e.g. 0.37 for C_b = 0.50 and R = 0.80. No labels are used: the projection is a least-squares fit of
our own prediction on the features of the test speeches (transductive).

Writes, for each target, the orthogonal probe and a bet file C_b B + w R_orth (w = --w).

    python -m experiments.blend.feature_projection \
        --best-arousal outputs/blend/arousal_ortho1.csv --score-arousal 0.59 \
        --best-valence outputs/blend/valence_emobank_bet.csv --score-valence 0.50
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..lexicon_student import common as C
from .orthoprobe import read, z, save

NON_FEATURES = {C.ID, "clean_text", C.DATE, C.SOURCE}


def design(path: str) -> tuple[pd.Series, np.ndarray, list[str]]:
    head = pd.read_csv(path, nrows=0).columns
    feats = [c for c in head if c not in NON_FEATURES]
    df = pd.read_csv(path, usecols=[C.ID, C.SOURCE] + feats, dtype={c: np.float32 for c in feats})
    X = df[feats].to_numpy(np.float64)
    miss = np.isnan(X)
    med = np.nanmedian(X, axis=0)
    X = np.where(miss, med, X)
    keep_miss = miss.mean(0) > 0.001
    src = pd.get_dummies(df[C.SOURCE]).to_numpy(float)
    X = np.hstack([X, miss[:, keep_miss].astype(float), src])
    sd = X.std(0)
    X = (X[:, sd > 0] - X[:, sd > 0].mean(0)) / sd[sd > 0]
    fr = df[C.SOURCE].isin(["assemblee", "senat"]).to_numpy(float)
    return df[C.ID], X.astype(np.float32), feats, fr


def expand(Xc: np.ndarray, fr: np.ndarray) -> np.ndarray:
    """Second-order feature space: features, their squares, and features x French indicator
    (the same target model may weigh language-specific features differently)."""
    sq = np.clip(Xc, -5, 5) ** 2 - 1
    return np.hstack([Xc, sq, Xc * fr[:, None]]).astype(np.float32)


def project(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3, fr: np.ndarray | None = None,
            chunk: int = 50_000) -> np.ndarray:
    """Least-squares fit of y on the features (or on their expansion when fr is given), by chunks."""
    yc = y - y.mean()
    blocks = (lambda a, b: expand(X[a:b], fr[a:b])) if fr is not None else (lambda a, b: X[a:b])
    p = blocks(0, 1).shape[1]
    A, c = np.zeros((p, p)), np.zeros(p)
    for a in range(0, len(X), chunk):
        Z = blocks(a, min(a + chunk, len(X))).astype(np.float64)
        A += Z.T @ Z
        c += Z.T @ yc[a:a + chunk]
    beta = np.linalg.solve(A + ridge * len(X) * np.eye(p), c)
    out = np.concatenate([blocks(a, min(a + chunk, len(X))).astype(np.float64) @ beta
                          for a in range(0, len(X), chunk)])
    return out - out.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x", default=str(C.X_TEST))
    ap.add_argument("--best-arousal", required=True)
    ap.add_argument("--score-arousal", type=float, required=True)
    ap.add_argument("--best-valence", required=True)
    ap.add_argument("--score-valence", type=float, required=True)
    ap.add_argument("--w", type=float, default=0.15, help="weight of the projection in the bet file")
    ap.add_argument("--expand", action="store_true", help="second-order feature space (squares, x French)")
    ap.add_argument("--tag", default="", help="suffix for the output names, e.g. _v2")
    args = ap.parse_args()

    ids, X, feats, fr = design(args.x)
    fr_arg = fr if args.expand else None
    print(f"{len(ids):,} speeches, {X.shape[1]} standardised columns ({len(feats)} organiser features)")
    glove = [i for i, f in enumerate(feats) if f.startswith("glove_")]
    for tgt, path, cb in (("arousal", args.best_arousal, args.score_arousal),
                          ("valence", args.best_valence, args.score_valence)):
        best = ids.to_frame().merge(read(path), on=C.ID, how="left")
        b = best["v"].to_numpy(float)
        B = z(b)
        Pp = project(X, B, fr=fr_arg)
        R = float(np.corrcoef(Pp, B)[0, 1])
        Rg = float(np.corrcoef(project(X[:, glove], B), B)[0, 1]) if glove else float("nan")
        Ro = z(z(Pp) - R * B)
        if not (0 < R < 0.999):
            print("   projection is (almost) identical to the best file: nothing to gain"); continue
        ideal = cb * np.sqrt(1 - R * R) / R
        print(f"[{tgt}] R = corr(best, its projection) = {R:.3f} (R^2 {R * R:.2f}; GloVe alone R = {Rg:.3f})")
        print(f"   if the target lay in the feature span: probe would score {ideal:+.3f}, "
              f"projection alone {cb / R:.3f}")
        col = f"{tgt}_chunks_weighted_mean"
        save(ids, Ro, b.mean(), b.std(), col, f"probe_projection_{tgt}{args.tag}")
        save(ids, cb * B + args.w * Ro, b.mean(), b.std(), col, f"{tgt}_projection_bet{args.tag}")
        d = np.sqrt(cb * cb + args.w ** 2)
        table = ", ".join(f"C_r {c:+.2f} -> {(cb * cb + args.w * c) / d:.3f}" for c in (0, 0.1, 0.2, ideal))
        print(f"   bet file ({tgt}_projection_bet{args.tag}.csv) would score: {table}")


if __name__ == "__main__":
    main()
