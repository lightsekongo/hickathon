"""Fit the live predictor: distil our final leaderboard files into one ridge model per target.

    python -m experiments.live.train \
        --x "$HOME/Desktop/Hi!/x_test_final.csv" \
        --valence outputs/blend/valence_final.csv \
        --arousal outputs/blend/arousal_lang_final.csv \
        --emobank "$HOME/Desktop/Hi!/emobank.csv" \
        --out models/live_predictor.joblib

Steps
-----
1. Join the test features with our two final files (372,812 rows; pseudo-targets = our predictions).
2. Build the design: TF-IDF word 1-2-grams of the text, the organiser features (median-imputed,
   standardised, missing indicators), chamber dummies, chamber x length and length^2, EmoBank
   valence/arousal (trained from scratch, English speeches, chunk-weighted), French x key features.
3. Hold out 10% of the rows, grouped by normalised text (copies of a text stay on one side), choose
   the ridge penalty on it, and report the fidelity corr(distilled, final) on held-out rows.
   Expected live score ~ public score x fidelity (exact if the part we fail to reproduce is noise).
4. Refit on all rows and save everything to one joblib file.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .model import TARGETS, EmoBankScorer, LivePredictor, numeric_columns

KEY = ["nrc_V_mean", "nrc_A_mean", "nrc_hit_count_log", "log_n_words", "exclamation_density",
       "question_density", "ctx_lexical_emotional_magnitude_mean", "nrc_V_mean_abs_neutral",
       "nrc_A_mean_abs_neutral", "native_applause_cue"]
PUBLIC = {"valence": 0.53, "arousal": 0.67}


def norm_text(s):
    return s.fillna("").astype(str).str.lower().str.replace(r"[^\w]+", " ", regex=True).str.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x", required=True)
    ap.add_argument("--valence", required=True)
    ap.add_argument("--arousal", required=True)
    ap.add_argument("--emobank", required=True)
    ap.add_argument("--out", default="models/live_predictor.joblib")
    ap.add_argument("--max-features", type=int, default=200_000)
    ap.add_argument("--alphas", type=float, nargs="+", default=[1.0, 3.0, 10.0, 30.0])
    ap.add_argument("--dense-weight", type=float, default=1.0,
                    help="scale of the dense block relative to TF-IDF (ridge penalty balance)")
    ap.add_argument("--rows", type=int, default=0, help="use only the first N rows (quick test)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    t0 = time.time()
    from scipy import sparse
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge

    head = pd.read_csv(args.x, nrows=0).columns.tolist()
    df = pd.read_csv(args.x, nrows=args.rows or None, dtype={"clean_text": str}, keep_default_na=False,
                     na_values=[""], low_memory=False)
    df["clean_text"] = df["clean_text"].fillna("")
    for t, path in (("valence", args.valence), ("arousal", args.arousal)):
        p = pd.read_csv(path)
        df = df.merge(p.rename(columns={p.columns[1]: "y_" + t}), on="id", how="inner")
    print(f"rows with both final predictions: {len(df):,}  ({time.time() - t0:.0f}s)")

    P = LivePredictor()
    P.num_cols = [c for c in numeric_columns(head) if c in df and pd.api.types.is_numeric_dtype(df[c])]
    Xn = df[P.num_cols].to_numpy(float)
    P.medians = np.nanmedian(Xn, axis=0)
    P.medians = np.where(np.isnan(P.medians), 0.0, P.medians)
    Xf = np.where(np.isnan(Xn), P.medians, Xn)
    P.mu, P.sd = Xf.mean(0), Xf.std(0)
    P.sd = np.where(P.sd < 1e-12, 1.0, P.sd)
    P.miss_keep = np.flatnonzero(np.isnan(Xn).any(0))
    P.key_idx = np.array([P.num_cols.index(k) for k in KEY if k in P.num_cols], int)
    L = df["log_n_words"].astype(float)
    P.L_med, P.L_mu, P.L_sd = float(L.median()), float(L.mean()), float(L.std())
    P.dense_weight = args.dense_weight
    del Xn, Xf

    print("training EmoBank-from-scratch ...")
    P.emobank = EmoBankScorer().fit(args.emobank)
    print("  held-out r on EmoBank test split:", {k: round(v, 2) for k, v in P.emobank.heldout_r.items()})
    texts = df["clean_text"].astype(str).tolist()
    emo = P.emobank.score(texts, df["source"].tolist())
    P.e_mu, P.e_sd = emo.mean(0), np.where(emo.std(0) < 1e-12, 1, emo.std(0))
    print(f"  EmoBank scored ({time.time() - t0:.0f}s)")

    P.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=args.max_features,
                              sublinear_tf=True, dtype=np.float32)
    T = P.tfidf.fit_transform(texts)
    D = P.dense(df, emo)
    X = sparse.hstack([T, sparse.csr_matrix(D * P.dense_weight)]).tocsr()
    print(f"design: {X.shape[0]:,} rows x {X.shape[1]:,} columns ({time.time() - t0:.0f}s)")

    # grouped hold-out: all copies of a normalised text on the same side
    g = pd.util.hash_pandas_object(norm_text(df["clean_text"]), index=False).to_numpy()
    hold = (g % 10) == (args.seed % 10)
    print(f"hold-out rows: {hold.sum():,} ({hold.mean():.1%}), grouped by normalised text")

    P.models, P.raw_mu, P.raw_sd, P.out_mu, P.out_sd, P.fidelity, P.alpha = {}, {}, {}, {}, {}, {}, {}
    for t in TARGETS:
        y = df["y_" + t].to_numpy(float)
        best = None
        for a in args.alphas:
            m = Ridge(alpha=a, solver="auto").fit(X[~hold], y[~hold])
            r = float(np.corrcoef(m.predict(X[hold]), y[hold])[0, 1])
            print(f"  {t:8s} alpha {a:>5}: held-out corr with final = {r:.4f}")
            if best is None or r > best[1]:
                best = (a, r)
        a, r = best
        m = Ridge(alpha=a).fit(X, y)
        raw = m.predict(X)
        P.models[t], P.alpha[t], P.fidelity[t] = m, a, r
        P.raw_mu[t], P.raw_sd[t] = float(raw.mean()), float(raw.std())
        P.out_mu[t], P.out_sd[t] = float(y.mean()), float(y.std())
        by_src = {s: round(float(np.corrcoef(m.predict(X[hold & (df.source == s).to_numpy()]),
                                             y[hold & (df.source == s).to_numpy()])[0, 1]), 3)
                  for s in df.source.unique() if (hold & (df.source == s).to_numpy()).sum() > 30}
        print(f"  {t}: alpha {a}, fidelity {r:.4f} (by chamber {by_src}); expected live CCC about "
              f"{PUBLIC[t]} x {r:.3f} = {PUBLIC[t] * r:.3f} if the unreproduced part is noise")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(P, out, compress=3)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
