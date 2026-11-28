"""Lexicon student: weak supervision from the NRC lexicon, without any label.

Idea
----
The organisers' lexicon means (nrc_V_mean, nrc_A_mean) are noisy pseudo-labels:
a mean over n words has noise sd sigma / sqrt(n), larger than the true spread
between speeches even at n = 20 (see results/eda/summary.md). A "student" model
learns to predict the lexicon score from an independent view of each speech
(its original-language text and its non-lexicon features). Its prediction:

- averages away the word-sampling noise (it pools evidence over similar speeches);
- covers speeches with no lexicon word (hard-coded 0.5 in the features);
- yields an interpretable political lexicon (the Ridge word weights).

The student and the lexicon are then combined per speech by an empirical-Bayes
posterior mean: the more lexicon words a speech has, the more its own lexicon
mean counts.

Pipeline
--------
1. Load a random sample of train plus all of test (no label is used, so the test
   texts can be learnt from: this is transductive, not leakage).
2. Preprocess: text groups (normalised text hash), duplicate counts, lexicon hit
   counts, year, source; folds grouped by text and stratified by source over the
   union of train and test, so a text and its copies are always held out together.
3. Noise model per cell (source x length quintile): sigma^2 within speeches,
   tau^2 between speeches (empirical Bayes).
4. Pseudo-label weights: precision 1 / (tau^2 + sigma^2 / n), times 1 / duplicate
   count, so each distinct text counts once. Speeches with no lexicon word get 0.
5. Out-of-fold student: Ridge on TF-IDF of the text, HistGradientBoosting on the
   non-lexicon features (families A, D, F, G + year + source). Lexicon-derived
   columns (nrc_*, ctx_*) are excluded from the inputs, so the student is an
   independent view.
6. Blend Ridge and boosting, then the empirical-Bayes posterior with the lexicon.
7. Evaluate without labels (see below), write signals, top words and a submission.

Evaluation without labels
-------------------------
Held-out folds only, on reliable speeches (20+ lexicon words, each distinct text
counted once): Pearson correlation and RMSE of each student signal against the
lexicon mean. This measures how well the student reproduces the lexicon from an
independent view; it cannot measure agreement with the hidden targets. A
noise-corrected correlation is not reported: the lexicon "noise" (which words a
speech happens to use) is a function of the text, so a text model can learn it,
and the independence such a correction needs does not hold. Only the
leaderboard measures the real targets.

    python -m experiments.lexicon_student.student --train-frac 0.2
    python -m experiments.lexicon_student.student --v-scale 0.485 0.082
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from . import common as C
from .common import add_time_features, load_x, make_folds, text_group, to_scale

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "student"
SIGNALS = C.OUTPUT_DIR / "signals"
RELIABLE = 20
TARGET_OF = {"V": C.VALENCE, "A": C.AROUSAL}
LEXC = ["nrc_V_mean", "nrc_V_std", "nrc_A_mean", "nrc_A_std", "nrc_hit_count_log"]
T0 = time.time()


def stamp(msg: str) -> None:
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


# --- 1-2. Load and preprocess ------------------------------------------------

def load_union(train_frac: float) -> pd.DataFrame:
    feats = [c for c in C.read_header(C.X_TEST) if c not in C.META_COLS]
    tab = [c for c in feats if not c.startswith(("nrc_", "ctx_"))]
    cols = tab + LEXC
    parts = []
    if train_frac > 0:
        parts.append(load_x(C.X_TRAIN, columns=cols, with_text=True,
                            sample_frac=train_frac).assign(is_test=0))
    parts.append(load_x(C.X_TEST, columns=cols, with_text=True).assign(is_test=1))
    U = pd.concat(parts, ignore_index=True)
    U[C.SOURCE] = U[C.SOURCE].astype(str)
    U = add_time_features(U)
    extra = pd.DataFrame({
        "src_code": pd.Categorical(U[C.SOURCE]).codes.astype("float32"),
        "n_hits": np.rint(np.expm1(U["nrc_hit_count_log"].astype("float64"))).astype(int),
        "group": text_group(U[C.TEXT]),
    }, index=U.index)
    U = pd.concat([U, extra], axis=1)
    U["dup"] = U.groupby("group")["group"].transform("size").astype(float)
    q = np.quantile(U["log_n_words"], [0.2, 0.4, 0.6, 0.8])
    U["cell"] = U[C.SOURCE] + "|L" + np.searchsorted(q, U["log_n_words"], side="right").astype(str)
    U["fold"] = make_folds(U)
    U.attrs["tab"] = tab
    return U


# --- 3-4. Noise model and weights -----------------------------------------------

def fit_noise(n, m, s, n_iter=50) -> dict:
    """mu, tau^2 (between speeches), sigma^2 (within) for one cell, by EB moments."""
    n, m, s = n.astype(float), m.astype(float), s.astype(float)
    ok2 = n >= 2
    sig2 = float((s[ok2] ** 2 * n[ok2]).sum() / max((n[ok2] - 1).sum(), 1))
    ok = n >= 1
    n1, m1 = n[ok], m[ok]
    mu = float(np.average(m1, weights=n1))
    tau2 = max(float(np.var(m1) - np.mean(sig2 / n1)), 1e-6)
    for _ in range(n_iter):
        w = 1.0 / (tau2 + sig2 / n1)
        mu = float(np.sum(w * m1) / np.sum(w))
        tau2 = max(float(np.sum(w * ((m1 - mu) ** 2 - sig2 / n1)) / np.sum(w)), 1e-6)
    return {"mu": mu, "tau2": tau2, "sig2": sig2}


def noise_model(U: pd.DataFrame, k: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    cells = {c: fit_noise(g["n_hits"].values, g[f"nrc_{k}_mean"].values, g[f"nrc_{k}_std"].values)
             for c, g in U.groupby("cell")}
    tab = pd.DataFrame(cells).T
    sig2 = U["cell"].map(tab["sig2"]).to_numpy()
    tau2 = U["cell"].map(tab["tau2"]).to_numpy()
    n = U["n_hits"].to_numpy(float)
    w = np.where(n > 0, 1.0 / (tau2 + sig2 / np.maximum(n, 1)), 0.0) / U["dup"].to_numpy()
    w = w / w[w > 0].mean()
    return tab, sig2, w


# --- 5. Student, out of fold -----------------------------------------------------

def tfidf(U: pd.DataFrame, max_features: int, use_char: bool):
    """TF-IDF of the original-language text. Fitted on all texts: no label is
    involved, so fitting the vocabulary on the union does not leak a target."""
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_df=0.5, max_features=max_features,
                           sublinear_tf=True, dtype=np.float32)
    X = word.fit_transform(U[C.TEXT])
    vocab = list(word.get_feature_names_out())
    if use_char:
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=10,
                               max_features=max_features, sublinear_tf=True, dtype=np.float32)
        X = sparse.hstack([X, char.fit_transform(U[C.TEXT])], format="csr")
        vocab += [f"char:{t}" for t in char.get_feature_names_out()]
    return X.tocsr(), vocab


def ridge_oof(X, y, w, folds, alphas):
    """Out-of-fold Ridge; alpha chosen on fold 0 by weighted RMSE, then used everywhere."""
    def fit(tr, alpha):
        return Ridge(alpha=alpha, solver="sparse_cg", max_iter=300, tol=1e-4).fit(
            X[tr], y[tr], sample_weight=w[tr])

    va0 = folds == 0
    tr0 = (~va0) & (w > 0)
    sc = {}
    for a in alphas:
        p = fit(tr0, a).predict(X[va0])
        m = va0 & (w > 0)
        sc[a] = float(np.sqrt(np.average((y[m] - p[w[va0] > 0]) ** 2, weights=w[m])))
    best = min(sc, key=sc.get)
    oof, coefs = np.zeros(len(y)), []
    for f in np.unique(folds):
        va, tr = folds == f, (folds != f) & (w > 0)
        model = fit(tr, best)
        oof[va] = model.predict(X[va])
        coefs.append(model.coef_)
    return oof, best, sc, np.mean(coefs, axis=0)


def hgb_oof(X, y, w, folds, max_iter):
    oof = np.zeros(len(y))
    for f in np.unique(folds):
        va, tr = folds == f, (folds != f) & (w > 0)
        model = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.1,
                                              max_leaf_nodes=63, min_samples_leaf=50,
                                              l2_regularization=1.0, early_stopping=False,
                                              random_state=C.SEED)
        model.fit(X[tr], y[tr], sample_weight=w[tr])
        oof[va] = model.predict(X[va])
    return oof


# --- 6. Empirical-Bayes posterior ------------------------------------------------

def posterior(U, m, s, sig2):
    """s + shrink (m - s), shrink = tau_s^2 / (tau_s^2 + sigma^2 / n) with tau_s^2
    the student's own error variance, estimated per cell."""
    n = U["n_hits"].to_numpy(float)
    noise = sig2 / np.maximum(n, 1)
    t2 = np.zeros(len(m))
    for c, all_idx in U.groupby("cell").indices.items():
        idx = all_idx[n[all_idx] >= 1]
        r2, nz = (m[idx] - s[idx]) ** 2, noise[idx]
        t = max(float(np.mean(r2 - nz)), 1e-6)
        for _ in range(30):
            ww = 1 / (t + nz)
            t = max(float(np.sum(ww * (r2 - nz)) / np.sum(ww)), 1e-6)
        t2[all_idx] = t
    shrink = np.where(n > 0, t2 / (t2 + noise), 0.0)
    return s + shrink * (m - s), shrink


# --- 7. Evaluation without labels ------------------------------------------------

def evaluate(name, p, m, n, w_text) -> dict:
    """Held-out agreement with the lexicon on reliable speeches."""
    rel = n >= RELIABLE
    w = w_text[rel]
    pr, mr = p[rel], m[rel]
    pc, mc = pr - np.average(pr, weights=w), mr - np.average(mr, weights=w)
    r = np.average(pc * mc, weights=w) / np.sqrt(np.average(pc ** 2, weights=w) * np.average(mc ** 2, weights=w))
    return {"signal": name, "pearson_vs_lexicon_reliable": float(r),
            "rmse_vs_lexicon_reliable": float(np.sqrt(np.average((pr - mr) ** 2, weights=w)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train-frac", type=float, default=0.2)
    ap.add_argument("--max-features", type=int, default=300_000)
    ap.add_argument("--char", action="store_true", help="add character 3-5-grams (slower)")
    ap.add_argument("--alphas", default="0.1,0.3,1,3,10")
    ap.add_argument("--hgb-iter", type=int, default=300)
    ap.add_argument("--v-scale", nargs=2, type=float, metavar=("MEAN", "STD"),
                    help="target scale; default: the probed valence scale (0.485, 0.082)")
    ap.add_argument("--a-scale", nargs=2, type=float, metavar=("MEAN", "STD"),
                    help="target scale; default: the probed arousal scale (0.52, 0.07, imprecise)")
    ap.add_argument("--name", default="student_lex.csv")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    SIGNALS.mkdir(parents=True, exist_ok=True)

    U = load_union(args.train_frac)
    tab = U.attrs["tab"] + ["year_frac", "src_code"]
    folds, n = U["fold"].to_numpy(), U["n_hits"].to_numpy(float)
    w_text = 1.0 / U["dup"].to_numpy()
    stamp(f"{len(U):,} rows ({int(U.is_test.sum()):,} test), {U.group.nunique():,} distinct texts, "
          f"{len(tab)} tabular inputs")

    X_text, vocab = tfidf(U, args.max_features, args.char)
    X_tab = U[tab].to_numpy(np.float32)
    stamp(f"TF-IDF {X_text.shape}, nnz {X_text.nnz:,}")

    alphas = [float(a) for a in args.alphas.split(",")]
    metrics, signals, info = [], {C.ID: U[C.ID].to_numpy(), "is_test": U["is_test"].to_numpy()}, {}
    for k in "VA":
        m = U[f"nrc_{k}_mean"].to_numpy(float)
        cells, sig2, w = noise_model(U, k)
        cells.to_csv(OUT / f"noise_cells_{k}.csv")

        s_r, alpha, alpha_scores, coef = ridge_oof(X_text, m, w, folds, alphas)
        stamp(f"{k}: ridge alpha {alpha} (fold-0 weighted RMSE {alpha_scores})")
        s_h = hgb_oof(X_tab, m, w, folds, args.hgb_iter)
        stamp(f"{k}: boosting done")

        grid = np.linspace(0, 1, 11)
        r_grid = [evaluate("", a * s_r + (1 - a) * s_h, m, n, w_text)["pearson_vs_lexicon_reliable"]
                  for a in grid]
        a_best = float(grid[int(np.argmax(r_grid))])
        s = a_best * s_r + (1 - a_best) * s_h
        lex, shrink = posterior(U, m, s, sig2)

        prior = U["cell"].map(cells["mu"]).to_numpy()
        rows = [evaluate("cell_mean", prior, m, n, w_text),
                evaluate("ridge_tfidf", s_r, m, n, w_text),
                evaluate("boosting_tabular", s_h, m, n, w_text),
                evaluate("student_blend", s, m, n, w_text)]
        for r in rows:
            r["target"] = k
        metrics += rows
        test = U.is_test.to_numpy() == 1
        info[k] = {"ridge_alpha": alpha, "ridge_alpha_scores": alpha_scores, "blend_ridge_weight": a_best,
                   "mean_weight_on_lexicon_test": float(shrink[test].mean()),
                   "corr_student_lexicon_test": float(np.corrcoef(s[test], m[test])[0, 1]),
                   "corr_posterior_lexicon_test": float(np.corrcoef(lex[test], m[test])[0, 1])}
        signals.update({f"lexicon_{k}": m, f"student_{k}": s, f"student_lex_{k}": lex})

        order = np.argsort(coef)
        words = pd.DataFrame({"lowers": [vocab[i] for i in order[:30]],
                              "lowers_weight": coef[order[:30]].round(5),
                              "raises": [vocab[i] for i in order[::-1][:30]],
                              "raises_weight": coef[order[::-1][:30]].round(5)})
        words.to_csv(OUT / f"top_words_{k}.csv", index=False)

    M = pd.DataFrame(metrics)[["target", "signal", "pearson_vs_lexicon_reliable",
                               "rmse_vs_lexicon_reliable"]]
    M.round(4).to_csv(OUT / "metrics.csv", index=False)
    (OUT / "run_info.json").write_text(json.dumps({**vars(args), **info,
                                                   "rows": int(len(U)), "minutes": (time.time() - T0) / 60},
                                                  indent=2))
    print(M.round(4).to_string(index=False))

    S = pd.DataFrame(signals)
    S[S.is_test == 1].drop(columns="is_test").to_csv(SIGNALS / "student_signals_test.csv.gz",
                                                       index=False, float_format="%.6f")
    T = S[S.is_test == 1]
    preds = {}
    for k, flag in [("V", args.v_scale), ("A", args.a_scale)]:
        mean, std = flag if flag else C.PROBED_SCALE[k]
        preds[TARGET_OF[k]] = to_scale(T[f"student_lex_{k}"], mean, std)
    C.write_submission(T[C.ID], preds[C.VALENCE], preds[C.AROUSAL], args.name)
    stamp("done")


if __name__ == "__main__":
    main()
