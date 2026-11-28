"""Multi-view valence, without labels (scikit-learn only).

Views of valence, as independent of each other as the data allow:

V1 lexicon   the provided NRC valence mean (on the English translation); speeches with
             no lexicon word get the median instead of the hard-coded 0.5.
V2 student   the lexicon student (text Ridge + style boosting, combined with the lexicon
             by empirical Bayes), when outputs/lexicon_student/signals/ holds it.
V4 axis      a positive-vs-negative axis in a word space learnt on the corpus itself,
             one per language, from seed words (Hamilton et al., 2016; Rheault et al.,
             2016), speeches scored with SIF weights (Arora et al., 2017), rank-
             normalised within each parliament.

Combination: rank-normal scores, then (a) the equal-weight mean of the views and (b) a
one-factor model; equal weights are the default (Smith & Wallis, 2009).

Outputs (id + valence, at the probed scale 0.485 / 0.082, in [0, 1]) in
outputs/valence_views/submissions/; correlations, loadings and the axis words in results/.

    python -m experiments.valence_views.valence
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.decomposition import FactorAnalysis

from ..lexicon_student import common as C
from ..lexicon_student.wordaxis import seed_axis

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = C.ROOT / "outputs" / "valence_views"
STUDENT_SIGNALS = C.ROOT / "outputs" / "lexicon_student" / "signals" / "student_signals_test.csv.gz"
LANG_OF = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}
T0 = time.time()

SEEDS = {
    "fr": {"pos": """bien excellent excellente merci remercie bravo félicite félicitations bon bonne heureux
heureuse satisfait progrès succès réussite espoir confiance fier fierté magnifique formidable salue
remarquable""".split(),
           "neg": """mauvais mauvaise honte honteux scandale scandaleux échec crise inacceptable inadmissible
grave danger menace problème inquiétude colère tragique terrible catastrophe drame injuste""".split()},
    "en": {"pos": """good excellent thank thanks congratulate congratulations great happy pleased welcome
progress success hope confident proud wonderful delighted grateful remarkable""".split(),
           "neg": """bad shame shameful scandal disgrace failure crisis unacceptable appalling serious danger
threat problem worried anger tragic terrible disaster unfair""".split()},
}


def stamp(msg: str) -> None:
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def rank_normal(x) -> np.ndarray:
    r = pd.Series(np.asarray(x, float)).rank(method="average").to_numpy()
    return norm.ppf((r - 0.5) / len(r))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vocab", type=int, default=12000)
    ap.add_argument("--dims", type=int, default=100)
    ap.add_argument("--fit-frac", type=float, default=0.5)
    ap.add_argument("--v-scale", nargs=2, type=float, metavar=("MEAN", "STD"))
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    sub_dir = OUT / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)
    mean_v, std_v = args.v_scale or C.PROBED_SCALE["V"]

    df = C.load_x(C.X_TEST, columns=["nrc_V_mean", "nrc_hit_count_log"], with_text=True)
    stamp(f"{len(df):,} test speeches loaded")
    S = pd.DataFrame({C.ID: df[C.ID]})

    hits = np.rint(np.expm1(df["nrc_hit_count_log"].to_numpy(float)))
    v1 = df["nrc_V_mean"].to_numpy(float)
    S["V1_lexicon"] = np.where(hits > 0, v1, np.median(v1[hits > 0]))

    if STUDENT_SIGNALS.exists():
        st = pd.read_csv(STUDENT_SIGNALS, usecols=[C.ID, "student_lex_V"])
        merged = df[[C.ID]].merge(st, on=C.ID, how="left")["student_lex_V"]
        if merged.notna().all():
            S["V2_student"] = merged.to_numpy(float)
    stamp(f"views so far: {[c for c in S.columns if c != C.ID]}")

    rng = np.random.default_rng(C.SEED)
    lang = df[C.SOURCE].astype(str).map(LANG_OF).to_numpy()
    axis = np.full(len(df), np.nan)
    info = {}
    for lg in ("fr", "en"):
        m = lang == lg
        texts = df.loc[m, C.TEXT]
        fit = texts[rng.random(m.sum()) < args.fit_frac]
        axis[m], table, info[lg] = seed_axis(texts, fit, SEEDS[lg]["pos"], SEEDS[lg]["neg"], args.vocab, args.dims)
        table.to_csv(RESULTS / f"valence_axis_words_{lg}.csv", index=False)
    axis = np.where(np.isnan(axis), np.nanmedian(axis), axis)
    src = df[C.SOURCE].astype(str).to_numpy()
    S["V4_axis"] = 0.0
    for s_ in np.unique(src):
        m = src == s_
        S.loc[m, "V4_axis"] = rank_normal(axis[m])
    stamp(f"V4 axis done: {info}")

    views = [c for c in S.columns if c != C.ID]
    Z = np.column_stack([rank_normal(S[c]) for c in views])
    S["mean_views"] = Z.mean(axis=1)
    fa = FactorAnalysis(n_components=1, random_state=C.SEED).fit(Z)
    load = fa.components_[0]
    flip = -1.0 if load[0] < 0 else 1.0                       # orient on the lexicon
    S["factor_views"] = flip * fa.transform(Z)[:, 0]
    corr = pd.DataFrame(Z, columns=views).corr().round(3)
    corr.to_csv(RESULTS / "view_correlations.csv")
    pd.DataFrame({"view": views, "loading": (flip * load).round(3),
                  "noise_var": fa.noise_variance_.round(3)}).to_csv(RESULTS / "factor_loadings.csv", index=False)
    print(corr.to_string())
    print(pd.DataFrame({"view": views, "loading": (flip * load).round(3)}).to_string(index=False))

    tpl = pd.read_csv(C.Y_TEST_TEMPLATE, usecols=[C.ID])
    for col in views + ["mean_views", "factor_views"]:
        pred = C.to_scale(S[col].to_numpy(float), mean_v, std_v)
        sub = tpl.merge(pd.DataFrame({C.ID: S[C.ID], C.VALENCE: pred}), on=C.ID, how="left",
                        validate="one_to_one")
        assert sub[C.VALENCE].notna().all() and sub[C.VALENCE].between(0, 1).all()
        sub.to_csv(sub_dir / f"valence_{col}.csv", index=False, float_format="%.6f")
    (RESULTS / "run_info.json").write_text(json.dumps(
        {**vars(args), "views": views, "axis": info, "scale": [mean_v, std_v],
         "minutes": (time.time() - T0) / 60}, indent=2))
    stamp(f"wrote {len(views) + 2} valence files to {sub_dir}")


if __name__ == "__main__":
    main()
