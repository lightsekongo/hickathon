"""Human ratings without a pretrained model: a from-scratch valence/arousal regressor trained on EmoBank.

Why. Everything we had so far starts from a lexicon or from our own signals. EmoBank (Buechel & Hahn,
EACL 2017; 10,062 English sentences rated 1-5 for valence and arousal, CC BY-SA 4.0) gives what the
competition data lacks: sentence-level human ratings. The competition rules forbid pretrained models,
so the model here is trained from scratch: TF-IDF on words (1-2 grams) and characters (3-5 grams)
fitted on EmoBank only, and a ridge regression. Held-out check on EmoBank's own test split (the only
real labels we have): valence r = 0.57, arousal r = 0.37.

How it is applied. EmoBank is English, so only the UK Commons and US Congress speeches are scored;
French speeches get 0 (no information) after standardisation within each chamber. Each speech is cut
into chunks of about --chunk-words words along sentence boundaries, every chunk is scored and the
scores are averaged weighted by length, as the targets were built ("chunks weighted mean").

What it writes. outputs/emobank_scratch/emobank_scratch_signals.csv and two orthogonal probes, one per
target, built against the current best files (see experiments/blend/orthoprobe.py):
    outputs/blend/probe_emobank_arousal.csv  (against arousal_ortho1.csv, 0.59)
    outputs/blend/probe_emobank_valence.csv  (against valence_combo1.csv, 0.48)

    python -m experiments.emobank_scratch.run --emobank ~/Desktop/'Hi!'/emobank.csv
"""
from __future__ import annotations

import argparse
import re
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_union

from ..lexicon_student import common as C
from ..blend.orthoprobe import read, z, rank_normal, save

OUT = C.ROOT / "outputs" / "emobank_scratch"
ENGLISH = {"uk_commons", "us_congress"}
ALPHA = {"V": 1.0, "A": 3.0}          # chosen on EmoBank's held-out split
T0 = time.time()


def log(m):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {m}", flush=True)


def chunks(text: str, target: int) -> list[str]:
    """Group consecutive sentences until a chunk reaches about `target` words."""
    out, cur, n = [], [], 0
    for s in re.split(r"(?<=[.!?;:])\s+", text.strip()):
        if not s:
            continue
        cur.append(s)
        n += len(s.split())
        if n >= target:
            out.append(" ".join(cur)); cur, n = [], 0
    if cur:
        out.append(" ".join(cur))
    return out or [text]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emobank", required=True)
    ap.add_argument("--x", default=str(C.X_TEST))
    ap.add_argument("--chunk-words", type=int, default=25, help="EmoBank sentences average about 20 words")
    ap.add_argument("--best-arousal", default="outputs/blend/arousal_ortho1.csv")
    ap.add_argument("--best-valence", default="outputs/blend/valence_combo1.csv")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    eb = pd.read_csv(args.emobank).dropna(subset=["text"])
    vec = make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                     TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True))
    X = vec.fit_transform(eb["text"].astype(str))
    held = (eb["split"] == "test").to_numpy()
    models, report = {}, {}
    for k in ("V", "A"):
        m = Ridge(alpha=ALPHA[k]).fit(X[~held], eb[k][~held])
        report[k] = float(np.corrcoef(m.predict(X[held]), eb[k][held])[0, 1])
        models[k] = Ridge(alpha=ALPHA[k]).fit(X, eb[k])
    log("EmoBank held-out correlation: " + ", ".join(f"{k} r = {v:.3f}" for k, v in report.items()))

    df = pd.read_csv(args.x, usecols=[C.ID, C.SOURCE, "clean_text"], dtype={"clean_text": str}, keep_default_na=False)
    df["eV"] = np.nan
    df["eA"] = np.nan
    en = np.flatnonzero(df[C.SOURCE].isin(ENGLISH).to_numpy())
    log(f"{len(df):,} speeches, {len(en):,} in English")
    for start in range(0, len(en), 20_000):
        rows = en[start:start + 20_000]
        pieces, owner, weight = [], [], []
        for i, t in zip(rows, df["clean_text"].to_numpy()[rows]):
            for c in chunks(t, args.chunk_words):
                pieces.append(c); owner.append(i); weight.append(max(1, len(c.split())))
        Xc = vec.transform(pieces)
        owner, weight = np.array(owner), np.array(weight, float)
        loc = pd.factorize(owner)[0]
        for k in ("V", "A"):
            p = models[k].predict(Xc)
            df.loc[np.unique(owner), "e" + k] = (np.bincount(loc, weights=p * weight) / np.bincount(loc, weights=weight))
        log(f"  scored {min(start + 20_000, len(en)):,}/{len(en):,} English speeches")
    df[[C.ID, C.SOURCE, "eV", "eA"]].to_csv(OUT / "emobank_scratch_signals.csv", index=False, float_format="%.6f")

    # signal: rank-normal within each English chamber, 0 (no information) for French speeches
    for k, best_path, tgt in (("A", args.best_arousal, "arousal"), ("V", args.best_valence, "valence")):
        s = np.zeros(len(df))
        for src in ENGLISH:
            m = (df[C.SOURCE] == src).to_numpy()
            s[m] = rank_normal(df.loc[m, "e" + k].to_numpy())
        sig = pd.DataFrame({C.ID: df[C.ID], "v": s})
        best = read(best_path)
        merged = best.merge(sig, on=C.ID, how="left", suffixes=("_best", "_sig"))
        B, S = z(merged["v_best"]), z(merged["v_sig"].fillna(0))
        rho = float(np.mean(S * B))
        R = z(S - rho * B)
        print(f"[{tgt}] corr(EmoBank signal, best file) = {rho:+.3f}; {np.sqrt(1 - rho ** 2):.0%} of it is new")
        b = merged["v_best"].to_numpy()
        save(merged[C.ID], R, b.mean(), b.std(), f"{tgt}_chunks_weighted_mean", f"probe_emobank_{tgt}")
    log("done")


if __name__ == "__main__":
    main()
