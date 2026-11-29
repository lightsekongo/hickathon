"""French affective lexicon signal for Assemblée and Sénat speeches.

Why
---
EmoBank (English) improved valence on UK and US speeches only. French speeches
had no native signal: the organisers' NRC features appear to be computed on
English (translated) material. This script scores the *original French text*
with a public French lexicon of human ratings, which is a lookup table, not a
pretrained model (rules, article 7).

Supported lexicons (download them yourself, no scraping):
  * FAN  - Monnier & Syssau (2014), 1,031 French words, valence + arousal.
  * NRC VAD, French translation - Mohammad (2018/2025), ~20k entries
    (non-commercial research use).
Any CSV/TSV/XLSX with a word column, a valence column and an arousal column
works; column names are detected or passed with --word-col/--v-col/--a-col.

Method
------
1. Tokenise: lowercase, split on elisions (l', d', qu'...), keep accents.
2. Look each token up; if absent, try a naive singular (drop final s/x).
3. Per speech: mean standardised valence and arousal of matched tokens.
4. Empirical-Bayes shrinkage towards 0 with weight w = hits / (hits + prior):
   a two-word speech says little, a 40-word one says more.
5. Rank-normal transform within each French chamber; English rows get 0.

Outputs (same two-column format as every probe in outputs/blend/):
  probe_frlex_valence.csv, probe_frlex_arousal.csv

Diagnostics printed (read them before using the signal anywhere):
  * coverage  - share of French speeches with at least one hit;
  * redundancy - correlation with organiser nrc_V_mean / nrc_A_mean on French
    rows (close to 1 means nothing new);
  * novelty   - correlation with a given prediction file (--compare) on French
    rows, and the share of the signal it does not explain.
No leaderboard score can be derived from these numbers: without a submission
the gain is unmeasured.
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

FRENCH = {"assemblee", "senat"}
TOKEN = re.compile(r"[a-zàâäçéèêëîïôöùûüÿœæ]+(?:-[a-zàâäçéèêëîïôöùûüÿœæ]+)*")
ELISION = re.compile(r"\b(?:l|d|j|m|n|s|t|c|qu|jusqu|lorsqu|puisqu)['’]")

WORD_NAMES = ("word", "mot", "item", "term", "french", "fr", "french word", "french translation")
V_NAMES = ("valence", "v", "val", "valence_mean", "v_mean", "valence mean")
A_NAMES = ("arousal", "a", "aro", "arousal_mean", "a_mean", "arousal mean", "activation")


def pick(cols, wanted, given):
    if given:
        return given
    low = {c.lower().strip(): c for c in cols}
    for w in wanted:
        if w in low:
            return low[w]
    for c in cols:
        if any(c.lower().startswith(w) for w in wanted if len(w) > 2):
            return c
    raise SystemExit(f"cannot find a column among {wanted}; columns are {list(cols)}")


def load_lexicon(path, word_col=None, v_col=None, a_col=None):
    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xls"):
        lex = pd.read_excel(p)
    else:
        lex = pd.read_csv(p, sep=None, engine="python")
    w = pick(lex.columns, WORD_NAMES, word_col)
    v = pick(lex.columns, V_NAMES, v_col)
    a = pick(lex.columns, A_NAMES, a_col)
    lex = lex[[w, v, a]].dropna()
    lex.columns = ["word", "v", "a"]
    lex["word"] = lex["word"].astype(str).str.lower().str.strip()
    lex["word"] = lex["word"].map(lambda s: unicodedata.normalize("NFC", s))
    lex = lex[~lex["word"].str.contains(" ")]          # single words only
    for c in ("v", "a"):
        lex[c] = pd.to_numeric(lex[c].astype(str).str.replace(",", "."), errors="coerce")
    lex = lex.dropna().groupby("word", as_index=False).mean()
    for c in ("v", "a"):                               # standardise: scale-free
        lex[c] = (lex[c] - lex[c].mean()) / lex[c].std()
    print(f"lexicon: {len(lex)} words (columns {w!r}, {v!r}, {a!r})")
    return dict(zip(lex.word, zip(lex.v, lex.a)))


def score(text, lex):
    text = unicodedata.normalize("NFC", str(text).lower())
    text = ELISION.sub(" ", text)
    sv = sa = 0.0
    n = 0
    for tok in TOKEN.findall(text):
        hit = lex.get(tok)
        if hit is None and len(tok) > 3 and tok[-1] in "sx":
            hit = lex.get(tok[:-1])
        if hit is not None:
            sv += hit[0]
            sa += hit[1]
            n += 1
    return n, sv, sa


def rank_normal(x):
    return norm.ppf((rankdata(x) - 0.5) / len(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--x", required=True, help="x_test_final.csv (or the 10k sample)")
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--word-col"), ap.add_argument("--v-col"), ap.add_argument("--a-col")
    ap.add_argument("--prior", type=float, default=5.0, help="shrinkage pseudo-count")
    ap.add_argument("--compare", help="prediction file to test novelty against (French rows)")
    ap.add_argument("--out-dir", default="outputs/blend")
    ap.add_argument("--tag", default="frlex")
    args = ap.parse_args()

    lex = load_lexicon(args.lexicon, args.word_col, args.v_col, args.a_col)
    cols = ["id", "clean_text", "source"]
    header = pd.read_csv(args.x, nrows=0).columns
    extra = [c for c in ("nrc_V_mean", "nrc_A_mean") if c in header]

    parts = []
    for chunk in pd.read_csv(args.x, usecols=cols + extra, chunksize=50_000):
        fr = chunk["source"].isin(FRENCH).to_numpy()
        res = np.zeros((len(chunk), 3))
        for i in np.flatnonzero(fr):
            res[i] = score(chunk["clean_text"].iat[i], lex)
        out = chunk[["id", "source"] + extra].copy()
        out["hits"], out["sv"], out["sa"] = res[:, 0], res[:, 1], res[:, 2]
        parts.append(out)
    d = pd.concat(parts, ignore_index=True)

    fr = d["source"].isin(FRENCH)
    hits = d["hits"].to_numpy()
    w = hits / (hits + args.prior)
    with np.errstate(invalid="ignore", divide="ignore"):
        mv = np.where(hits > 0, d["sv"] / np.maximum(hits, 1), 0.0)
        ma = np.where(hits > 0, d["sa"] / np.maximum(hits, 1), 0.0)
    d["v"], d["a"] = w * mv, w * ma

    print(f"French speeches: {fr.sum()}, with >=1 hit: {(fr & (hits > 0)).sum() / max(fr.sum(), 1):.1%}, "
          f"median hits: {np.median(hits[fr]) if fr.any() else 0:.0f}")

    for key in ("v", "a"):
        z = np.zeros(len(d))
        for src in FRENCH:
            m = (d["source"] == src).to_numpy()
            if m.sum() > 1:
                z[m] = rank_normal(d.loc[m, key].to_numpy())
        d[key + "_z"] = z

    for key, ref in (("v", "nrc_V_mean"), ("a", "nrc_A_mean")):
        if ref in d:
            r = np.corrcoef(d.loc[fr, key + "_z"], d.loc[fr, ref].fillna(d[ref].mean()))[0, 1]
            print(f"redundancy {key}: corr with organiser {ref} on French rows = {r:+.3f}")

    if args.compare:
        c = pd.read_csv(args.compare)
        c = d[["id", "source", "v_z", "a_z"]].merge(c, on="id")
        col = c.columns[-1]
        key = "v_z" if "valence" in col else "a_z"
        m = c["source"].isin(FRENCH)
        r = np.corrcoef(c.loc[m, key], c.loc[m, col])[0, 1]
        print(f"novelty vs {Path(args.compare).name} ({col}): corr = {r:+.3f}, "
              f"unexplained share of the signal = {1 - r * r:.1%}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for key, target in (("v_z", "valence_chunks_weighted_mean"), ("a_z", "arousal_chunks_weighted_mean")):
        f = out / f"probe_{args.tag}_{target.split('_')[0]}.csv"
        d[["id", key]].rename(columns={key: target}).to_csv(f, index=False, float_format="%.6f")
        print("wrote", f)


if __name__ == "__main__":
    main()
