"""Exploratory data analysis of the lexicon signal, on the full train and test files.

Reads the files in chunks with pandas only (no model), so it runs on a small machine.

    python -m experiments.lexicon_student.eda

Writes to experiments/lexicon_student/results/eda/:
    files.csv            rows per file and source
    coverage.csv         lexicon hits per speech, by file and source (buckets)
    lexicon_by_hits.csv  mean and spread of nrc_V_mean / nrc_A_mean by number of hits
    lexicon_by_source.csv  lexicon means on reliable speeches, by source and period
    duplicates.csv       the most repeated normalised texts, counts in train and test
    summary.md           the key numbers, in words
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from .common import text_group

OUT = Path(__file__).resolve().parent / "results" / "eda"
COLS = [C.ID, C.TEXT, C.SOURCE, C.DATE, "log_n_words", "nrc_hit_count_log",
        "nrc_word_coverage", "nrc_V_mean", "nrc_A_mean", "nrc_V_std", "nrc_A_std"]
HIT_BUCKETS = [-1, 0, 3, 9, 19, np.inf]
HIT_LABELS = ["0", "1-3", "4-9", "10-19", "20+"]
RELIABLE = 20


def period(year: pd.Series) -> pd.Series:
    bins = [0, 1999, 2004, 2009, 2014, 2019, 3000]
    labels = ["<2000", "2000-04", "2005-09", "2010-14", "2015-19", "2020+"]
    return pd.cut(year, bins=bins, labels=labels)


def scan(path: Path, name: str, short_texts: dict) -> pd.DataFrame:
    """One pass over a file: per-row light columns + text hash; text itself dropped."""
    parts = []
    for chunk in pd.read_csv(path, usecols=COLS, dtype={C.TEXT: str}, keep_default_na=False,
                             na_values={c: [""] for c in COLS if c not in (C.TEXT, C.SOURCE, C.DATE)},
                             chunksize=100_000):
        chunk["group"] = text_group(chunk[C.TEXT])
        short = chunk[chunk[C.TEXT].str.len() <= 80]
        for g, t in zip(short["group"].values, short[C.TEXT].values):
            short_texts.setdefault(int(g), t)
        chunk["n_chars"] = chunk[C.TEXT].str.len().astype("int32")
        parts.append(chunk.drop(columns=[C.TEXT]))
    df = pd.concat(parts, ignore_index=True)
    df["file"] = name
    df["n_hits"] = np.rint(np.expm1(df["nrc_hit_count_log"])).astype("int32")
    df["year"] = pd.to_datetime(df[C.DATE], errors="coerce").dt.year
    return df


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    short_texts: dict[int, str] = {}
    df = pd.concat([scan(C.X_TRAIN, "train", short_texts), scan(C.X_TEST, "test", short_texts)],
                   ignore_index=True)
    print(f"read {len(df)} rows in {time.time() - t0:.0f}s")

    # Files and sources
    files = df.groupby(["file", C.SOURCE]).size().unstack(0)
    files.to_csv(OUT / "files.csv")

    # Lexicon coverage
    df["hits_bucket"] = pd.cut(df["n_hits"], HIT_BUCKETS, labels=HIT_LABELS)
    cov = (df.groupby(["file", C.SOURCE, "hits_bucket"], observed=False).size()
             .groupby(level=[0, 1]).transform(lambda s: s / s.sum()).unstack("hits_bucket").round(4))
    cov.to_csv(OUT / "coverage.csv")
    zero = df["n_hits"] == 0
    zero_at_half = float((df.loc[zero, "nrc_V_mean"] == 0.5).mean()) if zero.any() else float("nan")

    # Lexicon mean and spread by number of hits: the noise of short means
    by_hits = df.groupby("hits_bucket", observed=False).agg(
        rows=("n_hits", "size"), V_mean=("nrc_V_mean", "mean"), V_sd=("nrc_V_mean", "std"),
        A_mean=("nrc_A_mean", "mean"), A_sd=("nrc_A_mean", "std")).round(4)
    by_hits.to_csv(OUT / "lexicon_by_hits.csv")

    # Lexicon on reliable speeches, by source and period
    rel = df[df["n_hits"] >= RELIABLE].copy()
    rel["period"] = period(rel["year"])
    by_src = rel.groupby([C.SOURCE, "period"], observed=True).agg(
        rows=("n_hits", "size"), V_mean=("nrc_V_mean", "mean"), V_sd=("nrc_V_mean", "std"),
        A_mean=("nrc_A_mean", "mean"), A_sd=("nrc_A_mean", "std")).round(4)
    by_src.to_csv(OUT / "lexicon_by_source.csv")
    corr_va = float(np.corrcoef(rel["nrc_V_mean"], rel["nrc_A_mean"])[0, 1])

    # Within-speech spread of word scores (sigma) vs between-speech spread (tau)
    sig = {k: float(np.sqrt(np.average(rel[f"nrc_{k}_std"] ** 2, weights=rel["n_hits"])))
           for k in "VA"}
    # true between-speech spread: observed variance minus the noise of the means
    tau = {k: float(np.sqrt(max(rel[f"nrc_{k}_mean"].var()
                                - np.mean(sig[k] ** 2 / rel["n_hits"]), 0)))
           for k in "VA"}

    # Duplicates
    counts = df.groupby(["group", "file"]).size().unstack(fill_value=0)
    total = counts.sum(axis=1)
    df["dup_count"] = df["group"].map(total).astype("int32")
    top = counts.assign(total=total).sort_values("total", ascending=False).head(25)
    top.insert(0, "text", [short_texts.get(int(g), "(long text)") for g in top.index])
    top.reset_index(drop=True).to_csv(OUT / "duplicates.csv", index=False)
    rep_share = df.groupby("file").apply(lambda d: float((d["dup_count"] > 1).mean()),
                                         include_groups=False)
    top_test = counts.sort_values("test", ascending=False).head(10)["test"]
    top10_test_share = float(top_test.sum() / (df["file"] == "test").sum())

    n_test = int((df["file"] == "test").sum())
    lines = [
        "# EDA of the lexicon signal",
        "",
        f"Rows: train {int((df.file == 'train').sum()):,}, test {n_test:,}. "
        f"Run time {time.time() - t0:.0f}s.",
        "",
        "## Lexicon coverage",
        "",
        f"- Speeches with no NRC word: {float(zero.mean()):.1%} "
        f"(train {float(zero[df.file == 'train'].mean()):.1%}, test {float(zero[df.file == 'test'].mean()):.1%}); "
        f"{zero_at_half:.1%} of them carry the hard-coded nrc_V_mean = 0.5.",
        f"- Speeches with 1-3 NRC words: {float(df.n_hits.between(1, 3).mean()):.1%}; "
        f"with {RELIABLE}+ words (reliable): {float((df.n_hits >= RELIABLE).mean()):.1%}.",
        f"- Median number of NRC words per speech: {int(df.n_hits.median())}.",
        "",
        "## Noise of the lexicon means",
        "",
        f"- Within a speech, word valence scores spread with sd {sig['V']:.3f} "
        f"(arousal {sig['A']:.3f}); between reliable speeches, the true mean varies with sd "
        f"{tau['V']:.3f} (arousal {tau['A']:.3f}), after removing the noise sigma^2 / n.",
        "- A mean over n words has noise sd about sigma / sqrt(n): with n = 3 it is "
        f"{sig['V'] / np.sqrt(3):.3f} for valence, "
        f"{sig['V'] / np.sqrt(3) / tau['V']:.1f} times the true spread between speeches.",
        f"- Valence and arousal lexicon means correlate at r = {corr_va:.2f} on reliable speeches.",
        "",
        "## Duplicates",
        "",
        f"- Rows whose normalised text appears more than once (train + test): "
        f"train {rep_share.get('train', float('nan')):.1%}, test {rep_share.get('test', float('nan')):.1%}.",
        f"- The 10 most frequent texts of the test file make {top10_test_share:.1%} of its rows.",
        "",
        "See the CSV files next to this summary for the tables.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
