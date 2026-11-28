"""Semantic axes in a word space learnt on the corpus itself (no pretrained model).

Word vectors: document-level co-occurrences, positive PMI, truncated SVD (a count-based
equivalent of word2vec). An axis runs from the mean vector of one set of seed words to
the mean vector of another (Gennaro & Ash, 2022; Hamilton et al., 2016). A speech is
scored by the smooth-inverse-frequency weighted mean of its words' positions on the
axis (Arora et al., 2017).

Build one space per language: a shared space separates French from English before it
separates the poles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer

SEED = 42


def seed_axis(texts: pd.Series, fit_texts: pd.Series, high_seeds: list[str], low_seeds: list[str],
              vocab: int = 12000, dims: int = 100, a: float = 1e-3):
    """Score `texts` on the axis low_seeds -> high_seeds, in a space learnt on `fit_texts`.

    Returns (scores, words table, info). Scores are NaN for texts with no known word.
    """
    cv = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w\w+\b", min_df=20,
                         max_df=0.3, max_features=vocab, dtype=np.float32)
    Xf = cv.fit_transform(fit_texts)
    words = cv.get_feature_names_out()
    Xb = (Xf > 0).astype(np.float32)
    co = (Xb.T @ Xb).toarray()
    np.fill_diagonal(co, 0)
    total = co.sum()
    row = co.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(co * total / (row @ row.T))
    ppmi = np.nan_to_num(np.maximum(pmi, 0), posinf=0).astype(np.float32)
    del co, pmi
    svd = TruncatedSVD(n_components=min(dims, len(words) - 1), random_state=SEED)
    W = svd.fit_transform(ppmi)
    W /= np.linalg.norm(W, axis=1, keepdims=True) + 1e-9
    idx = {w: i for i, w in enumerate(words)}
    hi = [idx[w] for w in high_seeds if w in idx]
    lo = [idx[w] for w in low_seeds if w in idx]
    if not hi or not lo:
        raise ValueError(f"seed words missing from the vocabulary (high {len(hi)}, low {len(lo)})")
    pole = W[hi].mean(0) - W[lo].mean(0)
    score_w = W @ (pole / np.linalg.norm(pole))
    freq = np.asarray(Xf.sum(axis=0)).ravel()
    sif = a / (a + freq / freq.sum())
    X = cv.transform(texts)
    num, den = X @ (sif * score_w), X @ sif
    doc = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    order = np.argsort(score_w)
    table = pd.DataFrame({"low_end": words[order[:40]], "high_end": words[order[::-1][:40]]})
    info = {"vocab": int(len(words)), "dims": int(W.shape[1]), "high_seeds_found": len(hi),
            "low_seeds_found": len(lo), "svd_explained_variance": float(svd.explained_variance_ratio_.sum())}
    return doc, table, info
