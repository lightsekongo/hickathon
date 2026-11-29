"""Shared pieces of the live predictor: feature building and the fitted model object.

The final leaderboard files (`valence_final.csv`, 0.53; `arousal_lang_final.csv`, 0.67) were built
on the whole test set through a chain of steps: lexicon views, students, chamber-wise rank
normalisation, orthogonal probes, projection on the organiser features, language and length
corrections. Several of these steps are transductive (they use the whole test set at once), so they
cannot be replayed row by row on new data.

We therefore *distil* the two final files into one model per target that only needs what a new row
carries: the 214 organiser features, the chamber, the length, the text (TF-IDF) and an EmoBank score
computed by a model trained from scratch on EmoBank's human ratings. The pseudo-targets are our own
predictions, not labels (rules, article 7 bis); nothing is pretrained (article 7).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import sparse

TARGETS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]
FRENCH = {"assemblee", "senat"}
TEXT_COLS = {"id", "clean_text", "date", "source"}
CHUNK_WORDS = 25


def numeric_columns(header):
    return [c for c in header if c not in TEXT_COLS]


def chunk_text(text, size=CHUNK_WORDS):
    words = str(text).split()
    if not words:
        return [""], [1]
    chunks = [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
    return chunks, [len(c.split()) for c in chunks]


class EmoBankScorer:
    """TF-IDF + ridge trained from scratch on EmoBank (English sentences, human V/A ratings)."""

    def fit(self, path, max_char=100_000):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import Ridge
        eb = pd.read_csv(path).dropna(subset=["text"])
        tr, te = eb[eb["split"] != "test"], eb[eb["split"] == "test"]
        self.wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                                  max_features=max_char)
        X = sparse.hstack([self.wv.fit_transform(tr.text), self.cv.fit_transform(tr.text)]).tocsr()
        Xt = self._x(te.text)
        self.models = {}
        self.heldout_r = {}
        for col, alpha in (("V", 1.0), ("A", 3.0)):
            m = Ridge(alpha=alpha).fit(X, tr[col])
            self.models[col] = m
            self.heldout_r[col] = float(np.corrcoef(m.predict(Xt), te[col])[0, 1])
        return self

    def _x(self, texts):
        return sparse.hstack([self.wv.transform(texts), self.cv.transform(texts)]).tocsr()

    def score(self, texts, sources):
        """Token-weighted mean over ~25-word chunks, English speeches only (0 for French)."""
        out = np.zeros((len(texts), 2))
        idx = [i for i, s in enumerate(sources) if s not in FRENCH]
        if not idx:
            return out
        chunks, owner, weight = [], [], []
        for i in idx:
            c, w = chunk_text(texts[i])
            chunks += c
            owner += [i] * len(c)
            weight += w
        X = self._x(chunks)
        owner, weight = np.array(owner), np.array(weight, float)
        for j, col in enumerate(("V", "A")):
            p = self.models[col].predict(X)
            num = np.bincount(owner, weights=p * weight, minlength=len(texts))
            den = np.bincount(owner, weights=weight, minlength=len(texts))
            out[idx, j] = num[idx] / np.maximum(den[idx], 1e-9)
        return out


class LivePredictor:
    """Everything needed to turn a raw x file into the two submission columns."""

    def dense(self, df, emo):
        X = df[self.num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        miss = np.isnan(X)
        X = np.where(miss, self.medians, X)
        X = (X - self.mu) / self.sd
        X = np.clip(X, -8, 8)
        src = np.column_stack([(df["source"] == s).to_numpy(float) for s in SOURCES])
        L = df["log_n_words"].astype(float).fillna(self.L_med).to_numpy() if "log_n_words" in df \
            else np.zeros(len(df))
        L = (L - self.L_mu) / self.L_sd
        fr = np.isin(df["source"], list(FRENCH)).astype(float)
        e = (emo - self.e_mu) / self.e_sd
        extra = np.column_stack([src * L[:, None], src * (L ** 2)[:, None], e, e * L[:, None],
                                 fr[:, None] * X[:, self.key_idx]])
        return np.hstack([X, miss[:, self.miss_keep].astype(float), src, extra])

    def design(self, df):
        texts = df["clean_text"].fillna("").astype(str).tolist()
        emo = self.emobank.score(texts, df["source"].tolist())
        D = self.dense(df, emo)
        T = self.tfidf.transform(texts)
        return sparse.hstack([T, sparse.csr_matrix(D * self.dense_weight)]).tocsr()

    def predict(self, df):
        X = self.design(df)
        out = {}
        for t, col in TARGETS.items():
            raw = self.models[t].predict(X)
            z = (raw - self.raw_mu[t]) / self.raw_sd[t]   # constants from training: batch-independent
            out[col] = np.clip(self.out_mu[t] + self.out_sd[t] * z, 0, 1)
        return pd.DataFrame({"id": df["id"].to_numpy(), **out})


def clean_header(cols):
    return [re.sub(r"\s+", "", c) for c in cols]
