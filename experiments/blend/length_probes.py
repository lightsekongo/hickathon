"""Length probes: does speech length carry information the best file misses?

Why. The targets are chunk-weighted means of an emotion model run on fixed-size chunks.
Two consequences follow from averaging alone, whatever the model:
  1. dispersion: a speech of n chunks averages n noisy chunk scores, so the target's spread
     shrinks with length (var = tau^2 + sigma^2 / n). Our signals are rank-normalised, so their
     spread does not depend on length: the CCC-optimal predictor E[y | z] = mu + rho(n) sd(n) z
     should stretch short speeches and squeeze long ones (or the reverse, if rho(n) grows with n
     because short speeches give our markers too little text).
  2. level: short interventions (interjections, points of order) and long set-piece speeches
     may differ in mean arousal or valence.
    3. curvature: the amplitude sqrt(tau^2 + sigma^2 / n) is not linear in log n; B * (L^2 - 1)
       is the next term once B * L has been used.
Each is a single direction, probed orthogonally to the best file (see orthoprobe.py):
    probe_len_scale_<t>: B * z(log n_words), orthogonalised against B  -> tests 1 (sign tells
                         whether short speeches should be stretched or squeezed)
    probe_len_level_<t>: rank-normal(log n_words), orthogonalised against B -> tests 2

    python -m experiments.blend.length_probes \
        --best-arousal outputs/blend/arousal_blend_w025.csv \
        --best-valence outputs/blend/valence_best_047.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..lexicon_student import common as C
from .orthoprobe import read, z, rank_normal, target_col, save


def orth(u, B):
    # winsorise at 4 sd first: products like B * L^2 have heavy tails, and a file clipped to
    # [0, 1] would lose sd, which changes the CCC scale factor kappa and breaks the comparison
    u = np.clip(z(u), -4, 4)
    return z(u - np.mean(u * B) * B)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--best-arousal")
    ap.add_argument("--best-valence")
    ap.add_argument("--suffix", default="", help="appended to the probe names, e.g. _v2")
    args = ap.parse_args()

    # stream the text: only the word count is kept, never the speeches themselves
    parts = []
    for ch in pd.read_csv(C.X_TEST, usecols=[C.ID, C.TEXT], dtype={C.TEXT: str},
                          keep_default_na=False, chunksize=20_000):
        parts.append(pd.DataFrame({C.ID: ch[C.ID].to_numpy(),
                                   "n": ch[C.TEXT].str.count(r"\S+").to_numpy(float)}))
    x = pd.concat(parts, ignore_index=True)
    n_words = x["n"].to_numpy()
    log_n = np.log1p(n_words)
    ids = x[C.ID]
    # word counts only (no text): lets further probes be built without re-reading the corpus
    x[[C.ID, "n"]].rename(columns={"n": "n_words"}).to_csv(C.ROOT / "outputs" / "blend" / "lengths.csv.gz", index=False)
    print(f"{len(x):,} speeches; words: median {np.median(n_words):.0f}, "
          f"p10 {np.percentile(n_words, 10):.0f}, p90 {np.percentile(n_words, 90):.0f}")

    for tag, path in (("arousal", args.best_arousal), ("valence", args.best_valence)):
        if not path:
            continue
        best = read(path, ids)
        b = best["v"].to_numpy(float)
        B = z(b)
        L = z(log_n)
        print(f"[{tag}] corr(best, log length) = {np.mean(B * L):+.3f}")
        col = target_col(path)
        sfx = args.suffix
        save(ids, orth(B * L, B), b.mean(), b.std(), col, f"probe_len_scale_{tag}{sfx}")
        save(ids, orth(rank_normal(log_n), B), b.mean(), b.std(), col, f"probe_len_level_{tag}{sfx}")
        # curvature of the amplitude in length: B * (L^2 - 1), the next order after B * L
        save(ids, orth(B * (L ** 2 - 1), B), b.mean(), b.std(), col, f"probe_len_curve_{tag}{sfx}")


if __name__ == "__main__":
    main()
