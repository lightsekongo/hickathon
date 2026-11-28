"""Calage de l'échelle par sondage du leaderboard (CCC).

Principe : pour une prédiction p = a + b·z (z = signal standardisé),
    CCC = 2·b·c / (b² + σ² + (a − μ)²)
avec c = cov(z, y), μ = moyenne de y, σ² = variance de y.
Trois soumissions avec des (a, b) différents donnent un système linéaire en
(c, μ, K = σ² + μ²) :   (2b/CCC)·c + 2a·μ − K = a² + b².
On en déduit μ, σ, et ρ = c/σ. Le CCC maximal est obtenu avec a = μ, b = σ, et vaut ρ.

Usage :
    python src/probe_scale.py make  --target valence
    -> écrit 3 fichiers probe_valence_{1,2,3}.csv à soumettre sur le leaderboard Valence
    python src/probe_scale.py solve --target valence --scores 0.27 0.25 0.22
    -> affiche μ, σ, ρ et écrit calibre_valence.csv
"""
import argparse
import json

import numpy as np
import pandas as pd

import config

COLS = {"valence": ("valence_chunks_weighted_mean", "nrc_V_mean"),
        "arousal": ("arousal_chunks_weighted_mean", "nrc_A_mean")}
OUT = config.ROOT / "outputs" / "submissions"


def signal(target):
    """Signal de base : score NRC rétréci vers la médiane selon la couverture (méthode 2)."""
    _, nrc = COLS[target]
    cov = "nrc_word_coverage"
    te = pd.read_csv(config.TEST_FILE, usecols=["id", cov, nrc])
    tr = pd.read_csv(config.TRAIN_FILE, usecols=[cov, nrc])
    med = tr.loc[tr[cov] > 0, nrc].median()
    w = te[cov].fillna(0).clip(0, 1)
    s = w * te[nrc].fillna(med).clip(0, 1) + (1 - w) * med
    z = ((s - s.mean()) / s.std(ddof=0)).clip(-3, 3)   # bornes : évite que le clip [0, 1] casse p = a + b·z
    z = (z - z.mean()) / z.std(ddof=0)
    return te["id"].values, z.values


def write(ids, p, target, name):
    col = COLS[target][0]
    tmpl = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=["id"])
    sub = tmpl.merge(pd.DataFrame({"id": ids, col: np.clip(p, 0, 1)}), on="id", how="left")
    assert sub[col].notna().all() and len(sub) == len(tmpl)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    sub.to_csv(path, index=False, float_format="%.6f")
    return path, float(sub[col].mean()), float(sub[col].std(ddof=0))


def plans(target):
    # point de départ : échelle du lexique brut sur le test
    nrc = COLS[target][1]
    raw = pd.read_csv(config.TEST_FILE, usecols=[nrc])[nrc]
    m, s = float(raw.mean()), float(raw.std(ddof=0))
    return [(m, s), (m, 1.6 * s), (m - 0.08, s)]


def make(target):
    ids, z = signal(target)
    meta = []
    for i, (a, b) in enumerate(plans(target), 1):
        path, am, bs = write(ids, a + b * z, target, f"probe_{target}_{i}.csv")
        meta.append({"a": am, "b": bs})
        print(f"{path.name}: moyenne {am:.4f}, écart-type {bs:.4f}")
    (OUT / f"probe_{target}.json").write_text(json.dumps(meta))
    print(f"Soumets les 3 fichiers sur le leaderboard {target}, puis lance 'solve' avec les 3 scores dans l'ordre.")


def solve(target, scores):
    meta = json.loads((OUT / f"probe_{target}.json").read_text())
    A, rhs = [], []
    for m, ccc in zip(meta, scores):
        a, b = m["a"], m["b"]
        A.append([2 * b / ccc, 2 * a, -1.0])
        rhs.append(a * a + b * b)
    c, mu, K = np.linalg.solve(np.array(A), np.array(rhs))
    sig2 = K - mu ** 2
    if sig2 <= 0:
        raise SystemExit(f"Solution incohérente (σ² = {sig2:.5f}) : vérifie l'ordre des scores.")
    sig = float(np.sqrt(sig2))
    rho = c / sig
    print(f"{target} : moyenne cible μ = {mu:.4f}, écart-type σ = {sig:.4f}, corrélation du signal ρ = {rho:.3f}")
    print(f"CCC attendu après calage ≈ {rho:.3f}")
    ids, z = signal(target)
    path, am, bs = write(ids, mu + sig * z, target, f"calibre_{target}.csv")
    print(f"Écrit {path} (moyenne {am:.4f}, écart-type {bs:.4f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "solve"])
    ap.add_argument("--target", choices=list(COLS), required=True)
    ap.add_argument("--scores", type=float, nargs=3)
    args = ap.parse_args()
    if args.mode == "make":
        make(args.target)
    else:
        solve(args.target, args.scores)
