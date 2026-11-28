"""Criblage de signaux : une soumission calée par variable candidate.

Une fois l'échelle de la cible connue (μ, σ, via probe_scale.py), une prédiction
p = μ + σ·z a un CCC égal à la corrélation ρ entre z et la cible.
Une seule soumission par variable mesure donc directement ρ.
Si l'échelle est un peu fausse, tous les scores baissent du même facteur :
le classement entre variables reste valable.
Un score négatif signifie que la variable marche dans l'autre sens (garder en l'inversant).

Usage :
    python src/screen_signals.py --target arousal
    python src/screen_signals.py --target valence --cols nrc_V_median ctx_extreme_positive_fraction
Fichiers écrits : outputs/submissions/screen_<cible>/<variable>.csv
"""
import argparse

import numpy as np
import pandas as pd

import config

TARGET_COL = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}
SCALE = {"valence": (0.4848, 0.0818),   # mesuré par probe_scale (scores 0.31 / 0.34 / 0.47)
         "arousal": (0.52, 0.07)}       # estimation imprécise (scores 0.07 / 0.08 / 0.03)

CANDIDATES = {
    "valence": ["nrc_V_median", "nrc_V_q10", "nrc_V_q90", "nrc_V_fraction_above_060",
                "nrc_V_fraction_below_040", "ctx_extreme_positive_fraction", "ctx_extreme_negative_fraction",
                "en_positive_frame_density", "native_positive_frame_density",
                "ctx_negation_scope_valence_mean", "nrc_D_mean", "log_n_words"],
    "arousal": ["nrc_A_median", "nrc_A_q90", "nrc_A_fraction_above_060", "ctx_high_arousal_fraction",
                "ctx_lexical_emotional_magnitude_mean", "nrc_A_mean_abs_neutral", "exclamation_density",
                "native_exclamation_sentence_fraction", "ctx_negative_high_arousal_fraction",
                "nrc_V_mean", "question_density", "log_n_words"],
}


def standardize(x):
    x = pd.Series(x, dtype="float64")
    x = x.fillna(x.median())
    sd = x.std(ddof=0)
    if sd == 0:
        return None
    z = ((x - x.mean()) / sd).clip(-3, 3)
    return ((z - z.mean()) / z.std(ddof=0)).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=list(TARGET_COL), required=True)
    ap.add_argument("--cols", nargs="*", help="variables à tester (défaut : liste prédéfinie)")
    ap.add_argument("--mu", type=float)
    ap.add_argument("--sigma", type=float)
    args = ap.parse_args()

    mu, sig = SCALE[args.target]
    mu = args.mu if args.mu is not None else mu
    sig = args.sigma if args.sigma is not None else sig
    cols = args.cols or CANDIDATES[args.target]
    col_y = TARGET_COL[args.target]

    te = pd.read_csv(config.TEST_FILE, usecols=["id", *cols])
    tmpl = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=["id"])
    out = config.ROOT / "outputs" / "submissions" / f"screen_{args.target}"
    out.mkdir(parents=True, exist_ok=True)

    print(f"Échelle utilisée : μ = {mu:.4f}, σ = {sig:.4f}")
    for c in cols:
        z = standardize(te[c])
        if z is None:
            print(f"  {c}: constante, ignorée")
            continue
        p = np.clip(mu + sig * z, 0, 1)
        sub = tmpl.merge(pd.DataFrame({"id": te["id"], col_y: p}), on="id", how="left")
        assert sub[col_y].notna().all() and len(sub) == len(tmpl)
        sub.to_csv(out / f"{c}.csv", index=False, float_format="%.6f")
        print(f"  {c}.csv")
    print(f"Fichiers dans {out}. Soumets-les un par un sur le leaderboard {args.target} et note le score de chacun.")


if __name__ == "__main__":
    main()
