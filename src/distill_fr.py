"""Valence : mélange de lexiques en anglais + transfert vers le français, avec validation hors ligne.

Problème : VADER et Hu-Liu n'existent qu'en anglais. Idée (distillation) : sur les textes anglais,
apprendre à prédire le score combiné des lexiques (« professeur ») à partir de variables qui existent
aussi en français (NRC traduit, ctx, ponctuation, longueur, marqueurs natifs). Puis appliquer ce
modèle aux textes français.

Validation hors ligne (sans étiquette) : on entraîne sur une source anglaise et on teste sur l'autre.
Si le modèle reproduit le professeur mieux que le lexique NRC seul, sur une source jamais vue,
le transfert vers le français a de bonnes chances de fonctionner.

Lit outputs/signaux_test.parquet (offline_signals.py) et data/x_test_final.csv.
Usage : python src/distill_fr.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import config

MU_V, SIG_V = 0.4848, 0.0818
COL_V = "valence_chunks_weighted_mean"
OUT = config.ROOT / "outputs"
EN = ["uk_commons", "us_congress"]
FR = ["assemblee", "senat"]


def z(x):
    x = np.asarray(x, float)
    return (x - np.nanmean(x)) / np.nanstd(x)


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def main():
    s = pd.read_parquet(OUT / "signaux_test.parquet")
    head = pd.read_csv(config.TEST_FILE, nrows=0).columns
    feats = [c for c in head if c.startswith(("nrc_", "ctx_", "native_", "log_n_")) or c in (
        "mean_word_length", "std_word_length", "type_token_ratio", "question_density", "exclamation_density",
        "ellipsis_density", "comma_density", "uppercase_word_fraction", "negation_word_fraction",
        "question_present", "exclamation_present", "interruption_cue_present", "repeated_punctuation_density")]
    te = pd.read_csv(config.TEST_FILE, usecols=["id", "source", *feats])
    te = te.merge(s[["id", "L", "vader_posneg", "huliu"]], on="id", how="left")
    en = te["source"].isin(EN).values
    print(f"{len(feats)} variables communes aux deux langues")

    # professeur : moyenne pondérée des 3 lexiques (charges du modèle à un facteur, cf. lexicon_ensemble)
    T = te.loc[en, ["L", "vader_posneg", "huliu"]].values
    r = np.corrcoef(T.T)
    lam = np.sqrt([r[0, 1] * r[0, 2] / r[1, 2], r[0, 1] * r[1, 2] / r[0, 2], r[0, 2] * r[1, 2] / r[0, 1]])
    w = lam / (1 - lam ** 2)
    teacher = z(T @ w)
    print(f"Charges NRC / VADER / Hu-Liu : {np.round(lam, 3)} | poids {np.round(w / w.sum(), 3)}")

    X = te[feats].values.astype(np.float32)
    Xen, Len, src = X[en], te.loc[en, "L"].values, te.loc[en, "source"].values

    def model():
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
                                             min_samples_leaf=100, l2_regularization=1.0, random_state=42)

    print("\n=== Validation croisée par source (entraîné sur l'une, testé sur l'autre) ===")
    ok = True
    for a, b in [(EN[0], EN[1]), (EN[1], EN[0])]:
        m = model().fit(Xen[src == a], teacher[src == a])
        p = m.predict(Xen[src == b])
        c_model, c_L = corr(p, teacher[src == b]), corr(Len[src == b], teacher[src == b])
        print(f"  {a} -> {b} : corr(modèle, professeur) {c_model:.3f} | corr(NRC seul, professeur) {c_L:.3f}")
        ok &= c_model > c_L + 0.03
    print("Transfert jugé UTILE" if ok else "Transfert NON concluant : le français garde NRC seul")

    # signal final par langue, chaque partie remise à l'échelle de L dans sa langue
    final = np.empty(len(te))
    L_all = te["L"].values
    final[en] = teacher
    fr = ~en
    if ok:
        m = model().fit(Xen, teacher)
        final[fr] = m.predict(X[fr])
        print(f"corr(distillé, NRC) sur le français : {corr(final[fr], L_all[fr]):.3f}")
    else:
        final[fr] = L_all[fr]
    for mask in (en, fr):
        final[mask] = L_all[mask].mean() + L_all[mask].std() * z(final[mask])
    p = np.clip(MU_V + SIG_V * z(final), 0, 1)

    tmpl = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=["id"])
    sub = tmpl.merge(pd.DataFrame({"id": te["id"], COL_V: p}), on="id", how="left")
    assert sub[COL_V].notna().all() and len(sub) == len(tmpl)
    name = "valence_en_fr.csv" if ok else "valence_en_seul.csv"
    sub.to_csv(OUT / "submissions" / name, index=False, float_format="%.6f")
    print(f"Écrit outputs/submissions/{name}")


if __name__ == "__main__":
    main()
