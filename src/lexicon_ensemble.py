"""Moyenne optimale de plusieurs lexiques (NRC, VADER, Hu-Liu) pour la valence, et gain attendu.

Modèle : chaque lexique S_i = lambda_i * F + e_i, où F = « valence lexicale » commune.
La cible y n'est liée aux lexiques qu'à travers F : rho_L = lambda_L * r(y, F) = 0.47.
Le score factoriel f a une fiabilité R = corr(f, F), donc rho_f ≈ r(y, F) * R = 0.47 * R / lambda_L.
Sur les textes français, seul L existe : rho y reste 0.47.

Lit outputs/signaux_test.parquet (produit par offline_signals.py).
Usage : python src/lexicon_ensemble.py
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis

import config

RHO_L, MU_V, SIG_V = 0.47, 0.4848, 0.0818
COL_V = "valence_chunks_weighted_mean"
OUT = config.ROOT / "outputs"
LEX = ["L", "vader_posneg", "huliu", "vader_compound"]


def main():
    s = pd.read_parquet(OUT / "signaux_test.parquet")
    en = s["vader_posneg"].notna().values
    Z = s.loc[en, LEX].values
    print("Corrélations entre lexiques (textes anglais) :")
    print(pd.DataFrame(Z, columns=LEX).corr().round(3).to_string())

    fa = FactorAnalysis(n_components=1, random_state=42).fit(Z)
    lam, psi = fa.components_[0], fa.noise_variance_
    if lam[0] < 0:
        lam = -lam
    w = lam / psi
    f = Z @ w
    R = float(np.sqrt((w @ lam) ** 2 / (w @ (np.outer(lam, lam) + np.diag(psi)) @ w)))
    lam_L = lam[0] / np.sqrt(lam[0] ** 2 + psi[0])
    r_yF = RHO_L / lam_L
    rho_en = r_yF * R
    share_en = en.mean()
    print(f"\nCharges : {dict(zip(LEX, np.round(lam, 3)))}")
    print(f"Poids   : {dict(zip(LEX, np.round(w / w.sum(), 3)))}")
    print(f"Fiabilité de L {lam_L:.3f} -> du score combiné {R:.3f}")
    print(f"rho attendu : anglais {RHO_L:.2f} -> {rho_en:.3f} | ensemble ≈ "
          f"{share_en * rho_en + (1 - share_en) * RHO_L:.3f} (approximation, hypothèse : y lié aux lexiques via F seulement)")

    # signal final : score combiné en anglais, L en français, mis à la même échelle
    fz = (f - f.mean()) / f.std()
    z = s["L"].values.copy()
    z[en] = fz
    z = (z - z.mean()) / z.std()
    p = np.clip(MU_V + SIG_V * z, 0, 1)
    tmpl = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=["id"])
    sub = tmpl.merge(pd.DataFrame({"id": s["id"], COL_V: p}), on="id", how="left")
    assert sub[COL_V].notna().all() and len(sub) == len(tmpl)
    sub.to_csv(OUT / "submissions" / "valence_lexiques.csv", index=False, float_format="%.6f")
    print("Écrit outputs/submissions/valence_lexiques.csv (NE PAS soumettre avant d'en parler)")


if __name__ == "__main__":
    main()
