"""Signaux de valence hors ligne, estimation de leur qualité sans étiquette, combinaison calée.

Idée (transfert de corrélation) : on connaît la corrélation du lexique L avec la vraie valence,
rho_L = 0.47 (mesurée par probe_scale). Si un signal S et L mesurent la cible avec des bruits
indépendants, corr(S, L) = rho_S * rho_L, donc rho_S ≈ corr(S, L) / rho_L.
Estimation optimiste si S et L partagent des erreurs (mêmes mots) : sert à CLASSER les signaux.

Étapes :
1. signaux : lexique NRC (L), statistiques NRC/ctx/frames fournies, VADER et Hu-Liu (NLTK, anglais)
2. tableau des rho estimés
3. modèle à un facteur sur les signaux retenus -> score consensus, rho estimé SANS L (non biaisé par L)
4. soumission valence calée (mu, sigma mesurés) + diagnostics pour l'arousal

Usage : python src/offline_signals.py
Prérequis (une fois) : pip install nltk ; python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('opinion_lexicon')"
"""
import re
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis

import config

RHO_L = 0.47
MU_V, SIG_V = 0.4848, 0.0818
EN = ["uk_commons", "us_congress"]
COL_V = "valence_chunks_weighted_mean"
OUT = config.ROOT / "outputs"

FEATS = ["nrc_word_coverage", "nrc_V_mean", "nrc_V_median", "nrc_V_fraction_above_060", "nrc_V_fraction_below_040",
         "nrc_A_mean", "ctx_extreme_positive_fraction", "ctx_extreme_negative_fraction",
         "en_positive_frame_density", "en_negative_frame_density",
         "native_positive_frame_density", "native_negative_frame_density",
         "exclamation_density", "question_density", "log_n_words", "en_confrontation_density",
         "native_interruption_cue", "interruption_cue_present"]


def zs(x):
    """Standardise, borne à ±3, re-standardise (NaN conservés)."""
    x = pd.Series(x, dtype="float64")
    z = ((x - x.mean()) / x.std()).clip(-3, 3)
    return ((z - z.mean()) / z.std()).values


def nltk_signals(texts, is_en):
    import nltk
    from nltk.corpus import opinion_lexicon
    from nltk.sentiment import SentimentIntensityAnalyzer
    for res, path in [("vader_lexicon", "sentiment/vader_lexicon.zip"), ("opinion_lexicon", "corpora/opinion_lexicon")]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(res, quiet=True)
    sia = SentimentIntensityAnalyzer()
    pos, neg = set(opinion_lexicon.positive()), set(opinion_lexicon.negative())
    tok = re.compile(r"[a-z']+")

    u = pd.Series(texts[is_en]).drop_duplicates()
    t0 = time.time()
    rows = {}
    for i, t in enumerate(u):
        s = sia.polarity_scores(t)
        w = tok.findall(t.lower())
        p, n = sum(x in pos for x in w), sum(x in neg for x in w)
        rows[t] = (s["compound"], s["pos"] - s["neg"], 1 - s["neu"], s["neg"], (p - n) / (p + n + 1))
        if i % 20000 == 0:
            print(f"  NLTK {i:,}/{len(u):,} textes ({time.time() - t0:.0f} s)", flush=True)
    names = ["vader_compound", "vader_posneg", "vader_intensity", "vader_neg", "huliu"]
    out = {k: np.full(len(texts), np.nan) for k in names}
    idx = np.where(is_en)[0]
    vals = np.array([rows[texts[i]] for i in idx])
    for j, k in enumerate(names):
        out[k][idx] = vals[:, j]
    return out


def consensus(S, ref):
    """Modèle à un facteur (scores de Thomson, robustes aux valeurs manquantes)."""
    names = list(S)
    Z = np.column_stack([S[k] for k in names])
    comp = np.isfinite(Z).all(1)
    sub = np.where(comp)[0]
    if len(sub) > 200_000:
        sub = np.random.RandomState(42).choice(sub, 200_000, replace=False)
    fa = FactorAnalysis(n_components=1, random_state=42).fit(Z[sub])
    lam, psi = fa.components_[0], np.maximum(fa.noise_variance_, 1e-3)
    a, b = lam / psi, lam ** 2 / psi
    av = np.isfinite(Z)
    f = (np.where(av, Z, 0) * a).sum(1) / (1 + (av * b).sum(1))
    if corr(f, ref) < 0:          # orientation : même sens que le lexique
        f, lam = -f, -lam
    info = pd.DataFrame({"charge": lam, "bruit": psi, "poids": b / b.sum()}, index=names).round(3)
    return f, info


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def main():
    te = pd.read_csv(config.TEST_FILE, usecols=["id", "clean_text", "source", *FEATS], keep_default_na=False)
    is_en = te["source"].isin(EN).values
    print(f"{len(te):,} textes de test, dont {is_en.sum():,} en anglais")

    # 1. signal de référence L (identique à probe_scale)
    w = te["nrc_word_coverage"].clip(0, 1)
    med = te.loc[w > 0, "nrc_V_mean"].median()
    L = zs(w * te["nrc_V_mean"] + (1 - w) * med)

    sig = {
        "nrc_median": zs(te["nrc_V_median"]),
        "nrc_balance": zs(te["nrc_V_fraction_above_060"] - te["nrc_V_fraction_below_040"]),
        "ctx_balance": zs(te["ctx_extreme_positive_fraction"] - te["ctx_extreme_negative_fraction"]),
        "native_frame": zs(te["native_positive_frame_density"] - te["native_negative_frame_density"]),
        "en_frame": zs(np.where(is_en, te["en_positive_frame_density"] - te["en_negative_frame_density"], np.nan)),
    }
    print("Calcul VADER et Hu-Liu sur les textes anglais (quelques minutes)...")
    nl = nltk_signals(te["clean_text"].values, is_en)
    for k in ["vader_compound", "vader_posneg", "huliu"]:
        sig[k] = zs(nl[k])

    # 2. rho estimés
    tab = pd.DataFrame({k: {"corr_avec_L": corr(s, L), "rho_estime": corr(s, L) / RHO_L,
                            "couverture": np.isfinite(s).mean()} for k, s in sig.items()}).T
    print("\n=== Qualité estimée des signaux de valence (rho_estime = corr avec L / 0.47) ===")
    print(tab.sort_values("rho_estime", ascending=False).round(3).to_string())
    print("Attention : nrc_* partagent les mêmes mots que L -> estimation gonflée. Les signaux"
          " indépendants (vader, huliu, frames) sont les plus fiables à lire.")

    # 3. consensus : sans L (pour estimer sa qualité honnêtement) puis avec L
    indep = {k: sig[k] for k in ["vader_compound", "huliu", "native_frame", "en_frame", "ctx_balance"]}
    c_wo, info_wo = consensus(indep, L)
    print(f"\n=== Consensus SANS L ===\n{info_wo.to_string()}")
    print(f"rho estimé du consensus sans L : {corr(c_wo, L) / RHO_L:.3f}")

    full = {"L": L, **indep}
    c_all, info_all = consensus(full, L)
    print(f"\n=== Consensus AVEC L (soumission) ===\n{info_all.to_string()}")

    # 4. soumission valence calée
    z = zs(c_all)
    p = np.clip(MU_V + SIG_V * z, 0, 1)
    tmpl = pd.read_csv(config.SUBMISSION_TEMPLATE, usecols=["id"])
    sub = tmpl.merge(pd.DataFrame({"id": te["id"], COL_V: p}), on="id", how="left")
    assert sub[COL_V].notna().all() and len(sub) == len(tmpl)
    (OUT / "submissions").mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT / "submissions" / "valence_consensus.csv", index=False, float_format="%.6f")
    print(f"\nÉcrit outputs/submissions/valence_consensus.csv (moyenne {p.mean():.4f}, écart-type {p.std():.4f})")

    # 5. diagnostics arousal : liens entre les hypothèses (pas de soumission)
    V = zs(c_all)
    hyp = pd.DataFrame({
        "intensite_|V|": zs(np.abs(V)),
        "conflit_-V": -V,
        "brievete_-longueur": zs(-te["log_n_words"]),
        "exclamation": zs(te["exclamation_density"]),
        "vader_intensite": zs(nl["vader_intensity"]),
        "vader_neg": zs(nl["vader_neg"]),
        "confrontation": zs(np.where(is_en, te["en_confrontation_density"], np.nan)),
        "interruption": zs(te["interruption_cue_present"].astype(float)),
        "nrc_A_mean": zs(te["nrc_A_mean"]),
    })
    print("\n=== Arousal : corrélations entre hypothèses (nrc_A_mean a rho ≈ 0.1 avec la cible) ===")
    print(hyp.corr().round(2).to_string())

    keep = pd.DataFrame({"id": te["id"], "L": L, "consensus_V": c_all, **{k: v for k, v in sig.items()},
                         **{f"nltk_{k}": v for k, v in nl.items()}})
    keep.to_parquet(OUT / "signaux_test.parquet", index=False)
    print("Signaux sauvegardés dans outputs/signaux_test.parquet")


if __name__ == "__main__":
    main()
