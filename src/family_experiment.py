"""Personne 1 : LightGBM sur les mesures fournies, famille de variables par famille de variables.

Pour chaque cible (valence, arousal), sur les plis communs de data/train_folds.csv :
  1. toutes les familles ensemble                       -> le score de référence
  2. chaque famille SEULE                               -> que vaut-elle à elle seule ?
  3. toutes les familles SAUF une (avec --ablation)     -> qu'apporte-t-elle en plus des autres ?
Affiche et sauvegarde : score moyen ± écart-type, durée, top 15 des variables, part de chaque famille.

Prérequis : python src/prepare_data.py (Parquet + plis groupés par texte + cibles jointes par id).

Usage :
    python src/family_experiment.py --sample 50000                  # essai rapide, les deux cibles
    python src/family_experiment.py --sample 200000 --ablation      # version complète
    python src/family_experiment.py --sample 200000 --weights       # pondère les textes très répétés

Familles : celles du dictionnaire présentes dans les données, plus C = contexte (source, année).
`id` n'est jamais utilisé (il trahit le fichier d'origine).

Sorties dans outputs/family_experiment/ :
    resultats.csv, top_variables_<cible>.csv, familles_<cible>.png
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import config

# LightGBM récent préfère eval_X/eval_y ; eval_set marche partout, on masque juste l'avertissement
warnings.filterwarnings("ignore", message=".*eval_set.*")

FAMILY_NAMES = {
    "C": "Contexte (source, année)",
    "A": "Longueur, style et ponctuation",
    "B": "Lexique NRC (valence, arousal, dominance)",
    "D": "GloVe (moyenne des vecteurs de mots)",
    "E": "TF-IDF mots (SVD)",
    "F": "Marqueurs dans la langue d'origine",
    "G": "Marqueurs de discours en anglais",
    "H": "Contexte émotionnel NRC",
    "I": "TF-IDF caractères (SVD)",
}

DEFAULT_DICT = config.DATA_DIR / "Features_dictionary_EN_FR.xlsx"


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------
def load_families(dict_path: Path, columns) -> dict:
    """Lit le dictionnaire des variables et renvoie {famille: [colonnes présentes dans les données]}.

    Ajoute la famille C (contexte : source et année), absente du dictionnaire.
    """
    d = pd.read_excel(dict_path, sheet_name="English")
    families = {}
    context = [c for c in (config.SOURCE_COL, "year") if c in columns]
    if context:
        families["C"] = context
    for fam, group in d.groupby("Family"):
        cols = [c for c in group["Exact column"] if c in columns]
        if cols:
            families[fam] = cols
    missing = set(d["Exact column"]) - set(columns)
    if missing:
        absent_fams = sorted(d.loc[d["Exact column"].isin(missing), "Family"].unique())
        print(f"Note : {len(missing)} colonnes du dictionnaire absentes des données (familles {absent_fams})")
    return families


def load_train(sample: int | None, targets):
    """Charge train.parquet sans le texte (inutile ici et lourd), vérifie que les cibles sont là."""
    if not config.TRAIN_PARQUET.exists():
        raise SystemExit("data/train.parquet introuvable : lance d'abord  python src/prepare_data.py")
    import pyarrow.parquet as pq
    available = pq.read_schema(config.TRAIN_PARQUET).names
    missing = [t for t in targets if t not in available]
    if missing:
        raise SystemExit(f"Cibles absentes de train.parquet : {missing}. Quand y_train arrive, mets-le dans data/ "
                         "puis lance  python src/prepare_data.py --only-y")
    cols = [c for c in available if c not in (config.TEXT_COL, config.DATE_COL, "text_group")]
    df = pd.read_parquet(config.TRAIN_PARQUET, columns=cols)
    if sample and sample < len(df):
        # tirage ALÉATOIRE : les fichiers sont triés par source puis date
        df = df.sample(sample, random_state=config.SEED).reset_index(drop=True)
        print(f"Échantillon aléatoire de {sample:,} lignes (scores indicatifs)")
    return df


# ---------------------------------------------------------------------------
# Modèle et score
# ---------------------------------------------------------------------------
def make_model(n_jobs: int, learning_rate: float):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=3000, learning_rate=learning_rate, num_leaves=63, min_child_samples=30,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
                         random_state=config.SEED, n_jobs=n_jobs, verbose=-1)


def fit_with_early_stopping(model, X_tr, y_tr, w_tr=None):
    """Arrêt anticipé sur 10 % de l'entraînement du pli (jamais sur le pli de validation : pas de fuite)."""
    import lightgbm as lgb
    rng = np.random.default_rng(config.SEED)
    inner = rng.random(len(y_tr)) < 0.1
    w_fit = None if w_tr is None else w_tr[~inner]
    model.fit(X_tr[~inner], y_tr[~inner], sample_weight=w_fit, eval_set=[(X_tr[inner], y_tr[inner])],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return model


def scores(y, p) -> dict:
    """Plusieurs métriques de régression : on ne sait pas encore laquelle le classement utilise."""
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    r2 = float(1 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2))
    pearson = float(np.corrcoef(y, p)[0, 1])
    return {"rmse": rmse, "r2": r2, "pearson": pearson}


def cross_validate(df, cols, target, n_jobs, learning_rate, weights=None):
    """Validation croisée sur la colonne fold commune. Renvoie scores par pli, OOF, importances."""
    folds = df["fold"].to_numpy()
    y = df[target].to_numpy(dtype=float)
    X = df[cols]
    oof = np.full(len(df), np.nan)
    importances = np.zeros(len(cols))
    fold_scores, n_trees = [], []
    for k in sorted(f for f in np.unique(folds) if f >= 0):
        tr = (folds < k) if config.FOLD_STRATEGY == "time" else (folds != k)
        va = folds == k
        tr &= ~np.isnan(y)
        tr &= folds >= 0
        w_tr = None if weights is None else weights[tr]
        model = fit_with_early_stopping(make_model(n_jobs, learning_rate), X[tr], y[tr], w_tr)
        oof[va] = model.predict(X[va])
        n_trees.append(model.best_iteration_ or model.n_estimators)
        ok = va & ~np.isnan(y)
        fold_scores.append(scores(y[ok], oof[ok]))
        importances += model.booster_.feature_importance(importance_type="gain")
    for f_s, n in zip(fold_scores, n_trees):
        f_s["arbres"] = n
    return fold_scores, oof, importances / importances.sum()


def summarize(name, fold_scores, elapsed, n_cols):
    row = {"configuration": name, "n_variables": n_cols, "duree_s": round(elapsed, 1),
           "arbres_moyen": int(np.mean([s["arbres"] for s in fold_scores]))}
    for m in ("rmse", "r2", "pearson"):
        vals = [s[m] for s in fold_scores]
        row[f"{m}_moyenne"] = round(float(np.mean(vals)), 5)
        row[f"{m}_ecart_type"] = round(float(np.std(vals)), 5)
    print(f"  {name:<52} RMSE {row['rmse_moyenne']:.4f} ± {row['rmse_ecart_type']:.4f} | "
          f"R² {row['r2_moyenne']:.3f} | r {row['pearson_moyenne']:.3f} | {n_cols:>3} var. | {elapsed:5.0f} s")
    return row


# ---------------------------------------------------------------------------
# Graphique
# ---------------------------------------------------------------------------
def plot_families(rows, target, baseline_r2, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    alone = [r for r in rows if r["type"] == "seule"]
    alone.sort(key=lambda r: r["r2_moyenne"])
    labels = [r["configuration"].replace("seule : ", "") for r in alone]
    vals = [r["r2_moyenne"] for r in alone]
    errs = [r["r2_ecart_type"] for r in alone]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(alone) + 1.8))
    ax.barh(labels, vals, xerr=errs, color="#3b6ea5", capsize=3)
    ax.axvline(baseline_r2, color="#c0392b", ls="--", label=f"toutes les familles (R² = {baseline_r2:.3f})")
    ax.set_xlabel("R² en validation croisée (moyenne ± écart-type sur les plis)")
    ax.set_title(f"{target} : ce que chaque famille de variables explique à elle seule")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Expérience
# ---------------------------------------------------------------------------
def run(args):
    out_dir = config.OUTPUT_DIR / "family_experiment"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_train(args.sample, args.targets)
    weights = None
    if args.weights:
        weights = (1 / np.sqrt(df["text_count"].to_numpy(dtype=float))).astype("float32")
        print("Pondération 1/sqrt(nombre de répétitions du texte) activée")
    families = load_families(Path(args.dictionary), df.columns)
    all_cols = [c for cols in families.values() for c in cols]
    print("Familles trouvées :")
    for f, cols in families.items():
        print(f"  {f} · {FAMILY_NAMES.get(f, f):<45} {len(cols):>3} variables")

    results = []
    for target in args.targets:
        if target not in df.columns:
            raise SystemExit(f"Cible '{target}' absente des données. Colonnes possibles : {list(df.columns)[:20]}...")
        print(f"\n=== Cible : {target} ===")
        rows = []

        t0 = time.time()
        fs, oof, imp = cross_validate(df, all_cols, target, args.n_jobs, args.lr, weights)
        base = summarize("toutes les familles", fs, time.time() - t0, len(all_cols))
        base["type"] = "toutes"
        rows.append(base)
        np.save(out_dir / f"oof_toutes_{target}.npy", oof)   # même ordre que l'échantillon utilisé

        imp_s = pd.Series(imp, index=all_cols).sort_values(ascending=False)
        fam_of = {c: f for f, cols in families.items() for c in cols}
        top = imp_s.head(15).rename("part_du_gain").to_frame()
        top["famille"] = [f"{fam_of[c]} · {FAMILY_NAMES.get(fam_of[c], '')}" for c in top.index]
        top.to_csv(out_dir / f"top_variables_{target}.csv")
        print("\n  Top 15 des variables (part du gain total des arbres) :")
        for c, r in top.iterrows():
            print(f"    {c:<40} {r.part_du_gain:6.1%}   {r.famille}")
        fam_share = imp_s.groupby(lambda c: fam_of[c]).sum().sort_values(ascending=False)
        print("\n  Part du gain par famille :")
        for f, v in fam_share.items():
            print(f"    {f} · {FAMILY_NAMES.get(f, f):<45} {v:6.1%}")
        print()

        for f, cols in families.items():
            t0 = time.time()
            fs, _, _ = cross_validate(df, cols, target, args.n_jobs, args.lr, weights)
            r = summarize(f"seule : {f} · {FAMILY_NAMES.get(f, f)}", fs, time.time() - t0, len(cols))
            r["type"] = "seule"
            rows.append(r)

        if args.ablation:
            print()
            for f in families:
                cols = [c for c in all_cols if c not in families[f]]
                t0 = time.time()
                fs, _, _ = cross_validate(df, cols, target, args.n_jobs, args.lr, weights)
                r = summarize(f"toutes sauf : {f} · {FAMILY_NAMES.get(f, f)}", fs, time.time() - t0, len(cols))
                r["type"] = "sans"
                r["perte_r2_sans_la_famille"] = round(base["r2_moyenne"] - r["r2_moyenne"], 5)
                rows.append(r)

        plot_families(rows, target, base["r2_moyenne"], out_dir / f"familles_{target}.png")
        for r in rows:
            r["cible"] = target
        results.extend(rows)

    res = pd.DataFrame(results)
    res.to_csv(out_dir / "resultats.csv", index=False)
    print(f"\nRésultats écrits dans {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="LightGBM par famille de variables (personne 1)")
    p.add_argument("--targets", nargs="+", default=config.TARGETS, help="colonnes cibles (par défaut : les deux)")
    p.add_argument("--weights", action="store_true", help="pondère chaque ligne par 1/sqrt(nombre de répétitions du texte)")
    p.add_argument("--dictionary", default=str(DEFAULT_DICT), help="chemin du dictionnaire des variables (.xlsx)")
    p.add_argument("--sample", type=int, default=None, help="nombre de lignes pour un essai rapide")
    p.add_argument("--ablation", action="store_true", help="ajoute les essais 'toutes sauf une famille'")
    p.add_argument("--lr", type=float, default=0.1,
                   help="taux d'apprentissage : 0.1 pour comparer vite les familles, 0.03 pour le modèle final")
    p.add_argument("--n-jobs", type=int, default=-1, help="nombre de cœurs pour LightGBM")
    run(p.parse_args())
