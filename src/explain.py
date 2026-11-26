"""Explicabilité et équité, pour la démarche scientifique et le pitch.

Deux commandes :

1) Importance des variables (par permutation, avec la métrique officielle) :
       python src/explain.py importance --model lgbm
   Principe : on entraîne sur les plis 1..K-1, puis on mélange une colonne à la fois dans le pli 0.
   Plus le score se dégrade, plus la variable compte. Fonctionne avec n'importe quel modèle
   et s'exprime en colonnes d'origine (pas en colonnes one-hot).
   Écrit outputs/importance_<modele>.csv et outputs/importance_<modele>.png.

2) Équité : le modèle se trompe-t-il plus sur certains groupes ?
       python src/explain.py fairness --run 1127_2201_lgbm --group region
   Utilise les prédictions hors pli d'un run : score officiel, taux d'erreur et effectif par groupe.
   Écrit outputs/fairness_<run>_<groupe>.csv.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

import config
import metric
from features import add_features, build_preprocessor, feature_columns
from models import get_model
from train import predict, score


def encode_target(train):
    if config.TASK == "regression":
        return train[config.TARGET].to_numpy(dtype=float), None
    enc = LabelEncoder()
    return enc.fit_transform(train[config.TARGET]), enc.classes_


def importance(args):
    train = add_features(pd.read_csv(config.FOLDS_FILE))
    cols = feature_columns(train)
    y, classes = encode_target(train)
    n_out = 1 if classes is None else len(classes)
    folds = train["fold"].to_numpy()
    k = max(folds) if config.FOLD_STRATEGY == "time" else 0
    tr, va = (folds < k) if config.FOLD_STRATEGY == "time" else (folds != k), folds == k

    model, family = get_model(args.model)
    pipe = Pipeline([("prep", build_preprocessor(train.loc[tr, cols], cols, family)), ("model", model)])
    pipe.fit(train.loc[tr, cols], y[tr])
    X_va = train.loc[va, cols].reset_index(drop=True)
    base = score(y[va], np.asarray(predict(pipe, X_va)).reshape(len(X_va), n_out), n_out)
    print(f"Score de référence sur le pli {k} : {base:.5f}")

    rng = np.random.default_rng(config.SEED)
    drops = {}
    for c in cols:
        losses = []
        for _ in range(args.repeats):
            X_perm = X_va.copy()
            X_perm[c] = rng.permutation(X_perm[c].to_numpy())
            s = score(y[va], np.asarray(predict(pipe, X_perm)).reshape(len(X_va), n_out), n_out)
            losses.append(base - s if metric.GREATER_IS_BETTER else s - base)
        drops[c] = float(np.mean(losses))

    imp = pd.Series(drops).sort_values(ascending=False)
    print("\nPerte de score quand on mélange la variable (plus grand = plus important) :")
    print(imp.round(5).head(25).to_string())
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    imp.rename("perte_de_score").to_csv(config.OUTPUT_DIR / f"importance_{args.model}.csv")
    plot_importance(imp.head(15), config.OUTPUT_DIR / f"importance_{args.model}.png", args.model)


def plot_importance(imp, path, model_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(imp) + 1.5))
    imp[::-1].plot.barh(ax=ax, color="#3b6ea5")
    ax.set_xlabel(f"Perte de {config.METRIC} quand la variable est mélangée")
    ax.set_title(f"Variables les plus utiles au modèle {model_name}")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Graphique écrit : {path}")


def fairness(args):
    train = pd.read_csv(config.FOLDS_FILE)
    y, classes = encode_target(train)
    oof = np.load(config.OUTPUT_DIR / "oof" / f"{args.run}.npy")
    n_out = oof.shape[1]
    rows = ~np.isnan(oof).any(axis=1)
    groups = train[args.group].map(lambda v: "Manquant" if pd.isna(v) else str(v))

    records = []
    for g in groups[rows].unique():
        m = rows & (groups == g).to_numpy()
        rec = {"groupe": g, "effectif": int(m.sum()), f"{config.METRIC}": score(y[m], oof[m], n_out)}
        if config.TASK == "regression":
            rec["erreur_absolue_moyenne"] = float(np.mean(np.abs(y[m] - oof[m].ravel())))
        else:
            rec["taux_erreur"] = float(np.mean(oof[m].argmax(axis=1) != y[m]))
            if config.TASK == "binary":
                rec["taux_predit_positif"] = float(np.mean(oof[m].argmax(axis=1) == 1))
                rec["taux_reel_positif"] = float(np.mean(y[m] == 1))
        records.append(rec)

    table = pd.DataFrame(records).sort_values("effectif", ascending=False)
    print(f"Performance du run {args.run} par modalité de « {args.group} » (prédictions hors pli) :")
    print(table.round(4).to_string(index=False))
    err_col = "erreur_absolue_moyenne" if config.TASK == "regression" else "taux_erreur"
    worst, best = table[err_col].max(), table[err_col].min()
    print(f"\nÉcart entre le groupe le mieux et le moins bien servi : {worst - best:.4f} ({err_col})")
    out = config.OUTPUT_DIR / f"fairness_{args.run}_{args.group}.csv"
    table.to_csv(out, index=False)
    print(f"Tableau écrit : {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("importance")
    pi.add_argument("--model", required=True)
    pi.add_argument("--repeats", type=int, default=3)
    pf = sub.add_parser("fairness")
    pf.add_argument("--run", required=True, help="run_id lu dans outputs/experiments.csv")
    pf.add_argument("--group", required=True, help="colonne qui définit les groupes")
    args = p.parse_args()
    importance(args) if args.cmd == "importance" else fairness(args)
