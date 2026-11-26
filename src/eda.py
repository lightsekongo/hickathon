"""État des lieux rapide des données, à lancer en tout premier.

Usage : python src/eda.py

Affiche : taille, types de colonnes, valeurs manquantes, doublons, distribution de la cible,
asymétries, paires de variables très corrélées, variables suspectes de fuite,
et une validation adverse (le train et le test se ressemblent-ils ?).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OrdinalEncoder

import config
from features import add_features, describe_columns, feature_columns, split_column_types


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main():
    train = add_features(pd.read_csv(config.TRAIN_FILE))
    test = add_features(pd.read_csv(config.TEST_FILE)) if config.TEST_FILE.exists() else None
    cols = feature_columns(train)

    section("Taille")
    print(f"train : {train.shape}" + (f"   test : {test.shape}" if test is not None else "   (pas de test)"))

    section("Types de colonnes détectés")
    print(describe_columns(train, cols))

    section("Valeurs manquantes (train)")
    miss = train[cols].isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    print(miss.round(3).to_string() if len(miss) else "aucune")

    section("Doublons")
    print(f"lignes strictement identiques : {train.duplicated().sum()}")
    if config.ID_COL and config.ID_COL in train:
        print(f"identifiants en double : {train[config.ID_COL].duplicated().sum()}")
    print(f"mêmes variables, cible différente : "
          f"{(train.groupby(cols, dropna=False)[config.TARGET].nunique() > 1).sum() if len(cols) < 60 else 'non calculé'}")

    section(f"Cible : {config.TARGET}")
    y = train[config.TARGET]
    if config.TASK == "regression":
        print(y.describe().round(3).to_string())
        print(f"asymétrie : {y.skew():.2f}   part de valeurs nulles : {(y == 0).mean():.3f}")
    else:
        print(y.value_counts(normalize=True).round(3).to_string())

    numeric, binary, _, _ = split_column_types(train, cols)
    if numeric:
        section("Asymétrie des continues (|asymétrie| > 1 = transformer pour un modèle linéaire)")
        print(train[numeric].skew().sort_values(key=np.abs, ascending=False).round(2).head(20).to_string())

        section("Paires très corrélées (|Spearman| > 0.8)")
        corr = train[numeric].corr(method="spearman").abs()
        pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(numeric) for b in numeric[i + 1:] if corr.loc[a, b] > 0.8]
        print("\n".join(f"  {a} ~ {b} : {c:.2f}" for a, b, c in sorted(pairs, key=lambda t: -t[2])) or "aucune")

        if config.TASK == "multiclass":
            section("Lien de chaque continue avec la cible (information mutuelle, plus grand = plus lié)")
            X_num = train[numeric + binary].fillna(train[numeric + binary].median())
            mi = pd.Series(mutual_info_classif(X_num, y, random_state=config.SEED), index=numeric + binary)
            print(mi.sort_values(ascending=False).round(3).head(20).to_string())
        else:
            section("Lien de chaque continue avec la cible (Spearman) — > 0.95 = fuite probable")
            y_num = y if config.TASK == "regression" else pd.Series(pd.factorize(y)[0], index=y.index)
            rho = train[numeric + binary].corrwith(y_num, method="spearman").sort_values(key=np.abs, ascending=False)
            print(rho.round(3).head(20).to_string())
            if (rho.abs() > 0.95).any():
                print("ATTENTION : variable presque égale à la cible, vérifier une fuite.")

    if test is not None:
        section("Validation adverse : un modèle arrive-t-il à distinguer train et test ?")
        both = pd.concat([train[cols], test[cols]], ignore_index=True)
        is_test = np.r_[np.zeros(len(train)), np.ones(len(test))]
        cat_cols = [c for c in cols if not pd.api.types.is_numeric_dtype(both[c])]
        if cat_cols:
            both[cat_cols] = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit_transform(
                both[cat_cols].astype(str))
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=config.SEED)
        cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
        proba = cross_val_predict(clf, both, is_test, cv=cv, method="predict_proba")[:, 1]
        auc = roc_auc_score(is_test, proba)
        print(f"AUC = {auc:.3f}  (0.5 = train et test se ressemblent ; > 0.7 = décalage, prudence avec la validation)")
        if auc > 0.7:
            clf.fit(both, is_test)
            from sklearn.inspection import permutation_importance
            imp = permutation_importance(clf, both, is_test, n_repeats=3, random_state=config.SEED, scoring="roc_auc")
            top = pd.Series(imp.importances_mean, index=cols).sort_values(ascending=False).head(10)
            print("Variables qui trahissent le plus la différence :")
            print(top.round(4).to_string())


if __name__ == "__main__":
    main()
