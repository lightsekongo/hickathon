"""Crée la colonne de plis, UNE fois, pour toute l'équipe.

Usage : python src/make_folds.py

Écrit data/train_folds.csv = le train + une colonne "fold" (0 à N_FOLDS-1).
Tout le monde évalue ensuite sur exactement les mêmes plis : les scores sont comparables
et les prédictions hors pli peuvent être combinées sans fuite.
Ne relance pas ce script après le début des expériences, sinon les anciens scores ne sont plus comparables.
"""
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit

import config


def main():
    df = pd.read_csv(config.TRAIN_FILE)
    df["fold"] = -1
    y = df[config.TARGET]

    if config.FOLD_STRATEGY == "stratified":
        splitter = StratifiedKFold(config.N_FOLDS, shuffle=True, random_state=config.SEED)
        splits = splitter.split(df, y)
    elif config.FOLD_STRATEGY == "kfold":
        splitter = KFold(config.N_FOLDS, shuffle=True, random_state=config.SEED)
        splits = splitter.split(df)
    elif config.FOLD_STRATEGY == "group":
        if config.GROUP_COL is None:
            raise ValueError("FOLD_STRATEGY='group' : renseigne GROUP_COL dans config.py")
        splitter = GroupKFold(config.N_FOLDS)
        splits = splitter.split(df, y, groups=df[config.GROUP_COL])
    elif config.FOLD_STRATEGY == "time":
        if config.TIME_COL is None:
            raise ValueError("FOLD_STRATEGY='time' : renseigne TIME_COL dans config.py")
        df = df.sort_values(config.TIME_COL).reset_index(drop=True)
        splitter = TimeSeriesSplit(config.N_FOLDS)
        splits = splitter.split(df)
        # Les toutes premières lignes ne sont jamais en validation : elles restent à -1
        # et servent seulement à l'entraînement.
    else:
        raise ValueError(f"FOLD_STRATEGY inconnue : {config.FOLD_STRATEGY}")

    for k, (_, valid_idx) in enumerate(splits):
        df.loc[df.index[valid_idx], "fold"] = k

    df.to_csv(config.FOLDS_FILE, index=False)
    print(f"Plis écrits dans {config.FOLDS_FILE}")
    print(df["fold"].value_counts().sort_index().to_string())
    if config.TASK != "regression":
        print("\nProportion de chaque classe par pli :")
        print(pd.crosstab(df["fold"], df[config.TARGET], normalize="index").round(3).to_string())


if __name__ == "__main__":
    main()
