"""Prépare les données une fois pour toute l'équipe.

Usage :
    python src/prepare_data.py              # premier lancement (conversion + plis)
    python src/prepare_data.py --only-y     # quand y_train arrive : ajoute seulement les cibles

Ce que fait le script :
1. lit x_train_final.csv et x_test_final.csv par morceaux, met les mesures en float32
   et écrit data/train.parquet et data/test.parquet (chargement ensuite 10 fois plus rapide) ;
2. ajoute `year` (tiré de `date`) comme variable de contexte ;
3. crée les plis recommandés par la personne 5 : StratifiedGroupKFold, groupes = texte normalisé
   (minuscules, ponctuation retirée), stratification = source. Les répétitions d'un même texte
   tombent toutes dans le même pli : pas de score trop optimiste ;
4. compte combien de fois chaque texte normalisé apparaît dans le train (`text_count`),
   pour une éventuelle pondération 1/sqrt(nombre) ;
5. écrit data/folds.csv (id -> fold), petit fichier à envoyer à toute l'équipe ;
6. si data/y_train.csv existe, joint les cibles par id.

Rien ici n'utilise les cibles pour construire les plis.
"""
import argparse
import hashlib
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config

try:
    import pyarrow  # noqa: F401  (format Parquet)
except ImportError:
    raise SystemExit("Il manque pyarrow : lance  pip install pyarrow  puis relance ce script.")

NON_FEATURE = [config.ID_COL, config.TEXT_COL, config.DATE_COL, config.SOURCE_COL]


def normalize_text(text) -> str:
    """Minuscules, tout ce qui n'est pas lettre ou chiffre remplacé par un espace."""
    return re.sub(r"[\W_]+", " ", str(text).lower()).strip()


def text_hash(text) -> str:
    return hashlib.md5(normalize_text(text).encode()).hexdigest()


def read_csv_light(path, chunksize=100_000) -> pd.DataFrame:
    """Lit un gros CSV par morceaux et convertit les mesures en float32 pour diviser la mémoire par deux."""
    chunks = []
    for i, chunk in enumerate(pd.read_csv(path, chunksize=chunksize)):
        num = [c for c in chunk.columns if c not in NON_FEATURE and pd.api.types.is_numeric_dtype(chunk[c])]
        chunk[num] = chunk[num].astype("float32")
        chunks.append(chunk)
        print(f"  {path.name} : {(i + 1) * chunksize:,} lignes lues", end="\r")
    df = pd.concat(chunks, ignore_index=True)
    print(f"  {path.name} : {len(df):,} lignes × {df.shape[1]} colonnes            ")
    return df


def add_context(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute l'année et met la source en catégorie (même distribution dans le train et le test)."""
    df = df.copy()  # défragmente la table après la lecture par morceaux
    df["year"] = pd.to_datetime(df[config.DATE_COL], errors="coerce").dt.year.astype("float32")
    df[config.SOURCE_COL] = df[config.SOURCE_COL].astype("category")
    return df


def make_text_folds(train: pd.DataFrame) -> pd.DataFrame:
    """Plis groupés par texte normalisé et stratifiés par source (recommandation de la personne 5)."""
    print("Calcul des groupes de texte...")
    train["text_group"] = train[config.TEXT_COL].map(text_hash)
    train["text_count"] = train.groupby("text_group")["text_group"].transform("size").astype("int32")
    cv = StratifiedGroupKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)
    train["fold"] = -1
    for k, (_, va) in enumerate(cv.split(train, y=train[config.SOURCE_COL].astype(str), groups=train["text_group"])):
        train.loc[train.index[va], "fold"] = k
    train["fold"] = train["fold"].astype("int8")
    return train


def check_folds(train: pd.DataFrame):
    print("\nLignes par pli :")
    print(train["fold"].value_counts().sort_index().to_string())
    print("\nPart de chaque source par pli (doit être identique d'un pli à l'autre) :")
    print(pd.crosstab(train["fold"], train[config.SOURCE_COL], normalize="index").round(3).to_string())
    crossing = train.groupby("text_group")["fold"].nunique().gt(1).sum()
    print(f"\nTextes répartis sur plusieurs plis : {crossing} (doit être 0)")
    print(f"Lignes dont le texte est répété : {(train['text_count'] > 1).mean():.1%}")


def attach_targets(train: pd.DataFrame) -> pd.DataFrame:
    if not config.Y_TRAIN_FILE.exists():
        print(f"\nPas encore de cibles ({config.Y_TRAIN_FILE.name} absent) : le train est préparé sans elles.")
        return train
    y = pd.read_csv(config.Y_TRAIN_FILE)
    missing_targets = [t for t in config.TARGETS if t not in y.columns]
    if missing_targets:
        raise SystemExit(f"Colonnes cibles absentes de {config.Y_TRAIN_FILE.name} : {missing_targets}. "
                         f"Colonnes trouvées : {list(y.columns)}")
    train = train.drop(columns=[t for t in config.TARGETS if t in train.columns])
    before = len(train)
    train = train.merge(y[[config.ID_COL] + config.TARGETS], on=config.ID_COL, how="left")
    assert len(train) == before, "La jointure par id a changé le nombre de lignes : ids en double dans y_train ?"
    for t in config.TARGETS:
        train[t] = train[t].astype("float32")
        print(f"\nCible {t} : {train[t].notna().mean():.1%} des lignes renseignées")
        print(train[t].describe().round(4).to_string())
    return train


def main(args):
    if args.only_y:
        train = pd.read_parquet(config.TRAIN_PARQUET)
        train = attach_targets(train)
        train.to_parquet(config.TRAIN_PARQUET, index=False)
        print(f"\nCibles ajoutées dans {config.TRAIN_PARQUET}")
        return

    print("Lecture du train...")
    train = add_context(read_csv_light(config.TRAIN_FILE))
    train = make_text_folds(train)
    check_folds(train)
    train = attach_targets(train)
    train.to_parquet(config.TRAIN_PARQUET, index=False)
    train[[config.ID_COL, "fold"]].to_csv(config.FOLDS_ID_FILE, index=False)
    print(f"\nÉcrit : {config.TRAIN_PARQUET.name} et {config.FOLDS_ID_FILE.name} (à partager avec l'équipe)")

    if config.TEST_FILE.exists():
        print("\nLecture du test...")
        test = add_context(read_csv_light(config.TEST_FILE))
        test.to_parquet(config.TEST_PARQUET, index=False)
        print(f"Écrit : {config.TEST_PARQUET.name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only-y", action="store_true", help="ajoute seulement les cibles au train.parquet existant")
    main(p.parse_args())
