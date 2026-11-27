"""Soumission de secours, sans aucun apprentissage : le score lexical NRC tel quel.

Usage : python src/baseline_submission.py

valence = nrc_V_mean et arousal = nrc_A_mean (moyennes des scores du lexique NRC VAD sur les mots
reconnus, échelle [0, 1]). C'est le point de repère minimal sur le classement : tout modèle doit
faire mieux. Utile aussi si la tâche s'avère non supervisée.
Le fichier suit exactement le modèle y_test_zero.csv (mêmes colonnes, même ordre des lignes).
"""
import pandas as pd

import config

LEXICON_COLS = {
    "valence_chunks_weighted_mean": "nrc_V_mean",
    "arousal_chunks_weighted_mean": "nrc_A_mean",
}


def main():
    template = pd.read_csv(config.SUBMISSION_TEMPLATE)
    source = config.TEST_PARQUET if config.TEST_PARQUET.exists() else config.TEST_FILE
    cols = [config.ID_COL] + list(LEXICON_COLS.values())
    test = pd.read_parquet(source, columns=cols) if source.suffix == ".parquet" else pd.read_csv(source, usecols=cols)

    sub = template[[config.ID_COL]].merge(test, on=config.ID_COL, how="left")
    if sub[list(LEXICON_COLS.values())].isna().any().any():
        raise SystemExit("Des ids du modèle de soumission sont absents du test : vérifier les fichiers.")
    for target, col in LEXICON_COLS.items():
        sub[target] = sub[col]
    sub = sub[template.columns]

    out = config.OUTPUT_DIR / "submissions"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "baseline_nrc_lexique.csv"
    sub.to_csv(path, index=False)
    print(f"Soumission écrite : {path} ({len(sub):,} lignes, colonnes {list(sub.columns)})")
    print(sub.describe().round(4).to_string())


if __name__ == "__main__":
    main()
