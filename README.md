# Modèle de dépôt — Hi!ckathon 2026

Base générique pour une compétition de prédiction sur données tabulaires (classification ou régression).
Elle applique les règles de la fiche récap : plis communs, pipeline sans fuite, journal d'expériences,
ensemble sur prédictions hors pli, explicabilité et équité.

## Hi!ckathon 2026 : prédiction de la valence et de l'arousal (démarrage rapide)

Mettre dans `data/` : `x_train_final.csv`, `x_test_final.csv`, `y_test_zero.csv`,
`Features_dictionary_EN_FR.xlsx`, et `y_train.csv` dès qu'il est disponible.

```powershell
pip install pyarrow openpyxl lightgbm
python src/prepare_data.py                       # Parquet + plis groupés par texte + folds.csv
python src/baseline_submission.py                # soumission de secours (lexique NRC)
python src/prepare_data.py --only-y              # quand y_train.csv arrive
python src/family_experiment.py --sample 50000   # personne 1 : familles de variables
python src/family_experiment.py --sample 200000 --ablation --weights
```

`data/folds.csv` (id -> fold) est le découpage commun : l'envoyer à toute l'équipe, et ne
jamais le régénérer pendant le week-end.

## État du sujet (mis à jour le 28/11)

- **Non supervisé** : aucun `y_train` n'est fourni (confirmé par les organisateurs).
- **Métrique : CCC de Lin**, un **leaderboard par cible**. Prédictions dans [0, 1].
- **10 soumissions** par groupe.

Le CCC récompense la corrélation **et** la bonne moyenne et le bon écart-type. Pour un score z,
la meilleure prédiction est `μ + σ · z standardisé` ; le CCC vaut alors la corrélation entre z et la cible.

**Échelle mesurée par sondage** (`src/probe_scale.py`, même signal NRC à trois couples (moyenne, écart-type)) :

| Cible | Scores des 3 sondages | Moyenne μ | Écart-type σ | Corrélation du lexique ρ |
|---|---|---|---|---|
| Valence | 0,31 / 0,34 / 0,47 | 0,485 | 0,082 | 0,47 (fiable) |
| Arousal | 0,07 / 0,08 / 0,03 | ≈ 0,52 | ≈ 0,07 | ≈ 0,1 (imprécis : μ entre 0,48 et 0,57 avec l'arrondi) |

Le mélange NRC + VADER + Hu-Liu avec transfert vers le français donne aussi 0,47 sur la valence : les
lexiques plafonnent là. La marge est surtout sur l'**arousal**, et dans des signaux d'une autre nature que
les lexiques.

## Résultats (mis à jour le 28/11, 19 h 30)

| Cible | Meilleur score | Fichier | Construction |
|---|---|---|---|
| Valence | **0,50** | `outputs/blend/valence_emobank_bet.csv` | lexique + élève débruité (0,48) + modèle entraîné de zéro sur les notes humaines d'EmoBank (discours anglais) |
| Arousal | **0,57** | `outputs/blend/arousal_blend_w025.csv` | composite (intensité en V, rhétorique, axe émotion/raison) + 0,25 × `hybrid_arousal.csv` |
| Arousal | **0,59** (prévu 0,587) | `outputs/blend/arousal_ortho1.csv` | + correction de longueur (sonde à −0,14) |

**Méthode : sondes orthogonales.** Sans étiquettes, chaque idée est mesurée sur le leaderboard. On retire
d'un signal candidat tout ce qu'il partage avec le meilleur fichier, on le soumet à la même échelle, et
son score C_r dit exactement ce qu'il ajoute : la meilleure combinaison vaut √(C_b² + C_r²). Vérifié sur
données simulées et deux fois sur le vrai leaderboard (valence : 0,484 prévu, 0,48 obtenu ; arousal : 0,587 prévu, 0,59 obtenu).

**Ce qui a marché / échoué :**
- la **longueur** (−0,14) : la cible est une moyenne sur des morceaux, donc les discours courts ont des
  notes plus extrêmes ; il faut étirer leurs écarts ;
- l'**élève de valence** : 0,46 seul, mais +0,12 d'information nouvelle ;
- l'**élève d'arousal** (0,03) : imiter nos propres signaux n'apporte rien.

Détail, commandes pour continuer et file des prochaines sondes : [`docs/RESULTS.md`](docs/RESULTS.md).
Journal complet de chaque soumission : [`docs/MODEL_LOG.md`](docs/MODEL_LOG.md).

## Expériences et documentation

| Dossier | Contenu |
|---|---|
| [`experiments/lexicon_student/`](experiments/lexicon_student/README.md) | EDA du signal lexical sur les données complètes + modèle « élève » à supervision faible (Iliane) |
| [`experiments/arousal_signals/`](experiments/arousal_signals/README.md) | 5 signaux d'arousal fondés sur la littérature (intensité en V, rhétorique, pic-fin, axe émotion/raison) + mélanges (Iliane) |
| [`experiments/valence_views/`](experiments/valence_views/README.md) | valence multi-vues : lexique, élève, axe appris sur le corpus (Iliane) |
| [`experiments/blend/`](experiments/blend/README.md) | mélanges, sondes orthogonales (`orthoprobe.py`) et sondes de longueur (`length_probes.py`) (Iliane) |
| [`experiments/arousal_student/`](experiments/arousal_student/README.md) | élève d'arousal (Ridge sur TF-IDF, hors pli) — résultat négatif documenté (Iliane) |
| [`docs/RESULTS.md`](docs/RESULTS.md) | résultats, méthode, commandes pour continuer, prochaines sondes |
| [`docs/MODEL_LOG.md`](docs/MODEL_LOG.md) | journal de chaque itération et de chaque soumission |
| [`docs/STATE_OF_THE_ART.md`](docs/STATE_OF_THE_ART.md) | état de l'art (37 références) et méthode proposée |
| [`docs/VALIDATION.md`](docs/VALIDATION.md) | structure train/test, doublons, plis partagés (étude de la personne 5) |

## Structure

```
data/                 les données (jamais envoyées sur GitHub)
src/config.py         LE fichier à remplir au lancement (cible, tâche, métrique, plis)
src/eda.py            état des lieux des données
src/make_folds.py     colonne de plis commune à toute l'équipe
src/metric.py         la métrique officielle
src/features.py       création de variables + préparation automatique selon le modèle
src/models.py         catalogue des modèles
src/train.py          validation croisée, journal, soumission
src/ensemble.py       combinaison des modèles (hill climbing)
src/explain.py        importance des variables et équité par groupe
outputs/              prédictions, soumissions, graphiques, experiments.csv
experiments/          une expérience par dossier, autonome (son propre README)
docs/                 notes : validation, données
CLAUDE.md             consignes pour Claude Code (à compléter avec le sujet)
```

## Installation (une fois)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Le jour J, dans l'ordre

1. Copier les fichiers du jury dans `data/`.
2. Remplir `src/config.py` : fichiers, `TARGET`, `ID_COL`, `TASK`, `METRIC`, `FOLD_STRATEGY`, `DROP_COLS`.
   Vérifier que la métrique dans `src/metric.py` est calculée comme le jury l'annonce.
3. `python src/eda.py` : lire le rapport, compléter `DROP_COLS` (identifiants, fuites).
4. `python src/make_folds.py` : **une seule fois**, par l'intégrateur. Partager `data/train_folds.csv` à l'équipe.
5. Références : `python src/train.py --model logreg --note "référence"` puis `rf`, `lgbm`.
6. Itérer : ajouter des variables dans `add_features()` (src/features.py), relancer `train.py`,
   garder seulement ce qui améliore `cv_moyenne` dans `outputs/experiments.csv`.
7. Combiner : `python src/ensemble.py`.
8. Version finale : `python src/train.py --model lgbm --seeds 42 43 44 45 46 --full --note "final"`.
9. Adapter `write_submission()` dans `src/train.py` au fichier d'exemple du jury et vérifier le format.
10. Pour le pitch : `python src/explain.py importance --model lgbm` (graphique PNG) et
    `python src/explain.py fairness --run <run_id> --group <colonne>`.

## Options de train.py

| Option | Effet |
|---|---|
| `--model NOM` | logreg/ridge, rf, hgb, lgbm, xgb |
| `--note "..."` | ce qui change, écrit dans le journal |
| `--author prénom` | qui a lancé l'essai |
| `--seeds 1 2 3` | moyenne sur plusieurs graines (plus stable) |
| `--full` | soumission réentraînée sur 100 % du train |
| `--train-score` | affiche aussi le score train : un grand écart avec la validation = surapprentissage |
| `--verbose` | affiche le type détecté de chaque colonne |

## Ce que la préparation automatique fait

| Colonne | Modèles linéaires (`logreg`, `ridge`) | Modèles d'arbres (`rf`, `hgb`, `lgbm`, `xgb`) |
|---|---|---|
| continue | médiane + indicatrice, Yeo-Johnson si asymétrique, standardisation | médiane + indicatrice |
| binaire | mode + indicatrice | médiane + indicatrice |
| catégorielle, peu de modalités | modalité « Manquant », one-hot, modalités rares regroupées | modalité « Manquant », codage ordinal |
| catégorielle, beaucoup de modalités | target encoding hors pli et lissé | target encoding hors pli et lissé |

Tout est ajusté sur les plis d'entraînement seulement, à l'intérieur du pipeline.

## Travail en équipe

- Une branche Git par personne ; l'intégrateur fusionne.
- `outputs/experiments.csv` est le seul fichier de sortie versionné : faire `git pull` avant de lancer un essai
  pour éviter les conflits, ou tenir le journal dans un tableur partagé.
- Pour combiner les modèles de plusieurs personnes, partager les fichiers de `outputs/oof/` et `outputs/test/`
  (ils ne sont valables que si tout le monde a utilisé la même colonne de plis).
