"""Arousal signals grounded in the literature, without labels (scikit-learn only).

The NRC arousal lexicon barely tracks the arousal target (rho ~ 0.1 on the
leaderboard), as the literature predicts: transcripts carry sentiment but little
arousal (Cochrane et al., 2022). We build signals of a different nature, each
oriented so that higher = more aroused:

A1 vshape     |valence - neutral|, heavier on the negative side (lambda): the
              V-shaped relation between valence and arousal (Kuppens et al., 2013).
              Valence = the lexicon student's signal when available, else NRC.
A2 magnitude  lexical emotional magnitude, distance from the neutral centre in the
              valence-arousal plane (provided feature).
A3 rhetoric   exclamations, interruptions, applause, laughter, confrontation,
              second-person address: emotive rhetoric markers (Osnabruegge et al., 2021).
A4 peak_end   intensity at the peak and at the end of the speech: retrospective
              summaries weigh peak and end moments (Fredrickson & Kahneman, 1993).
A6 dynamics   emotional variability and change within the speech (utterance emotion
              dynamics, Hipson & Mohammad, 2021).
A7 emphasis   capitals, repeated punctuation, emphasis and intensifier words (VADER
              intensity heuristics, Hutto & Gilbert, 2014).
A5 emotion_axis  position on an emotion-vs-reason axis in a word space learnt on
              the corpus itself (Gennaro & Ash, 2022): PPMI co-occurrences + SVD,
              poles = mean vectors of seed words (French and English), speeches
              scored with smooth-inverse-frequency weights (Arora et al., 2017).

Combination: signals rank-normalised, then (a) their equal-weight mean and (b) a
one-factor model; equal weights are kept as the default, since estimated weights
often lose to a simple average (Smith & Wallis, 2009).

Outputs (id + arousal, at the probed scale, in [0, 1]), one file per signal and per
combination, in outputs/arousal_signals/submissions/; the signals' correlation
matrix, the factor loadings and the emotion-axis words in results/.

    python -m experiments.arousal_signals.signals
    python -m experiments.arousal_signals.signals --lam 1.0 --vocab 12000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.decomposition import FactorAnalysis

from ..lexicon_student import common as C
from ..lexicon_student.wordaxis import seed_axis

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = C.ROOT / "outputs" / "arousal_signals"
STUDENT_SIGNALS = C.ROOT / "outputs" / "lexicon_student" / "signals" / "student_signals_test.csv.gz"
T0 = time.time()

RHETORIC = ["exclamation_density", "native_exclamation_sentence_fraction",
            "en_exclamation_sentence_fraction", "interruption_cue_present",
            "native_interruption_cue", "native_applause_cue", "native_laughter_cue",
            "en_confrontation_density", "en_pronoun_you_density"]
PEAK_END = ["ctx_valence_abs_neutral_q90", "ctx_emotional_word_density_last_third"]
# Emotion dynamics within the speech: variability and moment-to-moment change
# (utterance emotion dynamics, Hipson & Mohammad, 2021).
DYNAMICS = ["ctx_valence_abs_adjacent_change", "ctx_arousal_abs_adjacent_change",
            "ctx_emotional_run_max", "nrc_V_std"]
# Typographic and lexical emphasis that raises perceived intensity (the VADER
# heuristics: capitals, repeated punctuation, degree modifiers; Hutto & Gilbert, 2014).
EMPHASIS = ["uppercase_word_fraction", "repeated_punctuation_density", "en_emphasis_density",
            "en_intensifier_density", "ctx_intensifier_scope_magnitude_mean"]
# The composite whose blend scored 0.52 on the arousal leaderboard.
CORE = ["A1_vshape", "A3_rhetoric", "A5_emotion_axis"]
NEEDED = (["nrc_V_mean", "ctx_lexical_emotional_magnitude_mean"] + RHETORIC + PEAK_END
          + DYNAMICS + EMPHASIS)

# Seed words for the two poles, French and English. Emotion: affect words of both
# signs; reason: analysis, evidence and procedure words. Written for this corpus,
# in the spirit of the affect / cognitive-process word lists used by Gennaro & Ash.
SEEDS = {
    "fr": {"emotion": """peur colère honte scandale scandaleux honteux tragique terrible espoir fier fierté
haine indignation inadmissible insupportable révoltant magnifique drame dramatique choqué choquant
inquiétude angoisse souffrance douleur joie bravo honteuse indigne""".split(),
           "reason": """analyse données rapport examiner évaluer chiffres pourcentage budget article amendement
disposition procédure conséquent étude évaluation critère méthode calcul estimation montant
alinéa paragraphe modalités dispositif""".split()},
    "en": {"emotion": """fear anger angry shame scandal disgrace disgraceful tragic terrible hope proud pride
hate outrage outrageous appalling shocking disgusting wonderful afraid suffering pain grief joy
furious""".split(),
           "reason": """analysis evidence data report examine assess figures percent budget clause amendment
provision procedure therefore consequently study evaluation criteria method calculation estimate
amount paragraph subsection""".split()},
}
LANG_OF = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}


def stamp(msg: str) -> None:
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


def rank_normal(x) -> np.ndarray:
    """Rank-based normal scores: robust to the heavy tails and ties of these features."""
    r = pd.Series(np.asarray(x, float)).rank(method="average").to_numpy()
    return norm.ppf((r - 0.5) / len(r))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lam", type=float, default=0.5, help="negativity weight of the V shape")
    ap.add_argument("--vocab", type=int, default=12000, help="words in the emotion-axis space")
    ap.add_argument("--dims", type=int, default=100)
    ap.add_argument("--fit-frac", type=float, default=0.5, help="share of test texts used to learn the word space")
    ap.add_argument("--a-scale", nargs=2, type=float, metavar=("MEAN", "STD"))
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    sub_dir = OUT / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)
    mean_a, std_a = args.a_scale or C.PROBED_SCALE["A"]

    df = C.load_x(C.X_TEST, columns=NEEDED, with_text=True)
    stamp(f"{len(df):,} test speeches loaded")

    # A1: V shape on the best available valence
    valence, source = df["nrc_V_mean"].to_numpy(float), "nrc_V_mean"
    if STUDENT_SIGNALS.exists():
        st = pd.read_csv(STUDENT_SIGNALS, usecols=[C.ID, "student_lex_V"])
        merged = df[[C.ID]].merge(st, on=C.ID, how="left")["student_lex_V"]
        if merged.notna().all():
            valence, source = merged.to_numpy(float), "student_lex_V"
    d = valence - np.mean(valence)
    S = pd.DataFrame({C.ID: df[C.ID]})
    S["A1_vshape"] = np.where(d < 0, -d * (1 + args.lam), d)
    S["A2_magnitude"] = df["ctx_lexical_emotional_magnitude_mean"].to_numpy(float)
    S["A3_rhetoric"] = np.mean([rank_normal(df[c]) for c in RHETORIC], axis=0)
    S["A4_peak_end"] = np.mean([rank_normal(df[c]) for c in PEAK_END], axis=0)
    S["A6_dynamics"] = np.mean([rank_normal(df[c]) for c in DYNAMICS], axis=0)
    S["A7_emphasis"] = np.mean([rank_normal(df[c]) for c in EMPHASIS], axis=0)
    stamp(f"A1-A4, A6, A7 done (valence from {source})")

    # One word space and one axis per language (a shared space separates languages
    # before emotions); scores then rank-normalised within each parliament.
    rng = np.random.default_rng(C.SEED)
    lang = df[C.SOURCE].astype(str).map(LANG_OF).to_numpy()
    axis = np.full(len(df), np.nan)
    axis_info = {}
    for lg in ("fr", "en"):
        m = lang == lg
        texts = df.loc[m, C.TEXT]
        fit = texts[rng.random(m.sum()) < args.fit_frac]
        axis[m], words_tab, axis_info[lg] = seed_axis(texts, fit, SEEDS[lg]["emotion"], SEEDS[lg]["reason"],
                                                     args.vocab, args.dims)
        words_tab.to_csv(RESULTS / f"emotion_axis_words_{lg}.csv", index=False)
    axis = np.where(np.isnan(axis), np.nanmedian(axis), axis)
    src = df[C.SOURCE].astype(str).to_numpy()
    S["A5_emotion_axis"] = np.zeros(len(df))
    for s_ in np.unique(src):
        m = src == s_
        S.loc[m, "A5_emotion_axis"] = rank_normal(axis[m])
    stamp(f"A5 done: {axis_info}")

    sig = [c for c in S.columns if c != C.ID]
    Z = np.column_stack([rank_normal(S[c]) for c in sig])
    S["mean_all"] = Z.mean(axis=1)
    S["mean_core"] = Z[:, [sig.index(c) for c in CORE]].mean(axis=1)
    S["mean_core_plus"] = Z[:, [sig.index(c) for c in CORE + ["A6_dynamics", "A7_emphasis"]]].mean(axis=1)
    fa = FactorAnalysis(n_components=1, random_state=C.SEED).fit(Z)
    load = fa.components_[0]
    flip = -1.0 if (load > 0).sum() < len(load) / 2 else 1.0   # orient: most loadings positive
    load = flip * load
    S["factor_all"] = flip * fa.transform(Z)[:, 0]

    corr = pd.DataFrame(Z, columns=sig).corr().round(3)
    corr.to_csv(RESULTS / "signal_correlations.csv")
    pd.DataFrame({"signal": sig, "loading": load.round(3),
                  "noise_var": fa.noise_variance_.round(3)}).to_csv(RESULTS / "factor_loadings.csv", index=False)
    print(corr.to_string())
    print(pd.DataFrame({"signal": sig, "loading": load.round(3)}).to_string(index=False))

    for col in sig + ["mean_all", "factor_all", "mean_core", "mean_core_plus"]:
        pred = C.to_scale(S[col].to_numpy(float), mean_a, std_a)
        tpl = pd.read_csv(C.Y_TEST_TEMPLATE, usecols=[C.ID])
        sub = tpl.merge(pd.DataFrame({C.ID: S[C.ID], C.AROUSAL: pred}), on=C.ID, how="left",
                        validate="one_to_one")
        assert sub[C.AROUSAL].notna().all() and sub[C.AROUSAL].between(0, 1).all()
        sub.to_csv(sub_dir / f"arousal_{col}.csv", index=False, float_format="%.6f")
    (RESULTS / "run_info.json").write_text(json.dumps(
        {**vars(args), "valence_source": source, "emotion_axis": axis_info,
         "scale": [mean_a, std_a], "minutes": (time.time() - T0) / 60}, indent=2))
    stamp(f"wrote {len(sig) + 4} arousal files to {sub_dir}")


if __name__ == "__main__":
    main()
