"""Blend candidate signals with reference files whose leaderboard score is known.

At the right scale, a submission's CCC equals its correlation with the target, so a
reference file with a known score is a measured signal. The candidates' correlations
with the target are estimated without any submission, through a one-factor model on
all signals: each signal i loads lambda_i on a common factor F; if the target relates
to the signals only through F, c_i = lambda_i * r(y, F), and r(y, F) is read off the
references' known scores (the agreement idea of Platanios et al., 2014; Isac's triad
rule corr(S, L) = rho_S * rho_L is its two-signal case).

The best linear blend is w ∝ Σ⁻¹c with expected correlation sqrt(cᵀΣ⁻¹c). Because the
c are estimates (and the references' scores are rounded), the weights are shrunk toward
equal weights over the useful signals (Smith & Wallis, 2009).

The estimates are optimistic when signals share errors (for instance a reference built
from the same features as a candidate): they rank blends, the leaderboard concludes.

    python -m experiments.blend.blend --target arousal \
        --ref outputs/team/ob_arousal.csv 0.25 --ref outputs/team/hybrid_arousal.csv 0.19
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis

from ..lexicon_student import common as C

HERE = Path(__file__).resolve().parent
COL = {"valence": C.VALENCE, "arousal": C.AROUSAL}
DEFAULT_CANDIDATES = {"arousal": "outputs/arousal_signals/submissions/arousal_A*.csv",
                      "valence": "outputs/valence_views/submissions/valence_V*.csv"}


def read_signal(path: Path, col: str, ids: pd.Series) -> np.ndarray:
    df = pd.read_csv(path)
    value = col if col in df.columns else [c for c in df.columns if c != C.ID][0]
    s = ids.to_frame().merge(df[[C.ID, value]], on=C.ID, how="left", validate="one_to_one")[value]
    if s.isna().any():
        raise ValueError(f"{path.name}: {s.isna().sum()} ids missing")
    return s.to_numpy(float)


def expected(w, c, Sigma) -> float:
    return float(w @ c / np.sqrt(w @ Sigma @ w))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", choices=list(COL), required=True)
    ap.add_argument("--ref", nargs=2, action="append", metavar=("FILE", "SCORE"), required=True)
    ap.add_argument("--candidates", default=None, help="glob of candidate files (repository-relative)")
    ap.add_argument("--shrink", type=float, default=0.5, help="weight given to equal weights, 0 to 1")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    col = COL[args.target]
    ids = pd.read_csv(C.Y_TEST_TEMPLATE, usecols=[C.ID])[C.ID]

    names, X, known = [], [], {}
    for path, score in args.ref:
        p = C.ROOT / path if not Path(path).is_absolute() else Path(path)
        names.append(f"ref:{p.stem}")
        X.append(read_signal(p, col, ids))
        known[names[-1]] = float(score)
    pattern = args.candidates or DEFAULT_CANDIDATES[args.target]
    for f in sorted(glob.glob(str(C.ROOT / pattern))):
        names.append(Path(f).stem)
        X.append(read_signal(Path(f), col, ids))
    X = np.column_stack(X)
    Z = (X - X.mean(0)) / X.std(0)
    Sigma = np.corrcoef(Z, rowvar=False)

    fa = FactorAnalysis(n_components=1, random_state=C.SEED).fit(Z)
    lam = fa.components_[0]
    ref_idx = [names.index(n) for n in known]
    if np.mean(lam[ref_idx]) < 0:
        lam = -lam
    r_yF = float(np.mean([known[names[i]] / lam[i] for i in ref_idx if abs(lam[i]) > 0.05]))
    r_yF = min(r_yF, 1.0 / max(np.max(np.abs(lam)), 1e-6))   # keep every |c| <= 1
    c = lam * r_yF
    for i in ref_idx:
        c[i] = known[names[i]]                                  # measured, not estimated

    useful = c > 0.02
    w_opt = np.zeros(len(c))
    w_opt[useful] = np.linalg.solve(Sigma[np.ix_(useful, useful)], c[useful])
    w_eq = useful.astype(float)
    norm_ = lambda w: w / np.sqrt(w @ Sigma @ w)
    w = (1 - args.shrink) * norm_(w_opt) + args.shrink * norm_(w_eq)

    table = pd.DataFrame({"signal": names, "loading": lam.round(3), "c_estimated": c.round(3),
                          "measured": [n in known for n in names],
                          "corr_with_best_ref": Sigma[:, ref_idx[int(np.argmax([known[names[i]] for i in ref_idx]))]].round(3),
                          "weight": (w / np.abs(w).sum()).round(3)})
    best_ref = max(known.values())
    summary = {"r_y_factor": round(r_yF, 3), "best_reference": best_ref,
               "expected_optimal": round(expected(w_opt, c, Sigma), 3) if useful.any() else None,
               "expected_equal": round(expected(w_eq, c, Sigma), 3) if useful.any() else None,
               "expected_shrunk": round(expected(w, c, Sigma), 3), "shrink": args.shrink}
    print(table.to_string(index=False))
    print(json.dumps(summary, indent=2))
    print("Estimates assume the signals relate to the target only through one common factor;\n"
          "they are optimistic when signals share errors. Submit only if expected_shrunk is\n"
          "clearly above the best reference.")

    out = C.ROOT / "outputs" / "blend"
    out.mkdir(parents=True, exist_ok=True)
    res = HERE / "results"
    res.mkdir(parents=True, exist_ok=True)
    name = args.name or f"blend_{args.target}"
    table.to_csv(res / f"{name}_weights.csv", index=False)
    (res / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    mean, std = C.PROBED_SCALE["V" if args.target == "valence" else "A"]
    pred = C.to_scale(Z @ w, mean, std)
    pd.DataFrame({C.ID: ids, col: pred}).to_csv(out / f"{name}.csv", index=False, float_format="%.6f")
    print(f"wrote outputs/blend/{name}.csv")


if __name__ == "__main__":
    main()
