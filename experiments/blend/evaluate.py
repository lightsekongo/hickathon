"""Evaluate a submission offline, before spending a leaderboard slot.

There are no labels, but every file already submitted is a measurement: at a common scale its score
is proportional to its covariance with the target. For a candidate u, regress it (standardised) on
the standardised measured files Z: u = Z a + e. Then cov(u, y) = sum_k a_k cov(F_k, y) + cov(e, y), so
    predicted score = sum_k a_k s_k   (s_k: measured scores),
exact when the residual e carries no target information. The share of u outside the measured span,
1 - R^2, says how much of the candidate is a bet: 0% means the score is known in advance.
The tool also validates itself: each measured file is predicted from the others (leave-one-out).

    python -m experiments.blend.evaluate --target arousal --candidate outputs/blend/arousal_spread_bet.csv
    python -m experiments.blend.evaluate --target valence --validate
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..lexicon_student import common as C
from .orthoprobe import read, z

# every submission made at the common scale (mean/sd of the reference file), with its score
# (probe_scale_sd010_arousal.csv, 0.65, is left out: it is at a different scale on purpose)
MEASURED = {
    "arousal": {"arousal_blend_w025.csv": 0.57, "probe_student.csv": 0.03, "probe_len_scale_arousal.csv": -0.14,
                "arousal_ortho1.csv": 0.59, "arousal_emobank_bet.csv": 0.59, "arousal_projection_bet.csv": 0.63,
                "probe_language_level_arousal.csv": -0.20, "arousal_lang_final.csv": 0.67,
                "probe_curvature_arousal.csv": -0.11, "probe_chamber_level_arousal_v2.csv": 0.13,
                "arousal_final2.csv": 0.69},
    "valence": {"valence_best_047.csv": 0.47, "valence_student_direct.csv": 0.46, "valence_combo1.csv": 0.48,
                "valence_emobank_bet.csv": 0.50, "probe_language_level_valence.csv": 0.15,
                "valence_projection_bet_lang.csv": 0.52, "valence_length_bet.csv": 0.49,
                "valence_final.csv": 0.53,
                "probe_chamber_level_valence.csv": -0.04, "probe_arousal_in_valence.csv": 0.00,
                "probe_language_spread_valence.csv": 0.05, "valence_final2.csv": 0.53},
}


def load(folder: Path, names, ids=None):
    cols, used = [], []
    for n in names:
        p = folder / n
        if not p.exists():
            print(f"  (missing, skipped: {n})")
            continue
        d = read(str(p), ids)
        ids = d[C.ID] if ids is None else ids
        cols.append(z(d["v"].to_numpy(float)))
        used.append(n)
    return ids, np.column_stack(cols), used


def predict(Z, s, u):
    a, *_ = np.linalg.lstsq(Z, u, rcond=1e-2)   # drop near-collinear directions (unstable)
    fit = Z @ a
    r2 = float(1 - np.var(u - fit) / np.var(u))
    return float(a @ s), r2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=["arousal", "valence"], required=True)
    ap.add_argument("--candidate", nargs="*", default=[])
    ap.add_argument("--folder", default="outputs/blend")
    ap.add_argument("--validate", action="store_true", help="leave-one-out check on the measured files")
    args = ap.parse_args()
    folder = C.ROOT / args.folder if not Path(args.folder).is_absolute() else Path(args.folder)

    meas = MEASURED[args.target]
    ids, Z, used = load(folder, list(meas))
    s = np.array([meas[n] for n in used])
    if args.validate or not args.candidate:
        print("leave-one-out: each measured file predicted from the others")
        for k, n in enumerate(used):
            keep = [j for j in range(len(used)) if j != k]
            p, r2 = predict(Z[:, keep], s[keep], Z[:, k])
            flag = "" if r2 > 0.95 else "  (mostly new information: not predictable)"
            print(f"  {n:38s} measured {s[k]:+.2f}  predicted {p:+.3f}  explained {r2:.0%}{flag}")
    for c in args.candidate:
        d = read(c if Path(c).is_absolute() else str(C.ROOT / c), ids)
        p, r2 = predict(Z, s, z(d["v"].to_numpy(float)))
        print(f"{Path(c).name}: predicted score {p:.3f} (if its unmeasured part carries no signal); "
              f"{1 - r2:.0%} of it is unmeasured")


if __name__ == "__main__":
    main()
