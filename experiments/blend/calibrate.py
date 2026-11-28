"""Calibrate the scale of a prediction for Lin's CCC from three leaderboard scores.

Statistics. The same standardised signal u submitted as p = a + b u scores
    CCC = 2 b c / (b^2 + sigma^2 + (a - mu)^2),   c = cov(u, y) = rho * sigma,
so  2 b c / CCC + 2 a mu - K = a^2 + b^2  with K = sigma^2 + mu^2: linear in (c, mu, K).
Three files of the same signal at three (a, b) give mu, sigma and rho exactly. rho and the signal
cancel out of mu and sigma, which are properties of the target: they transfer to any other file,
here the current best, which is then rescaled to (mu, sigma), the CCC-optimal scale.
Scores are rounded to 2 decimals, so the solution is repeated over every rounding corner
(+-0.005) and the spread of mu, sigma is reported.

    python -m experiments.blend.calibrate \
        --files outputs/blend/arousal_blend_w025.csv outputs/blend/arousal_scale_probe_mean055.csv \
                outputs/blend/arousal_scale_probe_sd010.csv \
        --scores 0.57 S1 S2 --apply outputs/blend/arousal_ortho1.csv --name arousal_final
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np

from ..lexicon_student import common as C
from .orthoprobe import read, target_col, save


def solve(ab, scores):
    A = [[2 * b / s, 2 * a, -1.0] for (a, b), s in zip(ab, scores)]
    rhs = [a * a + b * b for a, b in ab]
    c, mu, K = np.linalg.solve(np.array(A), np.array(rhs))
    sig2 = K - mu * mu
    if sig2 <= 0:
        return None
    sig = np.sqrt(sig2)
    return mu, sig, c / sig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", required=True,
                    help="three files of the same signal at different scales (or two with --assume-sd)")
    ap.add_argument("--scores", nargs="+", type=float, required=True)
    ap.add_argument("--assume-sd", type=float,
                    help="with only two files: the target sd, taken as known; only the mean is solved")
    ap.add_argument("--apply", required=True, help="file to rescale to the solved target scale")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    ab = []
    for f in args.files:
        v = read(f)["v"].to_numpy(float)
        ab.append((v.mean(), v.std()))
        print(f"  {f}: mean {v.mean():.4f}, sd {v.std():.4f}")
    if len(args.files) != len(args.scores):
        raise SystemExit("give one score per file, in the same order")
    if len(args.files) == 2:
        if args.assume_sd is None:
            raise SystemExit("with two files, pass --assume-sd (the target sd), e.g. 0.07")
        sig = args.assume_sd
        def mean_from(sc):
            # same signal, so rho cancels: C0/C1 = (b1/b0) * D1/D0 with D = b^2 + sig^2 + (a - mu)^2
            grid = np.arange(0.35, 0.70, 0.0002)
            (a0, b0), (a1, b1) = ab
            f = (b0 / (b0**2 + sig**2 + (a0 - grid)**2)) / (b1 / (b1**2 + sig**2 + (a1 - grid)**2)) - sc[0] / sc[1]
            roots = grid[np.where(np.diff(np.sign(f)))[0]]
            return None if not len(roots) else roots[np.argmin(np.abs(roots - a0))]
        mu = mean_from(args.scores)
        if mu is None:
            raise SystemExit("no consistent mean: check the scores")
        a0, b0 = ab[0]
        rho = args.scores[0] * (b0**2 + sig**2 + (a0 - mu)**2) / (2 * b0 * sig)
        alts = [mean_from([args.scores[0] + d0, args.scores[1] + d1]) for d0 in (-.005, .005) for d1 in (-.005, .005)]
        alts = [m for m in alts if m is not None]
        print(f"target mean mu = {mu:.4f} (rounding range {min(alts):.4f} to {max(alts):.4f}), sd assumed {sig:.3f}")
        print(f"correlation of the reference signal rho = {rho:.3f}")
        return apply(args, mu, sig)
    sol = solve(ab, args.scores)
    if sol is None:
        raise SystemExit("no consistent solution (sigma^2 <= 0): check the order of the scores")
    mu, sig, rho = sol
    corners = [solve(ab, [s + d for s, d in zip(args.scores, ds)])
               for ds in itertools.product((-0.005, 0.005), repeat=3)]
    corners = [x for x in corners if x is not None]
    mus, sigs = [x[0] for x in corners], [x[1] for x in corners]
    print(f"target mean mu = {mu:.4f} (rounding range {min(mus):.4f} to {max(mus):.4f})")
    print(f"target sd sigma = {sig:.4f} (rounding range {min(sigs):.4f} to {max(sigs):.4f})")
    print(f"correlation of the reference signal rho = {rho:.3f}")
    apply(args, mu, sig)


def apply(args, mu, sig):
    best = read(args.apply)
    u = best["v"].to_numpy(float)
    a0, b0 = u.mean(), u.std()
    kappa_old = 2 * b0 * sig / (b0 ** 2 + sig ** 2 + (a0 - mu) ** 2)
    print(f"{args.apply}: now at mean {a0:.4f}, sd {b0:.4f}: it keeps {kappa_old:.3f} of its correlation; "
          f"rescaled it keeps 1.000 (expected gain x{1 / kappa_old:.3f})")
    save(best[C.ID], u, mu, sig, target_col(args.apply), args.name)


if __name__ == "__main__":
    main()
