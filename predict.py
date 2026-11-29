# The present code is developed during a contest called « HI!CKATHON » organized at the request of
# HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
"""Live assessment entry point.

    python predict.py --x path/to/x_live.csv --out-dir submissions/

Writes submissions/valence_live.csv and submissions/arousal_live.csv (id + target, in [0, 1]).
The model is fitted beforehand by `python -m experiments.live.train` (see experiments/live/README.md).
"""
from experiments.live.predict import main

if __name__ == "__main__":
    main()
