"""Compare a fitted posterior with the parameters the data were generated from.

Running this after `arbofit fit` answers the question a user has about any new tool: does it
recover an answer it was never shown. Every parameter should sit inside its 95% credible
interval, and the intervals should be narrow enough to be worth having.

    python examples/synthetic_city/make_data.py
    arbofit fit examples/synthetic_city/synthetic_city.yaml
    python examples/synthetic_city/check_recovery.py

A parameter outside its interval once in twenty is what a correct 95% interval does, so one miss
is not a failure. Several, or one badly outside, means the fit or the model has a problem.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from arbofit.study import Study

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_data import TRUTH  # noqa: E402

HERE = Path(__file__).resolve().parent


def main() -> int:
    study = Study.from_yaml(HERE / "synthetic_city.yaml")
    chain_path = study.output_dir / f"chain_{study.name}.npy"
    if not chain_path.exists():
        print(f"no chain at {chain_path}; run 'arbofit fit' on this study first")
        return 1
    chain = np.load(chain_path)

    # The sampled scale is not the natural one: three parameters are sampled as logs and one as a
    # logit, so each column is transformed back before it is compared with the truth.
    columns = {
        "rt_max": np.exp(chain[:, 0]),
        "phi": np.exp(chain[:, 1]),
        "theta": 1.0 / (1.0 + np.exp(-chain[:, 2])),
        "tc": chain[:, 3],
        "k": np.exp(chain[:, 4]),
        "delay_mean": chain[:, 5],
        "delay_sd": chain[:, 6],
    }

    print(f"{len(chain)} draws\n")
    print(f"{'parameter':<12}{'truth':>9}{'median':>10}{'95% interval':>24}   caught")
    missed = 0
    for name, draws in columns.items():
        lo, med, hi = np.percentile(draws, (2.5, 50, 97.5))
        truth = TRUTH[name]
        inside = lo <= truth <= hi
        missed += not inside
        print(f"{name:<12}{truth:>9.2f}{med:>10.2f}{f'{lo:.2f} to {hi:.2f}':>24}   {'yes' if inside else 'NO'}")

    print()
    if missed == 0:
        print("every parameter inside its 95% interval")
    else:
        print(f"{missed} of {len(columns)} outside; one in twenty is expected, more is not")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
