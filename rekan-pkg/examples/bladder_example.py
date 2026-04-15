#!/usr/bin/env python3
"""
Example: REKAN on the Bladder Cancer Trial
============================================
Fits REKAN to the bladder cancer dataset from R's survival package.

Usage:
    python examples/bladder_example.py --data data/bladder_cancer_data_labeled.csv
"""

import argparse
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from rekan import REKAN
from rekan.data import load_bladder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str,
                        default='data/bladder_cancer_data_labeled.csv')
    parser.add_argument('--bootstrap', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    print("Loading bladder cancer data...")
    events, treats, ctimes = load_bladder(args.data)
    n = len(events)
    total_ev = sum(len(e) for e in events)
    T_max = float(ctimes.max())
    print(f"  n={n}, events={total_ev}, T_max={T_max:.0f} months")

    model = REKAN(seed=args.seed, verbose=True)
    model.fit(events, treats, ctimes)

    t_grid = np.linspace(0.5, T_max, 100)
    cum_plc = model.cumulative_intensity(t_grid, covariates=0.0)
    cum_trt = model.cumulative_intensity(t_grid, covariates=1.0)

    ratio = cum_trt[-1] / max(cum_plc[-1], 1e-6)
    print(f"\nResults:")
    print(f"  Λ({T_max:.0f} | placebo)  = {cum_plc[-1]:.3f}")
    print(f"  Λ({T_max:.0f} | thiotepa) = {cum_trt[-1]:.3f}")
    print(f"  Ratio: {ratio:.3f} ({(1-ratio)*100:.0f}% reduction)")

    if args.bootstrap > 0:
        print(f"\nRunning {args.bootstrap} bootstrap replicates...")
        results = model.bootstrap(
            events, treats, ctimes,
            group_values=[0.0, 1.0],
            B=args.bootstrap,
            seed_base=8888,
        )
        print(f"\nBootstrap (B={results['B_valid']}, "
              f"{results['B_diverged']} diverged):")
        for gv, label in [(0.0, 'placebo'), (1.0, 'thiotepa')]:
            lo = results['boot_lo'][gv][-1]
            hi = results['boot_hi'][gv][-1]
            mn = results['boot_mean'][gv][-1]
            print(f"  Λ(T|{label}): mean={mn:.3f}  "
                  f"95% CI=[{lo:.3f}, {hi:.3f}]")


if __name__ == '__main__':
    main()
