#!/usr/bin/env python3
"""
Example: REKAN on the CGD Trial
================================
Fits REKAN to the Chronic Granulomatous Disease trial dataset,
evaluates cumulative intensity curves by treatment group,
and optionally runs bootstrap CIs.

Usage:
    python examples/cgd_example.py --data data/cgd.csv
    python examples/cgd_example.py --data data/cgd.csv --bootstrap 100
"""

import argparse
import numpy as np
import sys
import os

# Add parent directory to path if running from examples/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from rekan import REKAN
from rekan.data import load_cgd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/cgd.csv',
                        help='Path to cgd.csv')
    parser.add_argument('--bootstrap', type=int, default=0,
                        help='Number of bootstrap replicates (0=skip)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    # Load data
    print("Loading CGD data...")
    events, treats, ctimes = load_cgd(args.data)
    n = len(events)
    total_ev = sum(len(e) for e in events)
    T_max = float(ctimes.max())
    print(f"  n={n}, events={total_ev}, T_max={T_max:.0f} days")

    # Fit REKAN
    model = REKAN(seed=args.seed, verbose=True)
    model.fit(events, treats, ctimes)

    # Evaluate cumulative intensity
    t_grid = np.linspace(1.0, T_max, 100)
    cum_plc = model.cumulative_intensity(t_grid, covariates=0.0)
    cum_trt = model.cumulative_intensity(t_grid, covariates=1.0)

    ratio = cum_trt[-1] / max(cum_plc[-1], 1e-6)
    print(f"\nResults:")
    print(f"  Λ({T_max:.0f} | placebo) = {cum_plc[-1]:.3f}")
    print(f"  Λ({T_max:.0f} | rIFN-γ)  = {cum_trt[-1]:.3f}")
    print(f"  Ratio: {ratio:.3f} ({(1-ratio)*100:.0f}% reduction)")

    # Optional bootstrap
    if args.bootstrap > 0:
        print(f"\nRunning {args.bootstrap} bootstrap replicates...")
        results = model.bootstrap(
            events, treats, ctimes,
            group_values=[0.0, 1.0],
            B=args.bootstrap,
            seed_base=7777,
        )

        print(f"\nBootstrap (B={results['B_valid']}, "
              f"{results['B_diverged']} diverged):")
        for gv, label in [(0.0, 'placebo'), (1.0, 'rIFN-γ')]:
            lo = results['boot_lo'][gv][-1]
            hi = results['boot_hi'][gv][-1]
            mn = results['boot_mean'][gv][-1]
            print(f"  Λ(T|{label}): mean={mn:.3f}  "
                  f"95% CI=[{lo:.3f}, {hi:.3f}]")

    # Optional plot
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(t_grid, cum_plc, color='#D64045', lw=2, label='Placebo')
        ax.plot(t_grid, cum_trt, color='#1B6B93', lw=2, label=r'rIFN-$\gamma$')

        if args.bootstrap > 0 and 0.0 in results['boot_lo']:
            ax.fill_between(t_grid,
                            results['boot_lo'][0.0],
                            results['boot_hi'][0.0],
                            color='#D64045', alpha=0.15)
            ax.fill_between(t_grid,
                            results['boot_lo'][1.0],
                            results['boot_hi'][1.0],
                            color='#1B6B93', alpha=0.15)

        ax.set_xlabel('Days since randomisation')
        ax.set_ylabel(r'Cumulative intensity $\hat{\Lambda}(t \mid x)$')
        ax.set_title('REKAN: CGD Trial')
        ax.legend()
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('cgd_rekan_example.png', dpi=150)
        print("\nSaved: cgd_rekan_example.png")
    except ImportError:
        print("\n(matplotlib not installed — skipping plot)")


if __name__ == '__main__':
    main()
