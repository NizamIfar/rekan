"""
REKAN — Recurrent Event Kolmogorov–Arnold Network
==================================================

Nonparametric joint intensity estimation for recurrent event data
using a FastKAN architecture trained via counting-process likelihood.

Quick start
-----------
>>> from rekan import REKAN
>>> from rekan.data import load_cgd
>>>
>>> events, treats, ctimes = load_cgd("data/cgd.csv")
>>> model = REKAN(seed=42)
>>> model.fit(events, treats, ctimes)
>>> cum = model.cumulative_intensity(t_grid, treat_value=0.0)

References
----------
- Rafi, M. & Liu, H. (2026). REKAN: Joint Intensity Estimation via
  FastKAN for Recurrent Event Data. Rutgers School of Public Health.
- Liu, Z. et al. (2024). KAN: Kolmogorov-Arnold Networks. arXiv:2404.19756.
- Li, Z. (2024). KAN are Radial Basis Function Networks. arXiv:2405.06842.
- Cook, R.J. & Lawless, J.F. (2007). The Statistical Analysis of
  Recurrent Events. Springer.
"""

__version__ = "0.1.0"

from .estimator import REKAN
from .model import FastKAN, FastKANLayer
from .data import prepare_data, load_cgd, load_bladder

__all__ = [
    "REKAN",
    "FastKAN",
    "FastKANLayer",
    "prepare_data",
    "load_cgd",
    "load_bladder",
]
