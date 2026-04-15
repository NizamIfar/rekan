# REKAN

**Recurrent Event Kolmogorov–Arnold Network**: nonparametric joint intensity estimation for recurrent event data.

REKAN estimates the full intensity surface λ\*(t, **x**) for recurrent events without imposing proportional hazards or any separability constraint. It uses a two-layer [FastKAN](https://arxiv.org/abs/2405.06842) architecture (Gaussian RBF activations + SiLU residual connections) trained by maximising the counting-process log-likelihood.

## Installation

```bash
pip install -e .
```

**Requirements:** Python ≥ 3.8, PyTorch ≥ 1.10, NumPy ≥ 1.20.  
For plotting: `pip install -e ".[plot]"`

## Quick Start

```python
from rekan import REKAN
from rekan.data import load_cgd
import numpy as np

# Load the CGD trial dataset
events, treats, ctimes = load_cgd("data/cgd.csv")

# Fit REKAN
model = REKAN(seed=42, verbose=True)
model.fit(events, treats, ctimes)

# Evaluate cumulative intensity by treatment group
t_grid = np.linspace(1, 439, 100)
cum_placebo = model.cumulative_intensity(t_grid, covariates=0.0)
cum_treat = model.cumulative_intensity(t_grid, covariates=1.0)

print(f"Λ(439 | placebo) = {cum_placebo[-1]:.3f}")
print(f"Λ(439 | rIFN-γ)  = {cum_treat[-1]:.3f}")
print(f"Ratio: {cum_treat[-1] / cum_placebo[-1]:.3f}")
```

## Bootstrap Confidence Intervals

```python
results = model.bootstrap(
    events, treats, ctimes,
    group_values=[0.0, 1.0],  # placebo vs treatment
    B=1000,
)

# Access results
t = results['t_grid']
plc_lo = results['boot_lo'][0.0]
plc_hi = results['boot_hi'][0.0]
print(f"Placebo Λ(T) 95% CI: [{plc_lo[-1]:.3f}, {plc_hi[-1]:.3f}]")
```

## Architecture

REKAN models the log-intensity as F_θ(t, **x**) = log λ_θ(t, **x**), where F_θ is a `[d, H, 1]` FastKAN network:

- **Input:** d-dimensional scaled covariates (time + treatment/covariates), mapped to [-1, 1]
- **Hidden layer:** H=8 units with Gaussian RBF edge functions + SiLU residual base
- **Output:** scalar log-intensity + learnable bias

Training procedure:
1. **Coarse phase** (M=4 RBF centres): SGD with cosine LR annealing, L1 penalty on RBF weights
2. **Grid extension** (M=4 → M=8): least-squares projection of RBF weights to finer grid
3. **Fine phase** (M=8): continue SGD with cosine annealing
4. **Checkpoint selection:** restore weights at best NLL throughout

## Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `hidden_dim` | 8 | Hidden layer width H |
| `M_coarse` | 4 | Initial RBF grid resolution |
| `M_fine` | 8 | Fine RBF grid resolution |
| `epochs_coarse` | 4000 | Coarse-phase training epochs |
| `epochs_fine` | 4000 | Fine-phase training epochs |
| `l1_lambda` | 1e-3 | L1 penalty on RBF weights |
| `lr_max` | 0.01 | Maximum learning rate |
| `Q_quad` | 500 | Quadrature points for compensator integral |

## Datasets

The `data/` directory includes two clinical trial datasets:

- **CGD** (`cgd.csv`): Chronic Granulomatous Disease trial — 128 subjects, 76 infections, placebo vs rIFN-γ (International CGD Cooperative Study Group, *NEJM* 1991)
- **Bladder** (`bladder_cancer_data_labeled.csv`): Bladder cancer trial — 85 subjects, 112 recurrences, placebo vs thiotepa (Byar 1980)

## References

- Rafi, M. & Liu, H. (2026). REKAN: Joint Intensity Estimation via FastKAN for Recurrent Event Data. Rutgers School of Public Health.
- Liu, Z. et al. (2024). KAN: Kolmogorov–Arnold Networks. *arXiv:2404.19756*.
- Li, Z. (2024). KAN are Radial Basis Function Networks. *arXiv:2405.06842*.
- Cook, R.J. & Lawless, J.F. (2007). *The Statistical Analysis of Recurrent Events.* Springer.
- Andersen, P.K. & Gill, R.D. (1982). Cox's regression model for counting processes. *Ann. Statist.* 10(4):1100–1120.

## License

MIT
