"""
rekan.estimator — High-level REKAN estimator with fit/predict/bootstrap API.
"""

import numpy as np
import torch
from .model import FastKAN
from .training import (compute_loss, train_phase, grid_extend, DEFAULTS)
from .data import prepare_data


class REKAN:
    """Recurrent Event Kolmogorov–Arnold Network.

    Nonparametric intensity estimator for recurrent event data using a
    two-layer FastKAN architecture trained via counting-process
    log-likelihood maximisation.

    Parameters
    ----------
    hidden_dim : int
        Hidden layer width H (default 8).
    M_coarse : int
        Initial RBF grid resolution (default 4).
    M_fine : int
        Fine RBF grid resolution after extension (default 8).
    epochs_coarse : int
        Training epochs for coarse phase (default 4000).
    epochs_fine : int
        Training epochs for fine phase (default 4000).
    l1_lambda : float
        L1 penalty on RBF weights (default 1e-3).
    lr_max : float
        Maximum learning rate (default 0.01).
    lr_min : float
        Minimum learning rate (default 1e-6).
    momentum : float
        SGD momentum (default 0.9).
    weight_decay : float
        SGD weight decay (default 1e-3).
    grad_clip : float
        Gradient clipping max norm (default 5.0).
    output_clamp : float
        Clamp F_θ to [-clamp, clamp] (default 20.0).
    Q_quad : int
        Quadrature points for compensator (default 500).
    device : str
        PyTorch device ('cpu' or 'cuda').
    seed : int or None
        Random seed for reproducibility.
    verbose : bool
        Print training progress.

    Examples
    --------
    >>> from rekan import REKAN
    >>> from rekan.data import load_cgd
    >>> events, treats, ctimes = load_cgd("data/cgd.csv")
    >>> model = REKAN(verbose=True)
    >>> model.fit(events, treats, ctimes)
    >>> cum = model.cumulative_intensity(t_grid, treat_value=0.0)
    """

    def __init__(self, hidden_dim=8, M_coarse=4, M_fine=8,
                 epochs_coarse=4000, epochs_fine=4000,
                 l1_lambda=1e-3, lr_max=0.01, lr_min=1e-6,
                 momentum=0.9, weight_decay=1e-3,
                 grad_clip=5.0, output_clamp=20.0, Q_quad=500,
                 device='cpu', seed=None, verbose=False):
        self.hidden_dim = hidden_dim
        self.M_coarse = M_coarse
        self.M_fine = M_fine
        self.epochs_coarse = epochs_coarse
        self.epochs_fine = epochs_fine
        self.l1_lambda = l1_lambda
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip
        self.output_clamp = output_clamp
        self.Q_quad = Q_quad
        self.device = device
        self.seed = seed
        self.verbose = verbose

        # Set after fitting
        self.model_ = None
        self.T_max_ = None
        self.input_dim_ = None
        self.nll_coarse_ = None
        self.nll_fine_ = None

    def fit(self, events_list, covariates, censoring_times, T_max=None):
        """Fit REKAN to recurrent event data.

        Parameters
        ----------
        events_list : list of array-like
            events_list[i] contains event times for subject i.
        covariates : ndarray, shape (n,) or (n, p)
            Covariate values. For a single binary covariate (e.g. treatment),
            pass shape (n,).
        censoring_times : ndarray, shape (n,)
            Right-censoring time for each subject.
        T_max : float or None
            Maximum time horizon. If None, uses max(censoring_times).

        Returns
        -------
        self
        """
        covariates = np.asarray(covariates, dtype=np.float64)
        censoring_times = np.asarray(censoring_times, dtype=np.float64)
        if T_max is None:
            T_max = float(censoring_times.max())
        self.T_max_ = T_max

        z_events, z_quad, quad_weights, bias_init, d = prepare_data(
            events_list, covariates, censoring_times,
            T_max=T_max, Q=self.Q_quad, device=self.device)
        self.input_dim_ = d
        n = len(events_list)

        total_epochs = self.epochs_coarse + self.epochs_fine

        if self.seed is not None:
            torch.manual_seed(self.seed)

        # Phase 1: coarse
        model = FastKAN(d, self.hidden_dim, self.M_coarse,
                        output_bias_init=bias_init).to(self.device)
        if self.verbose:
            print(f"REKAN: d={d}, H={self.hidden_dim}, "
                  f"params(M={self.M_coarse})={model.n_parameters}, "
                  f"n={n}, events={len(z_events)}")
            print(f"  Phase 1: {self.epochs_coarse} epochs (M={self.M_coarse})")

        self.nll_coarse_ = train_phase(
            model, z_events, z_quad, quad_weights, n,
            self.epochs_coarse, lr_max=self.lr_max, lr_min=self.lr_min,
            epoch_offset=0, total_epochs=total_epochs,
            momentum=self.momentum, weight_decay=self.weight_decay,
            grad_clip=self.grad_clip, l1_lambda=self.l1_lambda,
            output_clamp=self.output_clamp, verbose=self.verbose)

        if self.verbose:
            print(f"  NLL(coarse) = {self.nll_coarse_:.4f}")

        # Grid extension
        z_all = z_quad.reshape(-1, d)
        model = grid_extend(model, self.M_fine, z_all)

        if self.verbose:
            print(f"  Grid extension: M={self.M_coarse} → {self.M_fine}, "
                  f"params={model.n_parameters}")
            print(f"  Phase 2: {self.epochs_fine} epochs (M={self.M_fine})")

        # Phase 2: fine
        self.nll_fine_ = train_phase(
            model, z_events, z_quad, quad_weights, n,
            self.epochs_fine, lr_max=self.lr_max, lr_min=self.lr_min,
            epoch_offset=self.epochs_coarse, total_epochs=total_epochs,
            momentum=self.momentum, weight_decay=self.weight_decay,
            grad_clip=self.grad_clip, l1_lambda=self.l1_lambda,
            output_clamp=self.output_clamp, verbose=self.verbose)

        if self.verbose:
            print(f"  NLL(fine) = {self.nll_fine_:.4f}")

        self.model_ = model
        return self

    def log_intensity(self, t, covariates):
        """Evaluate log-intensity F_θ(t, x) on a grid.

        Parameters
        ----------
        t : ndarray, shape (nt,)
            Time points (original scale, not scaled).
        covariates : ndarray, shape (p,) or scalar
            Covariate values (fixed for all time points).

        Returns
        -------
        F : ndarray, shape (nt,)
            Log-intensity values.
        """
        self._check_fitted()
        t = np.asarray(t, dtype=np.float64)
        covariates = np.atleast_1d(np.asarray(covariates, dtype=np.float64))

        nt = len(t)
        t_s = 2.0 * t / self.T_max_ - 1.0
        z = np.zeros((nt, self.input_dim_))
        z[:, 0] = t_s
        z[:, 1:] = covariates

        z_t = torch.tensor(z, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            F = self.model_(z_t).cpu().numpy()
        return np.clip(F, -self.output_clamp, self.output_clamp)

    def intensity(self, t, covariates):
        """Evaluate intensity λ_θ(t, x) = exp{F_θ(t, x)}.

        Parameters
        ----------
        t : ndarray, shape (nt,)
        covariates : ndarray or scalar

        Returns
        -------
        lam : ndarray, shape (nt,)
        """
        return np.exp(self.log_intensity(t, covariates))

    def cumulative_intensity(self, t, covariates):
        """Evaluate cumulative intensity Λ_θ(t, x) = ∫₀ᵗ λ_θ(s, x) ds.

        Uses trapezoidal quadrature on the provided time grid.

        Parameters
        ----------
        t : ndarray, shape (nt,)
            Time grid (must start near 0 for accuracy).
        covariates : ndarray or scalar

        Returns
        -------
        cum : ndarray, shape (nt,)
        """
        lam = self.intensity(t, covariates)
        nt = len(t)
        cum = np.zeros(nt)
        for k in range(1, nt):
            dt = t[k] - t[k - 1]
            cum[k] = cum[k - 1] + 0.5 * dt * (lam[k - 1] + lam[k])
        return cum

    def bootstrap(self, events_list, covariates, censoring_times,
                  group_values, B=1000, T_max=None, nt=100,
                  seed_base=7777, alpha=0.05):
        """Compute bootstrap confidence intervals for cumulative intensity.

        Parameters
        ----------
        events_list : list of array-like
        covariates : ndarray, shape (n,) or (n, p)
        censoring_times : ndarray, shape (n,)
        group_values : list of float or int
            Covariate values defining groups for comparison
            (e.g. [0.0, 1.0] for placebo vs treatment).
        B : int
            Number of bootstrap replicates.
        T_max : float or None
        nt : int
            Number of time grid points for evaluation.
        seed_base : int
            Base random seed for bootstrap resampling.
        alpha : float
            Significance level (default 0.05 for 95% CI).

        Returns
        -------
        results : dict with keys:
            't_grid': ndarray (nt,)
            'original': dict mapping group_value → cum. intensity curve
            'boot_mean': dict mapping group_value → mean bootstrap curve
            'boot_lo': dict mapping group_value → lower CI bound
            'boot_hi': dict mapping group_value → upper CI bound
            'B_valid': int — number of non-diverged replicates
            'B_diverged': int
        """
        covariates = np.asarray(covariates, dtype=np.float64)
        censoring_times = np.asarray(censoring_times, dtype=np.float64)
        if T_max is None:
            T_max = float(censoring_times.max())

        t_grid = np.linspace(max(T_max / nt, 0.5), T_max, nt)
        n = len(events_list)

        # Fit original
        if self.verbose:
            print(f"Fitting original data (n={n})...")
        self.fit(events_list, covariates, censoring_times, T_max=T_max)

        original = {}
        for gv in group_values:
            original[gv] = self.cumulative_intensity(t_grid, gv)

        # Bootstrap
        boot_curves = {gv: [] for gv in group_values}
        n_diverged = 0
        lo_pct = 100 * alpha / 2
        hi_pct = 100 * (1 - alpha / 2)

        for b in range(B):
            rng = np.random.RandomState(seed=seed_base + b)
            idx = rng.choice(n, size=n, replace=True)
            ev_b = [events_list[i] for i in idx]
            cov_b = covariates[idx].copy()
            ct_b = censoring_times[idx].copy()

            # Fit bootstrap replicate
            boot_model = REKAN(
                hidden_dim=self.hidden_dim,
                M_coarse=self.M_coarse, M_fine=self.M_fine,
                epochs_coarse=self.epochs_coarse,
                epochs_fine=self.epochs_fine,
                l1_lambda=self.l1_lambda,
                lr_max=self.lr_max, lr_min=self.lr_min,
                momentum=self.momentum, weight_decay=self.weight_decay,
                grad_clip=self.grad_clip, output_clamp=self.output_clamp,
                Q_quad=self.Q_quad, device=self.device,
                seed=42 + b, verbose=False)

            boot_model.fit(ev_b, cov_b, ct_b, T_max=T_max)

            # Evaluate and check for divergence
            diverged = False
            for gv in group_values:
                curve = boot_model.cumulative_intensity(t_grid, gv)
                if np.isnan(curve).any() or curve.max() > 1e4:
                    diverged = True
                    break
                boot_curves[gv].append(curve)

            if diverged:
                n_diverged += 1
                # Remove partial curves from this replicate
                for gv in group_values:
                    if len(boot_curves[gv]) > len(boot_curves[
                            group_values[0]]):
                        boot_curves[gv].pop()
                continue

            if self.verbose and ((b + 1) % 50 == 0 or b == B - 1):
                print(f"  Bootstrap {b+1}/{B} "
                      f"({n_diverged} diverged)")

        # Compute CIs
        results = {
            't_grid': t_grid,
            'original': original,
            'boot_mean': {},
            'boot_lo': {},
            'boot_hi': {},
            'B_valid': B - n_diverged,
            'B_diverged': n_diverged,
        }

        for gv in group_values:
            if len(boot_curves[gv]) >= 2:
                stack = np.stack(boot_curves[gv])
                results['boot_mean'][gv] = stack.mean(axis=0)
                results['boot_lo'][gv] = np.percentile(stack, lo_pct, axis=0)
                results['boot_hi'][gv] = np.percentile(stack, hi_pct, axis=0)

        return results

    def _check_fitted(self):
        if self.model_ is None:
            raise RuntimeError("Model has not been fitted. Call .fit() first.")
