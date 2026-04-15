"""
rekan.training — Loss computation, SGD training, and grid extension.

Training follows the procedure described in the REKAN paper:
  1. Coarse phase: M=4 RBF centres, SGD with cosine annealing
  2. Grid extension: project weights from M=4 to M=8 via least-squares
  3. Fine phase: M=8, continue SGD with cosine annealing
  Best-NLL checkpoint selection throughout.
"""

import numpy as np
import torch
import torch.nn as nn
from .model import FastKAN, FastKANLayer


# ═══════════════════════════════════════════════════════════════════════════
#  Default hyperparameters (match the REKAN paper exactly)
# ═══════════════════════════════════════════════════════════════════════════

DEFAULTS = dict(
    H=8,
    M_coarse=4,
    M_fine=8,
    l1_lambda=1e-3,
    lr_max=0.01,
    lr_min=1e-6,
    momentum=0.9,
    weight_decay=1e-3,
    grad_clip=5.0,
    output_clamp=20.0,
    epochs_coarse=4000,
    epochs_fine=4000,
    Q_quad=500,
)


# ═══════════════════════════════════════════════════════════════════════════
#  Loss
# ═══════════════════════════════════════════════════════════════════════════

def compute_loss(model, z_events, z_quad, quad_weights, n,
                 l1_lambda=1e-3, output_clamp=20.0):
    """Negative log-likelihood (per subject) + L1 penalty on RBF weights.

    Parameters
    ----------
    model : FastKAN
    z_events : Tensor (n_events, d) — scaled inputs at event times
    z_quad : Tensor (n, Q+1, d) — scaled inputs at quadrature points
    quad_weights : Tensor (n, Q+1) — trapezoidal weights with censoring
    n : int — number of subjects
    l1_lambda : float — L1 penalty strength
    output_clamp : float — clamp F_θ to [-clamp, clamp]

    Returns
    -------
    loss : Tensor — total loss (NLL + L1)
    nll_val : float — pure NLL value (for checkpoint selection)
    """
    if len(z_events) > 0:
        F_events = model(z_events)
        F_events = F_events.clamp(-output_clamp, output_clamp)
        event_term = F_events.sum()
    else:
        event_term = torch.tensor(0.0, device=z_quad.device)

    batch, Qp1, d = z_quad.shape
    z_flat = z_quad.reshape(-1, d)
    F_flat = model(z_flat)
    F_flat = F_flat.clamp(-output_clamp, output_clamp)
    F_grid = F_flat.reshape(batch, Qp1)
    compensator = (quad_weights * torch.exp(F_grid)).sum()

    nll = (-event_term + compensator) / n
    l1 = l1_lambda * model.rbf_l1()
    return nll + l1, nll.item()


# ═══════════════════════════════════════════════════════════════════════════
#  Training phase
# ═══════════════════════════════════════════════════════════════════════════

def train_phase(model, z_events, z_quad, quad_weights, n, epochs,
                lr_max=0.01, lr_min=1e-6, epoch_offset=0, total_epochs=8000,
                momentum=0.9, weight_decay=1e-3, grad_clip=5.0,
                l1_lambda=1e-3, output_clamp=20.0, verbose=False):
    """Train for one phase (coarse or fine) with cosine LR annealing.

    Parameters
    ----------
    model : FastKAN
    z_events, z_quad, quad_weights : Tensors (see compute_loss)
    n : int — number of subjects
    epochs : int — epochs for this phase
    epoch_offset : int — global epoch offset (for cosine schedule continuity)
    total_epochs : int — total epochs across both phases
    verbose : bool — print progress every 1000 epochs

    Returns
    -------
    best_nll : float — best NLL achieved (model weights restored to this point)
    """
    optimizer = torch.optim.SGD(model.parameters(), lr=lr_max,
                                momentum=momentum, weight_decay=weight_decay)
    best_nll = float('inf')
    best_state = None

    for e in range(epochs):
        global_epoch = epoch_offset + e
        frac = global_epoch / total_epochs
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + np.cos(np.pi * frac))
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        optimizer.zero_grad()
        loss, nll_val = compute_loss(model, z_events, z_quad, quad_weights, n,
                                     l1_lambda=l1_lambda,
                                     output_clamp=output_clamp)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        if nll_val < best_nll:
            best_nll = nll_val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if verbose and (e + 1) % 1000 == 0:
            print(f"  epoch {global_epoch+1}/{total_epochs}  "
                  f"NLL={nll_val:.4f}  best={best_nll:.4f}  lr={lr:.2e}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_nll


# ═══════════════════════════════════════════════════════════════════════════
#  Grid extension
# ═══════════════════════════════════════════════════════════════════════════

def _project_layer1(layer_coarse, M_fine, grid_min=-2.0, grid_max=2.0, K=200):
    """Project Layer-1 RBF weights from coarse to fine grid."""
    device = layer_coarse.rbf_weight.device
    centres_fine = torch.linspace(grid_min, grid_max, M_fine, device=device)
    sigma_fine = (grid_max - grid_min) / (M_fine - 1)

    z_eval = torch.linspace(grid_min, grid_max, K, device=device)
    diff_c = z_eval.unsqueeze(-1) - layer_coarse.centres
    Phi_c = torch.exp(-0.5 * (diff_c / layer_coarse.sigma) ** 2)
    diff_f = z_eval.unsqueeze(-1) - centres_fine
    Phi_f = torch.exp(-0.5 * (diff_f / sigma_fine) ** 2)

    out_dim, in_dim, _ = layer_coarse.rbf_weight.shape
    w_coarse = layer_coarse.rbf_weight.detach()
    targets = torch.einsum('oim,km->oik', w_coarse, Phi_c)

    w_fine = torch.zeros(out_dim, in_dim, M_fine, device=device)
    for o in range(out_dim):
        for i in range(in_dim):
            sol = torch.linalg.lstsq(Phi_f, targets[o, i, :]).solution
            w_fine[o, i, :] = sol

    return w_fine, centres_fine, sigma_fine


def _project_layer2(model_coarse, layer_coarse, M_fine, train_z,
                    grid_min=-2.0, grid_max=2.0):
    """Project Layer-2 using empirical hidden activations."""
    device = layer_coarse.rbf_weight.device
    centres_fine = torch.linspace(grid_min, grid_max, M_fine, device=device)
    sigma_fine = (grid_max - grid_min) / (M_fine - 1)

    with torch.no_grad():
        a = model_coarse.layer1(train_z)

    out_dim, H_dim, _ = layer_coarse.rbf_weight.shape
    w_coarse = layer_coarse.rbf_weight.detach()
    w_fine = torch.zeros(out_dim, H_dim, M_fine, device=device)

    for j in range(H_dim):
        a_j = a[:, j]
        diff_c = a_j.unsqueeze(-1) - layer_coarse.centres
        Phi_c = torch.exp(-0.5 * (diff_c / layer_coarse.sigma) ** 2)
        diff_f = a_j.unsqueeze(-1) - centres_fine
        Phi_f = torch.exp(-0.5 * (diff_f / sigma_fine) ** 2)

        for o in range(out_dim):
            target = Phi_c @ w_coarse[o, j, :]
            sol = torch.linalg.lstsq(Phi_f, target).solution
            w_fine[o, j, :] = sol

    return w_fine, centres_fine, sigma_fine


def grid_extend(model_coarse, M_fine, train_z):
    """Build a fine-grid model by projecting weights from a coarse model.

    Parameters
    ----------
    model_coarse : FastKAN — trained coarse model
    M_fine : int — target number of RBF centres
    train_z : Tensor — training inputs for empirical activation projection

    Returns
    -------
    model_fine : FastKAN — new model with projected weights
    """
    d = model_coarse.layer1.in_dim
    H = model_coarse.layer1.out_dim
    device = next(model_coarse.parameters()).device

    model_fine = FastKAN(d, H, M_fine,
                         output_bias_init=model_coarse.output_bias.item()
                         ).to(device)

    w1, c1, s1 = _project_layer1(model_coarse.layer1, M_fine)
    model_fine.layer1.rbf_weight.data.copy_(w1)
    model_fine.layer1.centres = c1
    model_fine.layer1.sigma = torch.tensor(s1, device=device)
    model_fine.layer1.base_weight.data.copy_(
        model_coarse.layer1.base_weight.data)

    w2, c2, s2 = _project_layer2(model_coarse, model_coarse.layer2,
                                  M_fine, train_z)
    model_fine.layer2.rbf_weight.data.copy_(w2)
    model_fine.layer2.centres = c2
    model_fine.layer2.sigma = torch.tensor(s2, device=device)
    model_fine.layer2.base_weight.data.copy_(
        model_coarse.layer2.base_weight.data)

    model_fine.output_bias.data.copy_(model_coarse.output_bias.data)
    return model_fine
