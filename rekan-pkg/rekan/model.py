"""
rekan.model — FastKAN architecture for recurrent event intensity estimation.

The model estimates log λ_θ(t, x) = F_θ(t, x), where F_θ is a two-layer
FastKAN network (Li 2024; Liu et al. 2024) with Gaussian RBF activations
and SiLU residual connections.

Architecture: [d, H, 1] — d input dimensions, H hidden units, scalar output.
"""

import torch
import torch.nn as nn


class FastKANLayer(nn.Module):
    """One KAN layer: Gaussian RBF expansion + SiLU residual base.

    Parameters
    ----------
    in_dim : int
        Number of input features.
    out_dim : int
        Number of output features.
    M : int
        Number of RBF centres (grid points).
    grid_min, grid_max : float
        Range for uniform RBF centre placement.
    """

    def __init__(self, in_dim, out_dim, M, grid_min=-2.0, grid_max=2.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.M = M

        centres = torch.linspace(grid_min, grid_max, M)
        self.register_buffer('centres', centres)

        sigma = (grid_max - grid_min) / (M - 1)
        self.register_buffer('sigma', torch.tensor(sigma))

        self.rbf_weight = nn.Parameter(torch.randn(out_dim, in_dim, M) * 0.01)
        self.base_weight = nn.Parameter(torch.empty(out_dim, in_dim))
        nn.init.xavier_uniform_(self.base_weight)

    def forward(self, x):
        """Forward pass.

        Parameters
        ----------
        x : Tensor, shape (batch, in_dim)

        Returns
        -------
        Tensor, shape (batch, out_dim)
        """
        diff = x.unsqueeze(-1) - self.centres
        phi = torch.exp(-0.5 * (diff / self.sigma) ** 2)
        rbf_out = torch.einsum('oim,bim->bo', self.rbf_weight, phi)
        base_out = torch.nn.functional.silu(x) @ self.base_weight.T
        return rbf_out + base_out


class FastKAN(nn.Module):
    """Two-layer FastKAN: [d, H, 1] with learnable output bias.

    This is the core REKAN model. It maps scaled inputs z ∈ [-1, 1]^d
    to F_θ(z) = log λ_θ(t, x), so that λ_θ(t, x) = exp{F_θ(z)}.

    Parameters
    ----------
    d : int
        Input dimension (e.g. 2 for (t, treat)).
    H : int
        Hidden layer width.
    M : int
        Number of RBF centres per edge.
    output_bias_init : float
        Initial value for the output bias (typically log of mean event rate).
    """

    def __init__(self, d, H, M, output_bias_init=0.0):
        super().__init__()
        self.layer1 = FastKANLayer(d, H, M)
        self.layer2 = FastKANLayer(H, 1, M)
        self.output_bias = nn.Parameter(torch.tensor(output_bias_init))

    def forward(self, z):
        """Compute F_θ(z) = log λ_θ.

        Parameters
        ----------
        z : Tensor, shape (batch, d)
            Scaled inputs in [-1, 1].

        Returns
        -------
        Tensor, shape (batch,)
            Log-intensity values.
        """
        a = self.layer1(z)
        out = self.layer2(a).squeeze(-1)
        return out + self.output_bias

    def rbf_l1(self):
        """L1 norm of all RBF weights (for regularisation penalty)."""
        return (self.layer1.rbf_weight.abs().sum()
                + self.layer2.rbf_weight.abs().sum())

    @property
    def n_parameters(self):
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
