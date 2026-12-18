"""The interface between a base model and the solver."""

import torch
from torch.utils.checkpoint import checkpoint

class Denoiser(torch.nn.Module):
    """A frozen network written as a denoiser D(x; t) for x = x_0 + t * noise."""

    shape = None            # Shape [C, H, W] of one state.
    t_min = 0.002           # Noise levels covered by the network.
    t_max = 80.0
    nfe_per_eval = 1        # Two with classifier-free guidance.
    num_classes = 0         # Class-conditional models set this to the number of classes.
    text = False            # Text-to-image models set this to True.
    grad_checkpoint = False # Recompute each evaluation in the backward pass to save memory.

    def forward(self, x, t, cond=None):
        if self.grad_checkpoint and torch.is_grad_enabled():
            return checkpoint(self.denoise, x, t, cond, use_reentrant=False)
        return self.denoise(x, t, cond)

    def denoise(self, x, t, cond):
        raise NotImplementedError

    def encode(self, c):
        """Turn class labels or a list of prompts into `cond`."""
        return None

    def decode(self, x):
        """Turn final states into images in [-1, 1]."""
        return x

#----------------------------------------------------------------------------

class VPDenoiser(Denoiser):
    """Noise-prediction models on the 1000-step schedule of LDM and Stable Diffusion."""

    def __init__(self, beta_min, beta_max, num_timesteps=1000):
        super().__init__()
        betas = torch.linspace(beta_min ** 0.5, beta_max ** 0.5, num_timesteps, dtype=torch.float64) ** 2
        self.num_timesteps = num_timesteps
        self.register_buffer('table', -torch.log1p(-betas).cumsum(0))   # log(1 + t^2) at each timestep.
        self.t_min = self.to_noise_level(torch.tensor(1 / num_timesteps)).item()
        self.t_max = self.to_noise_level(torch.tensor(1.0)).item()

    # Model time s = (k + 1) / num_timesteps for the discrete timestep k, with
    # linear interpolation of `table` in between.

    def to_noise_level(self, s):
        table, k = self.table.to(s.device), s.double() * self.num_timesteps - 1
        i = k.detach().round(decimals=6).long().clamp(0, self.num_timesteps - 2)
        return torch.expm1(table[i] + (k - i) * (table[i + 1] - table[i])).sqrt()

    def to_model_time(self, t):
        table, level = self.table.to(t.device), torch.log1p(t.double() ** 2)
        i = (torch.searchsorted(table, level.detach(), right=True) - 1).clamp(0, self.num_timesteps - 2)
        k = i + (level - table[i]) / (table[i + 1] - table[i])
        return (k + 1) / self.num_timesteps

    def denoise(self, x, t, cond):
        timestep = self.to_model_time(t) * self.num_timesteps - 1
        eps = self.predict_noise(x / (1 + t ** 2).sqrt(), timestep.to(x.dtype).expand(len(x)), cond)
        return x - t * eps

    def predict_noise(self, x, timestep, cond):
        raise NotImplementedError
