"""RD-Solver: a learnable predictor-corrector for the reverse dynamics.

States live in the EDM coordinate x_t = x_0 + t * eps, where f(t) = 0 and
g^2(t) = 2t. Nothing here depends on the base model: `net(x, t, cond)` is any
callable that returns the denoised estimate D(x; t).
"""

import math
import torch
from rd_solver.solver_utils import adams_weights, combine

#----------------------------------------------------------------------------

class RDSolver(torch.nn.Module):
    """Learnable parameters phi = {gamma_i, a_ij, b_ij, kappa_i} and the sampler that uses them.

    Args:
        t_steps: Time grid t_0 > ... > t_n = 0.
        history: Maximum number k of cached evaluations in the predictor, None for all.
        afs:     Replace the evaluation at t_0 by its analytical approximation.
        gamma_range: Lower and upper bound of every gamma_i.
        gamma_init:  Initial value of every gamma_i.

    Steps 0, ..., n-2 are predictor-corrector steps with one network evaluation
    each. The terminal step reuses the cached evaluations and adds no noise. The
    total number of evaluations is therefore n, or n-1 with AFS.
    """

    def __init__(self, t_steps, history=3, afs=False, gamma_range=(1e-5, 1e-1), gamma_init=1e-4):
        super().__init__()
        n = len(t_steps) - 1
        order = [min(i + 1, history or n) for i in range(n)]    # k_i
        self.max_order = order[-1]
        self.afs = afs
        self.register_buffer('t_steps', torch.as_tensor(t_steps, dtype=torch.float32))

        # A sigmoid keeps gamma inside gamma_range, as in AdaSDE. raw_gamma = 0 gives gamma_init.
        self.gamma_low, self.gamma_high = gamma_range
        p = (gamma_init - self.gamma_low) / (self.gamma_high - self.gamma_low)
        self.gamma_offset = math.log(p / (1 - p))
        self.raw_gamma = torch.nn.Parameter(torch.zeros(n - 1))
        # kappa = exp(log_kappa) > 0.
        self.log_kappa = torch.nn.Parameter(torch.zeros(n - 1))
        # Unnormalized weights. A single weight always normalizes to one, so it gets zero gradient.
        self.a = torch.nn.ParameterList([adams_weights(k) for k in order])
        self.b = torch.nn.ParameterList([adams_weights(k + 1, implicit=True) for k in order[:-1]])

    @property
    def gamma(self):
        s = torch.sigmoid(self.raw_gamma / 2 + self.gamma_offset)
        return self.gamma_low + (self.gamma_high - self.gamma_low) * s

    @property
    def kappa(self):
        return self.log_kappa.exp()

    def forward(self, net, x, cond=None, randn_like=torch.randn_like):
        """Map the initial state x = t_0 * noise to the final sample."""
        t_c = self.t_steps[0]           # Calibrated time of the current state.

        # Startup: the first noise prediction does not depend on phi.
        if self.afs:
            eps = x / (1 + t_c ** 2).sqrt()
        else:
            with torch.no_grad():
                eps = (x - net(x, t_c, cond)) / t_c
        history = [eps]                 # Cached noise predictions, most recent first.

        for i, t_next in enumerate(self.t_steps[1:-1]):
            gamma, kappa = self.gamma[i], self.kappa[i]
            a, b = self.a[i] / self.a[i].sum(), self.b[i] / self.b[i].sum()
            dt = t_c - t_next
            h = -(1 + gamma) * dt
            v = t_c ** 2 - t_next ** 2
            noise = (gamma * v).sqrt() * randn_like(x)

            # Predictor and its calibrated time.
            x_p = x + h * combine(a, history) + noise
            t_p = (t_next ** 2 + gamma * (1 + gamma) * dt ** 2).sqrt()

            # One fresh evaluation. kappa only adjusts the time input of the network.
            eps = (x_p - net(x_p, kappa * t_p, cond)) / t_p
            history = [eps] + history

            # Corrector: same starting state and same noise as the predictor.
            x = x + h * combine(b, history) + noise

            # Calibrated time of the corrected state.
            delta = t_next - gamma * dt
            A = delta + h * b[0] * (delta / t_p - 1)
            B = 1 + h * b[0] / t_p
            t_c = (A ** 2 + gamma * v * B ** 2).sqrt()
            history = history[:self.max_order]

        # Terminal step to t_n = 0.
        return x - t_c * combine(self.a[-1] / self.a[-1].sum(), history)

#----------------------------------------------------------------------------

@torch.no_grad()
def teacher_sampler(net, x, t_steps, cond=None, solver='ipndm', order=1):
    """Deterministic teacher on the grid t_0 > ... > t_N = 0.

    solver='ipndm' is the multistep solver of the given order (order 1 is Euler),
    solver='heun' is the second-order solver of EDM. Both denoise directly in the
    last step.
    """
    history = []
    for t, t_next in zip(t_steps[:-1], t_steps[1:]):
        denoised = net(x, t, cond)
        if t_next == 0:
            return denoised
        eps = (x - denoised) / t
        if solver == 'heun':
            x_next = x + (t_next - t) * eps
            eps_next = (x_next - net(x_next, t_next, cond)) / t_next
            x = x + (t_next - t) * (eps + eps_next) / 2
        elif solver == 'ipndm':
            history = [eps] + history[:order - 1]
            x = x + (t_next - t) * combine(adams_weights(len(history)).tolist(), history)
        else:
            raise ValueError(f'Unknown teacher solver: {solver}')

#----------------------------------------------------------------------------
