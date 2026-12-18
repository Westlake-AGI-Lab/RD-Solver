"""Adams weights and time schedules."""

import torch

#----------------------------------------------------------------------------

def adams_weights(order, implicit=False):
    """Adams-Bashforth (or, if implicit, Adams-Moulton) weights, most recent node first.

    They integrate over one unit step the polynomial that interpolates `order`
    unit-spaced nodes. The weights sum to one.
    """
    nodes = (1 if implicit else 0) - torch.arange(order, dtype=torch.float64)
    powers = torch.arange(order, dtype=torch.float64)
    return torch.linalg.solve(nodes[None, :] ** powers[:, None], 1 / (powers + 1)).float()

def combine(weights, values):
    """Weighted sum of the most recent values."""
    return sum(w * v for w, v in zip(weights, values))

#----------------------------------------------------------------------------

def get_schedule(net, num_steps, schedule='polynomial', rho=7):
    """Return num_steps + 1 noise levels from net.t_max to net.t_min.

    'polynomial' interpolates the 1/rho power of the noise level, 'discrete' that
    of the model's own time.
    """
    r = torch.linspace(0, 1, num_steps + 1, dtype=torch.float64)
    t_max, t_min = (torch.tensor(t, dtype=torch.float64) for t in (net.t_max, net.t_min))
    interpolate = lambda hi, lo: ((1 - r) * hi ** (1 / rho) + r * lo ** (1 / rho)) ** rho
    if schedule == 'polynomial':
        return interpolate(t_max, t_min)
    if schedule == 'discrete':
        return net.to_noise_level(interpolate(net.to_model_time(t_max), net.to_model_time(t_min)))
    raise ValueError(f'Unknown schedule: {schedule}')

def student_steps(net, nfe, afs=False, **schedule):
    """Student grid for a given NFE. The terminal step runs through t_min down to zero."""
    evals, remainder = divmod(nfe, net.nfe_per_eval)
    assert remainder == 0, f'NFE must be a multiple of {net.nfe_per_eval} for this model'
    t_steps = get_schedule(net, evals + int(afs), **schedule)
    t_steps[-1] = 0
    return t_steps

def teacher_steps(net, steps, **schedule):
    """Teacher grid with the given number of steps. The last one denoises from t_min to zero."""
    if net.t_min == 0:
        return get_schedule(net, steps, **schedule)
    t_steps = get_schedule(net, steps - 1, **schedule)
    return torch.cat([t_steps, torch.zeros(1, dtype=t_steps.dtype)])

#----------------------------------------------------------------------------
