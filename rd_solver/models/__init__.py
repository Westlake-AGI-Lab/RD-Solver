"""Frozen base models behind one interface, see base.py.

To add a model, subclass `Denoiser` and list it below. The solver, the training
loop, and the sampling script do not change.
"""

import importlib

MODELS = {
    'edm':  'rd_solver.models.edm.EDM',
    'ldm':  'rd_solver.models.ldm.LDM',
    'sd':   'rd_solver.models.text_to_image.StableDiffusion',
    'flux': 'rd_solver.models.text_to_image.Flux',
}

def create_model(type, device='cuda', **kwargs):
    module, name = MODELS[type].rsplit('.', 1)
    net = getattr(importlib.import_module(module), name)(**kwargs)
    return net.eval().requires_grad_(False).to(device)
