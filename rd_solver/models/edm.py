"""EDM checkpoints: CIFAR-10, FFHQ, AFHQv2, and ImageNet-64."""

import pickle
import torch
import dnnlib
from rd_solver.models.base import Denoiser

class EDM(Denoiser):
    def __init__(self, path, grad_checkpoint=False):
        super().__init__()
        with dnnlib.util.open_url(path) as f:
            self.net = pickle.load(f)['ema']
        self.net.use_fp16 = False       # Half precision underflows in the backward pass.
        self.shape = [self.net.img_channels, self.net.img_resolution, self.net.img_resolution]
        self.num_classes = self.net.label_dim
        self.grad_checkpoint = grad_checkpoint

    def denoise(self, x, t, cond):
        return self.net(x, t, cond)

    def encode(self, c):
        return None if c is None else torch.nn.functional.one_hot(c, self.num_classes).float()
