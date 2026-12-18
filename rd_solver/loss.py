"""Endpoint discrepancy between student and teacher outputs, one value per sample."""

import pickle
import torch
import dnnlib

INCEPTION = 'https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/metrics/inception-2015-12-05.pkl'

class EndpointLoss(torch.nn.Module):
    """Squared distance of Inception features ('inception') or of the final states ('l2').

    Both average over coordinates, which rescales the bound by a constant.
    """

    def __init__(self, space, inception_path=INCEPTION):
        super().__init__()
        assert space in ['inception', 'l2']
        self.detector = None
        if space == 'inception':
            with dnnlib.util.open_url(inception_path) as f:
                self.detector = pickle.load(f).eval().requires_grad_(False)

    def features(self, x):
        if self.detector is None:
            return x.float()
        return self.detector(((x + 1) * 127.5).clamp(0, 255), return_features=True)

    def forward(self, x, y):
        with torch.no_grad():
            target = self.features(y)
        return (self.features(x) - target).square().flatten(1).mean(1)
