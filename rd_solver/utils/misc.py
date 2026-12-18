"""Configs, prompts, and per-sample random numbers."""

import csv
import json
import re
import torch
import yaml

def load_config(path, nfe):
    """Load a YAML config and apply the settings that depend on the NFE."""
    with open(path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    for section, values in (cfg.pop('per_nfe', None) or {}).get(nfe, {}).items():
        cfg[section].update(values)
    return cfg

def load_prompts(path):
    """Read prompts from .jsonl ("prompt"), .csv ("text"), or plain text with one prompt per line."""
    with open(path, encoding='utf-8', newline='') as f:
        if path.endswith('.csv'):
            return [row['text'] for row in csv.DictReader(f)]
        lines = [line.strip() for line in f if line.strip()]
    return [json.loads(line)['prompt'] for line in lines] if path.endswith('.jsonl') else lines

def parse_int_list(s):
    """Parse '1,2,5-10' into [1, 2, 5, 6, 7, 8, 9, 10]."""
    ranges = [re.fullmatch(r'(\d+)(?:-(\d+))?', p).groups() for p in s.split(',')]
    return [i for lo, hi in ranges for i in range(int(lo), int(hi or lo) + 1)]

class StackedRandomGenerator:
    """One generator per sample, so a sample depends only on its own seed."""

    def __init__(self, device, seeds):
        self.device = device
        self.generators = [torch.Generator(device).manual_seed(int(seed)) for seed in seeds]

    def randn(self, shape):
        return torch.stack([torch.randn(shape, generator=g, device=self.device) for g in self.generators])

    def randn_like(self, x):
        return self.randn(x.shape[1:]).to(x.dtype)

    def randint(self, high):
        return torch.cat([torch.randint(high, [1], generator=g, device=self.device) for g in self.generators])
