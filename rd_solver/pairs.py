"""Cached teacher endpoints (z, c, y): initial noise, conditioning, and teacher output."""

import glob
import os
import torch

def pairs_dir(root, cfg):
    """Pairs depend on the model and the teacher only, so student budgets share them."""
    t = cfg['teacher']
    return os.path.join(root, f"{cfg['name']}-{t['solver']}{t['order']}-{t['steps']}steps-{t['schedule']}{t['rho']:g}")

class PairDataset:
    """All pairs in memory. `batches` yields an endless, reshuffled stream for one process."""

    def __init__(self, path, num_pairs):
        shards = [torch.load(f, weights_only=True) for f in sorted(glob.glob(os.path.join(path, '*.pt')))]
        start = [0]
        for shard in shards:
            assert shard['start'] == start[-1], f'Pairs {start[-1]} and later are missing in {path}'
            start.append(start[-1] + len(shard['z']))
        assert start[-1] >= num_pairs, f'{path} has {start[-1]} of {num_pairs} pairs, run generate_pairs first'
        self.num_pairs = num_pairs
        self.z = torch.cat([s['z'] for s in shards])
        self.y = torch.cat([s['y'] for s in shards])
        c = [s['c'] for s in shards]
        if isinstance(c[0], torch.Tensor):
            self.c = torch.cat(c)
        else:
            self.c = None if c[0] is None else sum(c, [])

    def batches(self, batch_size, seed=0, rank=0, world_size=1):
        rng = torch.Generator().manual_seed(seed)
        while True:
            order = torch.randperm(self.num_pairs, generator=rng)
            for batch in order.split(batch_size)[:self.num_pairs // batch_size]:
                idx = batch[rank::world_size]
                c = [self.c[i] for i in idx] if isinstance(self.c, list) else self.c
                yield self.z[idx], c[idx] if isinstance(c, torch.Tensor) else c, self.y[idx]
