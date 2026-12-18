"""Cache teacher endpoints. Finished shards are skipped, so the script can be resumed."""

import os
import click
import torch
import tqdm
from rd_solver.pairs import pairs_dir
from rd_solver.models import create_model
from rd_solver.solver import teacher_sampler
from rd_solver.solver_utils import teacher_steps
from rd_solver.utils import distributed as dist
from rd_solver.utils.misc import StackedRandomGenerator, load_config, load_prompts

SEED_OFFSET = 1_000_000     # Keeps training noise disjoint from the evaluation seeds 0-49999.

@click.command()
@click.option('--config', help='Path to a YAML config', required=True)
@click.option('--nfe', help='Student NFE (some teachers depend on it)', type=int, required=True)
@click.option('--pairs', help='Where to store the pairs', default='data/pairs', show_default=True)
@click.option('--batch', help='Batch size per GPU', type=int, default=64, show_default=True)
@torch.no_grad()
def main(config, nfe, pairs, batch):
    dist.init()
    cfg = load_config(config, nfe)
    teacher, num_pairs = cfg['teacher'], cfg['num_pairs']
    path = pairs_dir(pairs, cfg)
    os.makedirs(path, exist_ok=True)

    net = create_model(**cfg['model'])
    t_steps = teacher_steps(net, teacher['steps'], schedule=teacher['schedule'], rho=teacher['rho']).float().cuda()
    prompts = load_prompts(cfg['prompts']) if net.text else None

    starts = range(0, num_pairs, batch)[dist.get_rank()::dist.get_world_size()]
    for start in tqdm.tqdm(starts, desc=path, disable=dist.get_rank() != 0):
        shard = os.path.join(path, f'{start:08d}.pt')
        if os.path.isfile(shard):
            continue
        indices = range(start, min(start + batch, num_pairs))
        rnd = StackedRandomGenerator('cuda', [SEED_OFFSET + i for i in indices])
        z, c = rnd.randn(net.shape), None
        if net.text:
            c = [prompts[i % len(prompts)] for i in indices]
        elif net.num_classes:
            c = rnd.randint(net.num_classes)
        y = teacher_sampler(net, t_steps[0] * z, t_steps, net.encode(c), teacher['solver'], teacher['order'])
        data = dict(start=start, z=z.cpu(), c=c.cpu() if isinstance(c, torch.Tensor) else c, y=y.cpu())
        torch.save(data, shard + '.tmp')
        os.replace(shard + '.tmp', shard)
    dist.barrier()

if __name__ == '__main__':
    main()
