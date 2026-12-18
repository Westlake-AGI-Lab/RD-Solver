"""Train RD-Solver on cached teacher endpoints. The base model stays frozen."""

import json
import os
import re
import time
import click
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from rd_solver.pairs import PairDataset, pairs_dir
from rd_solver.loss import EndpointLoss
from rd_solver.models import create_model
from rd_solver.solver import RDSolver
from rd_solver.solver_utils import student_steps
from rd_solver.utils import distributed as dist
from rd_solver.utils.misc import load_config

def make_run_dir(outdir, desc):
    """Create outdir/00000-desc, outdir/00001-desc, ..."""
    os.makedirs(outdir, exist_ok=True)
    ids = [int(m.group()) for m in (re.match(r'\d+', d) for d in os.listdir(outdir)) if m]
    run_dir = os.path.join(outdir, f'{max(ids, default=-1) + 1:05d}-{desc}')
    os.makedirs(run_dir)
    return run_dir

def make_scheduler(optimizer, updates, warmup):
    """Linear warmup from 10% of the learning rate, then cosine decay to 1%."""
    warmup = int(updates * warmup)
    cosine = CosineAnnealingLR(optimizer, updates - warmup, eta_min=0.01 * optimizer.defaults['lr'])
    if warmup == 0:
        return cosine
    return SequentialLR(optimizer, [LinearLR(optimizer, 0.1, 1.0, warmup), cosine], [warmup])

@click.command()
@click.option('--config', help='Path to a YAML config', required=True)
@click.option('--nfe', help='Number of function evaluations', type=int, required=True)
@click.option('--pairs', help='Where the teacher pairs are stored', default='data/pairs', show_default=True)
@click.option('--outdir', help='Where to save the results', default='outputs', show_default=True)
@click.option('--batch', help='Override the total batch size', type=int)
@click.option('--steps', help='Override the number of backward passes', type=int)
@click.option('--seed', help='Random seed', type=int, default=0, show_default=True)
def main(config, nfe, pairs, outdir, batch, steps, seed):
    dist.init()
    rank, world_size = dist.get_rank(), dist.get_world_size()
    cfg = load_config(config, nfe)
    opts = cfg['train']
    opts['batch_size'] = batch or opts['batch_size']
    opts['backward_passes'] = steps or opts['backward_passes']
    assert opts['batch_size'] % world_size == 0, 'The total batch size must be divisible by the number of GPUs'
    torch.manual_seed(seed * world_size + rank)     # Student noise differs across processes.

    # Frozen base model, learnable solver, and loss.
    net = create_model(**cfg['model'])
    s = cfg['solver']
    t_steps = student_steps(net, nfe, afs=s['afs'], schedule=s['schedule'], rho=s['rho'])
    solver = RDSolver(t_steps, history=s['history'], afs=s['afs'], gamma_range=s['gamma_range']).cuda()
    loss_fn = EndpointLoss(**cfg['loss']).cuda()
    data = PairDataset(pairs_dir(pairs, cfg), cfg['num_pairs'])
    batches = data.batches(opts['batch_size'], seed, rank, world_size)

    # One optimizer for all parameters. AdamW without weight decay is Adam.
    accumulate = opts['accumulate']
    updates = opts['backward_passes'] // accumulate
    optimizer = torch.optim.AdamW(solver.parameters(), lr=opts['lr'], weight_decay=opts['weight_decay'])
    scheduler = make_scheduler(optimizer, updates, opts['warmup'])

    run_dir = None
    if rank == 0:
        run_dir = make_run_dir(outdir, f"{cfg['name']}-nfe{nfe}")
        print(f'Saving to {run_dir}')
        print(json.dumps(cfg, indent=2))

    def save(name):
        if rank == 0:
            torch.save(dict(config=cfg, nfe=nfe, t_steps=t_steps, state=solver.state_dict()), os.path.join(run_dir, name))

    running, start_time = [], time.time()
    for step in range(1, updates + 1):
        optimizer.zero_grad()
        for _ in range(accumulate):
            z, c, y = next(batches)
            z, y = z.cuda(), y.cuda()
            x = solver(net, solver.t_steps[0] * z, net.encode(c.cuda() if isinstance(c, torch.Tensor) else c))
            loss = loss_fn(x, y).mean()
            (loss / accumulate).backward()
            running.append(loss.detach())
        dist.average([p.grad for p in solver.parameters()])
        grad_norm = torch.nn.utils.clip_grad_norm_(solver.parameters(), opts['max_grad_norm'], error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()

        if step % 50 == 0 or step == updates:
            mean_loss = torch.stack(running).mean()
            dist.average([mean_loss])
            running = []
            stats = dict(step=step, loss=mean_loss.item(), grad_norm=grad_norm.item(), lr=scheduler.get_last_lr()[0],
                         time=time.time() - start_time, gamma=solver.gamma.tolist(), kappa=solver.kappa.tolist())
            if rank == 0:
                print('step {step}/{updates}  loss {loss:.5f}  grad {grad_norm:.3f}  lr {lr:.2e}  {time:.0f}s  '
                      'gamma {g}'.format(updates=updates, g=[f'{g:.1e}' for g in stats['gamma']], **stats), flush=True)
                with open(os.path.join(run_dir, 'stats.jsonl'), 'a') as f:
                    f.write(json.dumps(stats) + '\n')
        if step % opts['save_every'] == 0 and step < updates:
            save(f'rd_solver-{step:06d}.pt')
    save('rd_solver.pt')

if __name__ == '__main__':
    main()
