"""Generate images with a trained RD-Solver."""

import os
import click
import PIL.Image
import torch
import tqdm
from rd_solver.models import create_model
from rd_solver.solver import RDSolver
from rd_solver.utils import distributed as dist
from rd_solver.utils.misc import StackedRandomGenerator, load_prompts, parse_int_list

@click.command()
@click.option('--ckpt', help='Trained solver, e.g. outputs/00000-cifar10-nfe5/rd_solver.pt', required=True)
@click.option('--outdir', help='Where to save the images', required=True)
@click.option('--seeds', help='One image per seed, e.g. 1,2,5-10', default='0-63', show_default=True)
@click.option('--batch', help='Batch size per GPU', type=int, default=64, show_default=True)
@click.option('--prompt', help='Text prompt for all images')
@click.option('--prompts', help='Prompt file (.jsonl, .csv, .txt), image i uses line seed_i')
@click.option('--model_path', help='Override the base model path stored in the checkpoint')
@torch.no_grad()
def main(ckpt, outdir, seeds, batch, prompt, prompts, model_path):
    dist.init()
    ckpt = torch.load(ckpt, map_location='cpu', weights_only=True)
    cfg = ckpt['config']
    if model_path is not None:
        cfg['model']['path'] = model_path

    net = create_model(**cfg['model'])
    s = cfg['solver']
    solver = RDSolver(ckpt['t_steps'], history=s['history'], afs=s['afs'], gamma_range=s['gamma_range']).cuda()
    solver.load_state_dict(ckpt['state'])
    if net.text:
        assert (prompt is None) != (prompts is None), 'Text-to-image models need either --prompt or --prompts'
        prompts = load_prompts(prompts) if prompts else None

    seeds = torch.tensor(parse_int_list(seeds))
    batches = seeds.split(batch)[dist.get_rank()::dist.get_world_size()]
    dist.print0(f"Generating {len(seeds)} images with {cfg['name']} at {ckpt['nfe']} NFE in {outdir}")
    for batch_seeds in tqdm.tqdm(batches, disable=dist.get_rank() != 0):
        batch_seeds = batch_seeds.tolist()
        rnd = StackedRandomGenerator('cuda', batch_seeds)
        z, c = rnd.randn(net.shape), None
        if net.text:
            c = [prompts[i] if prompts else prompt for i in batch_seeds]
        elif net.num_classes:
            c = rnd.randint(net.num_classes)
        x = solver(net, solver.t_steps[0] * z, net.encode(c), randn_like=rnd.randn_like)
        images = ((net.decode(x) + 1) * 127.5).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        for seed, image in zip(batch_seeds, images):
            folder = os.path.join(outdir, f'{seed - seed % 1000:06d}')
            os.makedirs(folder, exist_ok=True)
            PIL.Image.fromarray(image).save(os.path.join(folder, f'{seed:06d}.png'))
    dist.barrier()

if __name__ == '__main__':
    main()
