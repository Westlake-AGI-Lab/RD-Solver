"""Minimal helpers for torchrun. Everything also works in a plain single process."""

import os
import torch

def init():
    if int(os.environ.get('WORLD_SIZE', 1)) > 1:
        torch.distributed.init_process_group('nccl')
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))

def get_rank():
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

def get_world_size():
    return torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

def barrier():
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

def print0(*args, **kwargs):
    if get_rank() == 0:
        print(*args, **kwargs, flush=True)

def average(tensors):
    """Average tensors over all processes, in place."""
    if torch.distributed.is_initialized():
        for tensor in tensors:
            torch.distributed.all_reduce(tensor)
            tensor /= get_world_size()
