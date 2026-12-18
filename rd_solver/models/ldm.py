"""LDM-VQ-4 for LSUN-Bedroom.

A compact version of the unconditional UNet and the VQ decoder from
https://github.com/CompVis/latent-diffusion (MIT License). Module names match the
official checkpoint.
"""

import io
import math
import zipfile
import torch
import torch.nn.functional as F
from torch import nn
import dnnlib
from rd_solver.models.base import VPDenoiser

#----------------------------------------------------------------------------
# UNet.

class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, c_emb):
        super().__init__()
        self.in_layers = nn.Sequential(nn.GroupNorm(32, c_in), nn.SiLU(), nn.Conv2d(c_in, c_out, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(c_emb, c_out))
        self.out_layers = nn.Sequential(
            nn.GroupNorm(32, c_out), nn.SiLU(), nn.Identity(), nn.Conv2d(c_out, c_out, 3, padding=1))
        self.skip_connection = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb):
        h = self.in_layers(x) + self.emb_layers(emb)[:, :, None, None]
        return self.skip_connection(x) + self.out_layers(h)

class AttentionBlock(nn.Module):
    def __init__(self, c, c_head=32):
        super().__init__()
        self.c_head = c_head
        self.norm = nn.GroupNorm(32, c)
        self.qkv = nn.Conv1d(c, 3 * c, 1)
        self.proj_out = nn.Conv1d(c, c, 1)

    def forward(self, x, emb):
        B, C, H, W = x.shape
        qkv = self.qkv(self.norm(x.flatten(2))).reshape(B, C // self.c_head, 3, self.c_head, H * W)
        q, k, v = qkv.transpose(3, 4).unbind(2)
        h = F.scaled_dot_product_attention(q, k, v).transpose(2, 3).reshape(B, C, H * W)
        return x + self.proj_out(h).reshape(B, C, H, W)

class Conv(nn.Conv2d):
    def forward(self, x, emb):
        return super().forward(x)

class Downsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.op = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x, emb):
        return self.op(x)

class Upsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x, emb=None):
        return self.conv(F.interpolate(x, scale_factor=2, mode='nearest'))

class UNet(nn.Module):
    def __init__(self, c_img=3, c=224, mults=(1, 2, 3, 4), num_blocks=2, attn_levels=(1, 2, 3)):
        super().__init__()
        self.c, c_emb, ch = c, 4 * c, c
        self.time_embed = nn.Sequential(nn.Linear(c, c_emb), nn.SiLU(), nn.Linear(c_emb, c_emb))
        block = lambda c_in, c_out, level: (
            [ResBlock(c_in, c_out, c_emb)] + [AttentionBlock(c_out)] * (level in attn_levels))

        self.input_blocks, skips = nn.ModuleList([nn.ModuleList([Conv(c_img, c, 3, padding=1)])]), [c]
        for level, mult in enumerate(mults):
            for _ in range(num_blocks):
                self.input_blocks.append(nn.ModuleList(block(ch, c * mult, level)))
                ch = c * mult
                skips.append(ch)
            if level < len(mults) - 1:
                self.input_blocks.append(nn.ModuleList([Downsample(ch)]))
                skips.append(ch)

        self.middle_block = nn.ModuleList([ResBlock(ch, ch, c_emb), AttentionBlock(ch), ResBlock(ch, ch, c_emb)])

        self.output_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(mults))):
            for i in range(num_blocks + 1):
                layers = block(ch + skips.pop(), c * mult, level)
                ch = c * mult
                if level > 0 and i == num_blocks:
                    layers.append(Upsample(ch))
                self.output_blocks.append(nn.ModuleList(layers))
        self.out = nn.Sequential(nn.GroupNorm(32, ch), nn.SiLU(), nn.Conv2d(ch, c_img, 3, padding=1))

    def forward(self, x, timestep):
        freqs = torch.exp(-math.log(10000) * torch.arange(self.c // 2, device=x.device) / (self.c // 2))
        angles = timestep[:, None] * freqs
        emb = self.time_embed(torch.cat([angles.cos(), angles.sin()], dim=1))
        skips = []
        for layers in self.input_blocks:
            for layer in layers:
                x = layer(x, emb)
            skips.append(x)
        for layer in self.middle_block:
            x = layer(x, emb)
        for layers in self.output_blocks:
            x = torch.cat([x, skips.pop()], dim=1)
            for layer in layers:
                x = layer(x, emb)
        return self.out(x)

#----------------------------------------------------------------------------
# VQ decoder.

class DecoderBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(32, c_in, eps=1e-6), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(32, c_out, eps=1e-6), nn.Conv2d(c_out, c_out, 3, padding=1)
        if c_in != c_out:
            self.nin_shortcut = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x):
        h = self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))
        return h + (self.nin_shortcut(x) if hasattr(self, 'nin_shortcut') else x)

class DecoderAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = nn.GroupNorm(32, c, eps=1e-6)
        self.q, self.k, self.v, self.proj_out = [nn.Conv2d(c, c, 1) for _ in range(4)]

    def forward(self, x):
        h = self.norm(x)
        q, k, v = [f(h).flatten(2).transpose(1, 2) for f in (self.q, self.k, self.v)]
        h = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape)
        return x + self.proj_out(h)

class Decoder(nn.Module):
    def __init__(self, c_img=3, c_z=3, c=128, mults=(1, 2, 4), num_blocks=2):
        super().__init__()
        ch = c * mults[-1]
        self.conv_in = nn.Conv2d(c_z, ch, 3, padding=1)
        self.mid = nn.ModuleDict(dict(
            block_1=DecoderBlock(ch, ch), attn_1=DecoderAttention(ch), block_2=DecoderBlock(ch, ch)))
        up = []
        for level, mult in reversed(list(enumerate(mults))):
            stage = nn.ModuleDict(dict(block=nn.ModuleList()))
            for _ in range(num_blocks + 1):
                stage['block'].append(DecoderBlock(ch, c * mult))
                ch = c * mult
            if level > 0:
                stage['upsample'] = Upsample(ch)
            up.insert(0, stage)
        self.up = nn.ModuleList(up)
        self.norm_out, self.conv_out = nn.GroupNorm(32, ch, eps=1e-6), nn.Conv2d(ch, c_img, 3, padding=1)

    def forward(self, z):
        h = self.conv_in(z)
        for layer in self.mid.values():
            h = layer(h)
        for stage in reversed(self.up):
            for layer in stage['block']:
                h = layer(h)
            if 'upsample' in stage:
                h = stage['upsample'](h)
        return self.conv_out(F.silu(self.norm_out(h)))

#----------------------------------------------------------------------------

class LDM(VPDenoiser):
    shape = [3, 64, 64]

    def __init__(self, path, grad_checkpoint=False):
        super().__init__(beta_min=0.0015, beta_max=0.0195)
        self.unet, self.decoder = UNet(), Decoder()
        self.codebook, self.post_quant_conv = nn.Embedding(8192, 3), nn.Conv2d(3, 3, 1)
        self.grad_checkpoint = grad_checkpoint
        self.load(path)

    def load(self, path):
        """Read `model.ckpt`, or the official zip file that contains it, from a path or URL."""
        with dnnlib.util.open_url(path) as f:
            data = zipfile.ZipFile(f).read('model.ckpt') if path.endswith('.zip') else f.read()
        state = torch.load(io.BytesIO(data), map_location='cpu', weights_only=False)['state_dict']
        first_stage = lambda prefix: {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        # The EMA weights are stored under the parameter names without dots.
        ema = lambda name: state['model_ema.' + f'diffusion_model.{name}'.replace('.', '')]
        self.unet.load_state_dict({name: ema(name) for name in self.unet.state_dict()})
        self.decoder.load_state_dict(first_stage('first_stage_model.decoder.'))
        self.codebook.load_state_dict(first_stage('first_stage_model.quantize.embedding.'))
        self.post_quant_conv.load_state_dict(first_stage('first_stage_model.post_quant_conv.'))

    def predict_noise(self, x, timestep, cond):
        return self.unet(x, timestep)

    def decode(self, x):
        z = x.permute(0, 2, 3, 1)
        codes = torch.cdist(z.flatten(0, 2)[None], self.codebook.weight[None])[0].argmin(1)
        return self.decoder(self.post_quant_conv(self.codebook(codes).reshape(z.shape).permute(0, 3, 1, 2)))
