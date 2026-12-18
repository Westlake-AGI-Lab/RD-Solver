"""Text-to-image models from diffusers: Stable Diffusion v1.5 and FLUX.1-dev."""

import math
import torch
from diffusers import FluxPipeline, StableDiffusionPipeline
from rd_solver.models.base import Denoiser, VPDenoiser

#----------------------------------------------------------------------------

class StableDiffusion(VPDenoiser):
    """Noise prediction with classifier-free guidance and an empty unconditional prompt."""

    nfe_per_eval = 2
    text = True

    def __init__(self, path, guidance=7.5, grad_checkpoint=False):
        super().__init__(beta_min=0.00085, beta_max=0.012)
        pipe = StableDiffusionPipeline.from_pretrained(path, safety_checker=None, requires_safety_checker=False)
        pipe.enable_vae_slicing()
        self.unet, self.vae, self.text_encoder, self.tokenizer = pipe.unet, pipe.vae, pipe.text_encoder, pipe.tokenizer
        self.shape = [pipe.unet.config.in_channels] + [pipe.unet.config.sample_size] * 2
        self.guidance = guidance
        self.grad_checkpoint = grad_checkpoint

    def predict_noise(self, x, timestep, cond):
        eps = self.unet(torch.cat([x, x]), torch.cat([timestep, timestep]), cond).sample
        eps_uncond, eps_cond = eps.chunk(2)
        return eps_uncond + self.guidance * (eps_cond - eps_uncond)

    @torch.no_grad()
    def encode(self, c):
        tokens = self.tokenizer([''] * len(c) + c, padding='max_length', truncation=True,
                                max_length=self.tokenizer.model_max_length, return_tensors='pt').input_ids
        return self.text_encoder(tokens.to(self.text_encoder.device))[0]

    def decode(self, x):
        return self.vae.decode(x / self.vae.config.scaling_factor).sample

#----------------------------------------------------------------------------

class Flux(Denoiser):
    """Flow matching, z_s = (1-s) * x_0 + s * noise, seen as x = z_s / (1-s) at noise level t = s / (1-s).

    The noise level is infinite at s = 1, so the grid starts at a finite t_max.
    """

    text = True
    t_min = 0.0

    def __init__(self, path, guidance=3.5, resolution=512, t_max=80.0, dtype='bfloat16', grad_checkpoint=False):
        super().__init__()
        self.pipe = FluxPipeline.from_pretrained(path, torch_dtype=getattr(torch, dtype))
        self.pipe.enable_vae_slicing()
        self.transformer, self.vae = self.pipe.transformer, self.pipe.vae
        self.text_encoders = torch.nn.ModuleList([self.pipe.text_encoder, self.pipe.text_encoder_2])
        if grad_checkpoint:
            self.transformer.enable_gradient_checkpointing()    # Block-wise, finer than `Denoiser`.
        size = resolution // self.pipe.vae_scale_factor
        self.shape = [self.transformer.config.in_channels // 4, size, size]
        self.guidance, self.t_max = guidance, t_max

        # Resolution-dependent shift of the FLUX time schedule.
        c = self.pipe.scheduler.config
        slope = (c.max_shift - c.base_shift) / (c.max_image_seq_len - c.base_image_seq_len)
        self.shift = math.exp(c.base_shift + slope * ((size // 2) ** 2 - c.base_image_seq_len))

    # Model time before the shift. The shifted time is s = t / (1+t).

    def to_noise_level(self, u):
        return self.shift * u / (1 - u)

    def to_model_time(self, t):
        return t / (t + self.shift)

    def denoise(self, x, t, cond):
        B, C, H, W = x.shape
        z, s = x / (1 + t), t / (1 + t)
        tokens = z.reshape(B, C, H // 2, 2, W // 2, 2).permute(0, 2, 4, 1, 3, 5).flatten(3).flatten(1, 2)
        img_ids = torch.stack([torch.zeros(H // 2, W // 2), *torch.meshgrid(
            torch.arange(H // 2.), torch.arange(W // 2.), indexing='ij')], dim=-1).flatten(0, 1)
        dtype = self.transformer.dtype
        velocity = self.transformer(
            hidden_states=tokens.to(dtype), timestep=s.to(dtype).expand(B), img_ids=img_ids.to(x.device, dtype),
            guidance=torch.full([B], self.guidance, device=x.device), return_dict=False, **cond)[0].to(x.dtype)
        velocity = velocity.reshape(B, H // 2, W // 2, C, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)
        return z - s * velocity

    @torch.no_grad()
    def encode(self, c):
        prompt_embeds, pooled, txt_ids = self.pipe.encode_prompt(c, None, device=self.transformer.device)
        return dict(encoder_hidden_states=prompt_embeds, pooled_projections=pooled, txt_ids=txt_ids)

    def decode(self, x):
        c = self.vae.config
        return self.vae.decode((x / c.scaling_factor + c.shift_factor).to(self.vae.dtype)).sample.float()
