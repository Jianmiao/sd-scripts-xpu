"""Probe SDXL VAE encode memory at 1536x1536 on the current device.

Uses the real SDXL VAE architecture/config with random weights; no checkpoint
load. This isolates the VAE encoder memory behavior (the training cache path
calls vae.encode on a 1536x1536 image tensor).

Run from E:\\anima lora训练炉:
  python benchmarks/vae_encode_1536_probe.py
"""

import time

import torch
from diffusers import AutoencoderKL

from library import model_util


def _sync(device):
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _reset(device):
    if device.type == "xpu":
        torch.xpu.empty_cache()
        torch.xpu.reset_peak_memory_stats()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_mb(device):
    if device.type == "xpu":
        return torch.xpu.max_memory_allocated() / 1024**2
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1024**2
    return 0.0


def _encode(vae, x, tiled: bool, tile_size: int = None):
    if hasattr(vae, "use_tiling"):
        vae.use_tiling = tiled
    if tiled and tile_size is not None:
        vae.tile_sample_min_size = tile_size
        vae.tile_latent_min_size = tile_size // 8
    _reset(x.device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = vae.encode(x).latent_dist.sample()
    _sync(x.device)
    dt = time.perf_counter() - t0
    return out, dt, _peak_mb(x.device)


def main():
    device = torch.device("xpu" if torch.xpu.is_available() else "cpu")
    dtype = torch.bfloat16
    print(f"device={device} dtype={dtype}")

    vae = AutoencoderKL(**model_util.create_vae_diffusers_config()).to(device=device, dtype=dtype)
    vae.eval()
    vae.requires_grad_(False)

    for size in (1024, 1536):
        x = torch.randn(1, 3, size, size, device=device, dtype=dtype)
        print(f"\n--- {size}x{size}, no tiling ---")
        try:
            out, dt, peak = _encode(vae, x, tiled=False)
            print(f"OK shape={tuple(out.shape)} time={dt:.1f}s peak={peak:.1f}MB")
        except Exception as e:
            print(f"FAILED {type(e).__name__}: {e}")

        for tile in (256, 512):
            print(f"--- {size}x{size}, tiled {tile} ---")
            try:
                out, dt, peak = _encode(vae, x, tiled=True, tile_size=tile)
                print(f"OK shape={tuple(out.shape)} time={dt:.1f}s peak={peak:.1f}MB")
            except Exception as e:
                print(f"FAILED {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
