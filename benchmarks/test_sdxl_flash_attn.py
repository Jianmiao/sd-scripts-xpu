"""Sanity check: SDXL CrossAttention FlashAttention-style path vs SDPA.

Run from E:\\anima lora训练炉:
  python benchmarks/test_sdxl_flash_attn.py
"""

import torch
from einops import rearrange


def _sync(device):
    if device.type == "xpu":
        torch.xpu.synchronize()


def main():
    from library.sdxl_original_unet import CrossAttention

    device = torch.device("xpu" if torch.xpu.is_available() else "cpu")
    dtype = torch.bfloat16
    torch.manual_seed(0)

    cases = [
        ("self", 640, None, (1, 4096, 640), None),
        ("cross", 640, 2048, (1, 4096, 640), (1, 77, 2048)),
        ("self-small", 320, None, (1, 1024, 320), None),
        ("cross-small", 320, 2048, (1, 1024, 320), (1, 77, 2048)),
    ]

    for name, qdim, cdim, xshape, ctxshape in cases:
        ca = CrossAttention(query_dim=qdim, cross_attention_dim=cdim, heads=10 if qdim == 640 else 5, dim_head=64)
        ca = ca.to(device=device, dtype=dtype)
        x = torch.randn(*xshape, device=device, dtype=dtype)
        ctx = torch.randn(*ctxshape, device=device, dtype=dtype) if ctxshape else None

        with torch.no_grad():
            ca.set_use_flash_attn(False)
            ca.set_use_sdpa(True)
            ref = ca.forward_sdpa(x, ctx)

            ca.set_use_flash_attn(True)
            out = ca.forward_flash_attn(x, ctx)

        max_abs = (out.float() - ref.float()).abs().max().item()
        denom = ref.float().abs().max().item() + 1e-8
        print(f"{name:12s} shape={tuple(out.shape)} max_abs={max_abs:.6f} rel={max_abs/denom:.4%}")

        ca.zero_grad(set_to_none=True)
        loss = ca.forward_flash_attn(x, ctx).float().mean()
        loss.backward()
        _sync(device)
        grads = [p.grad for p in ca.parameters() if p.grad is not None]
        bad = [g for g in grads if not torch.isfinite(g).all()]
        print(f"{name:12s} backward grads={len(grads)} nonfinite={len(bad)}")


if __name__ == "__main__":
    main()
