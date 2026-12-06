"""XPU-friendly memory-efficient (FlashAttention-style) attention.

Anima 的 head_dim 是 128、1536px 下序列长度 9216。PyTorch XPU 的 SDPA 只有
math 后端，会物化 Sq x Sk 的完整注意力矩阵，训练首步 backward 直接 OOM；
fa2_xpu 的 Triton kernel 虽然省显存，但本机 tl.dot 未走 XMX，单层前向就要
十几秒，不能用于训练。

本模块用 PyTorch 的 GEMM + softmax 做分块注意力，提供两条路径：
- fast（默认）：按 query 分块，只物化 [chunk, Sk] 的分数/概率矩阵，bf16 P
  在 1536px（N=9216）峰值约 3.2–3.6GB，避免 SDPA 的 S×S 矩阵；速度最快；
- lowmem（ANIMA_XPU_ATTN_MODE=lowmem）：不保存 P，backward 用 q/k/v 与
  logsumexp 重算，峰值约 1.8GB，但慢约 5x。
两条路径都支持 q/k/v 序列长度不同（cross-attention 也适用），非 causal。

实机结论（2026-12，双 Arc A770 16GB，1536×1536）：
- 这是 1536 档唯一能跑的选择。SDPA 在 XPU 只有 math 后端，会物化完整的
  9216×9216 分数矩阵，SDXL 首步就把 16GB 撑爆、且 s/it 高到 34.6；
  同一份数据切到分块注意力后 8.6–9.0 s/it，约 3.5 倍提速，显存 14.3GB 不溢出。
- 分块大小 1024 是实测最优点（Anima 1536 下单步 148s → 58~75s，约 2.2 倍）；
  512 反而更慢，2048 退化到约 90s。默认已设为 1024；
  8GB 显存卡（A750/A580）如需更紧的峰值可设 ANIMA_XPU_ATTN_CHUNK=512。
- 单算子微基准里各 chunk 差异很小，那是因为没算上 28 层激活叠加后的分配器行为，
  以整模实跑为准，不要用微基准反推「chunk 无用」。
"""

import os

import torch

_DEFAULT_CHUNK = max(1, int(os.environ.get("ANIMA_XPU_ATTN_CHUNK", "1024")))
_MODE = os.environ.get("ANIMA_XPU_ATTN_MODE", "fast").lower()
# ANIMA_XPU_ATTN_GC=1 wraps the fast path in torch.utils.checkpoint: the
# per-layer probability matrices are recomputed during backward instead of
# being stored. At 1536px that removes roughly 8.5GB of peak activations
# (28 layers x 302MB), at the cost of one extra attention forward pass.
_GC = os.environ.get("ANIMA_XPU_ATTN_GC", "0").lower() in ("1", "true", "yes", "on")


class _ChunkedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, chunk_size: int, scale: float):
        # q: [B, H, Sq, D], k/v: [B, H, Sk, D]
        b, h, sq, d = q.shape
        sk = k.shape[2]
        out = torch.empty_like(q)
        lse = torch.empty((b, h, sq), device=q.device, dtype=torch.float32)

        for start in range(0, sq, chunk_size):
            end = min(start + chunk_size, sq)
            qc = q[:, :, start:end]
            scores = torch.matmul(qc, k.transpose(-1, -2)) * scale
            scores_f = scores.float()
            lse_c = torch.logsumexp(scores_f, dim=-1)
            p = torch.exp(scores_f - lse_c[..., None]).to(v.dtype)
            out[:, :, start:end] = torch.matmul(p, v)
            lse[:, :, start:end] = lse_c

        ctx.save_for_backward(q, k, v, out, lse)
        ctx.chunk_size = chunk_size
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, out, lse = ctx.saved_tensors
        b, h, sq, d = q.shape
        sk = k.shape[2]
        chunk_size = ctx.chunk_size
        scale = ctx.scale

        do = do.contiguous()
        delta = (do.float() * out.float()).sum(dim=-1)  # [B, H, Sq]

        dq = torch.empty_like(q)
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.zeros_like(v, dtype=torch.float32)

        k_t = k.transpose(-1, -2)
        v_t = v.transpose(-1, -2)

        for start in range(0, sq, chunk_size):
            end = min(start + chunk_size, sq)
            qc = q[:, :, start:end]
            doc = do[:, :, start:end]
            lse_c = lse[:, :, start:end]
            delta_c = delta[:, :, start:end]

            scores = torch.matmul(qc, k_t) * scale
            p = torch.exp(scores.float() - lse_c[..., None])  # [B, H, chunk, Sk]

            dp = torch.matmul(doc, v_t).float()
            ds = (p * (dp - delta_c[..., None]) * scale).to(q.dtype)

            dq[:, :, start:end] = torch.matmul(ds, k)
            dk += torch.matmul(ds.transpose(-1, -2), qc)
            dv += torch.matmul(p.to(v.dtype).transpose(-1, -2), doc)

        return dq, dk.to(k.dtype), dv.to(v.dtype), None, None


def _fast_chunked_attention(q, k, v, chunk_size, scale):
    """Fast path: tiled matmul/softmax, autograd stores bf16 P.

    At 1536px (N=9216, H=16, D=128) it peaks around 3.1GB instead of SDPA's
    >25GB, and is ~5x faster than the recompute-heavy lowmem path.
    """
    outs = []
    k_t = k.transpose(-1, -2)
    for start in range(0, q.shape[2], chunk_size):
        end = min(start + chunk_size, q.shape[2])
        qc = q[:, :, start:end]
        scores = torch.matmul(qc, k_t) * scale
        p = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(p, v))
    return torch.cat(outs, dim=2)


def _fast_chunked_attention_gc(q, k, v, chunk_size, scale):
    """Checkpointed fast path: trade one extra forward for ~8.5GB at 1536px.

    Without checkpointing autograd keeps every chunk's probability matrix alive
    until backward (28 layers x 302MB). Recomputing them during backward drops
    that peak so the 16GB card stops thrashing into shared memory.
    """
    needs_grad = (
        torch.is_grad_enabled()
        and (q.requires_grad or k.requires_grad or v.requires_grad)
    )
    if not needs_grad:
        return _fast_chunked_attention(q, k, v, chunk_size, scale)
    return torch.utils.checkpoint.checkpoint(
        _fast_chunked_attention,
        q,
        k,
        v,
        chunk_size,
        scale,
        use_reentrant=False,
    )


def chunked_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    chunk_size: int = 0,
    scale: float = None,
) -> torch.Tensor:
    """Tiled attention with bounded peak memory.

    Modes (env ANIMA_XPU_ATTN_MODE):
    - fast (default): stores bf16 P per chunk, ~3GB per layer at N=9216; fastest.
    - lowmem: custom autograd, recomputes P in backward, ~1.8GB per layer, ~5x slower.

    Env ANIMA_XPU_ATTN_GC=1 additionally wraps the fast path in
    torch.utils.checkpoint, removing the stored P entirely for ~15% more compute.

    Args:
        q: [B, H, Sq, D]
        k: [B, H, Sk, D]
        v: [B, H, Sk, D]
    Returns:
        [B, H, Sq, D]
    """
    assert q.shape[-1] == k.shape[-1] == v.shape[-1], "q/k/v head_dim must match"
    assert k.shape[2] == v.shape[2], "k/v sequence length must match"
    chunk_size = chunk_size or _DEFAULT_CHUNK
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if _MODE == "lowmem":
        return _ChunkedAttention.apply(q, k, v, chunk_size, scale)
    if _GC:
        return _fast_chunked_attention_gc(q, k, v, chunk_size, scale)
    return _fast_chunked_attention(q, k, v, chunk_size, scale)


def chunked_attention_op(
    q_B_S_H_D: torch.Tensor,
    k_B_S_H_D: torch.Tensor,
    v_B_S_H_D: torch.Tensor,
) -> torch.Tensor:
    """Adapter for library.anima_models.Attention: [B, S, H, D] -> [B, S, H*D]."""
    b, s, h, d = q_B_S_H_D.shape
    q = q_B_S_H_D.transpose(1, 2).contiguous()
    k = k_B_S_H_D.transpose(1, 2).contiguous()
    v = v_B_S_H_D.transpose(1, 2).contiguous()
    out = chunked_attention(q, k, v)
    return out.transpose(1, 2).reshape(b, s, h * d)


def forward_chunked_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    chunk_size: int = 0,
    scale: float = None,
) -> torch.Tensor:
    """Forward-only tiled attention for frozen encoders/decoders.

    Unlike chunked_attention this never branches on ANIMA_XPU_ATTN_MODE and is
    plain PyTorch tiling; intended for frozen VAE encode/decode whose parameters
    require no grad. q/k/v: [B, H, S, D].
    """
    chunk_size = chunk_size or _DEFAULT_CHUNK
    if scale is None:
        scale = q.shape[-1] ** -0.5
    return _fast_chunked_attention(q, k, v, chunk_size, scale)
