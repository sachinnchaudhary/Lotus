"""The Lotus trainer's kernels (kernels/*.cu), compiled once on first import,
wrapped as autograd functions."""
import os

import torch
from torch.utils.cpp_extension import load

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
_SOURCES = ["bindings.cpp", "rmsnorm.cu", "swiglu.cu", "logprob.cu", "qk_rope.cu", "lora.cu"]
_ext = load(name="lotus_kernels", sources=[os.path.join(_DIR, s) for s in _SOURCES],
            extra_cuda_cflags=["-O3", "-std=c++20"], extra_ldflags=["-lcublas"], verbose=False)


class RMSNorm(torch.autograd.Function):
    """y = w * bf16(x / rms(x)) over the last dim; the weight is frozen."""

    @staticmethod
    def forward(ctx, x, weight, eps):
        assert not weight.requires_grad, "RMSNorm kernel: the weight must be frozen (LoRA)"
        x = x.contiguous()
        y, rstd = _ext.rmsnorm_fwd(x, weight, eps)
        ctx.save_for_backward(x, weight, rstd)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, rstd = ctx.saved_tensors
        return _ext.rmsnorm_bwd(dy.contiguous(), x, weight, rstd), None, None


def rms_norm(x, weight, eps=1e-6):
    return RMSNorm.apply(x, weight, eps)


class SwiGLU(torch.autograd.Function):
    """h = bf16(silu(g)) * u (Qwen3 MLP); backward needs only g and u."""

    @staticmethod
    def forward(ctx, g, u):
        g, u = g.contiguous(), u.contiguous()
        ctx.save_for_backward(g, u)
        return _ext.swiglu_fwd(g, u)

    @staticmethod
    def backward(ctx, dh):
        g, u = ctx.saved_tensors
        dg, du = _ext.swiglu_bwd(dh.contiguous(), g, u)
        return dg, du


def swiglu(g, u):
    return SwiGLU.apply(g, u)


class TokenLogprob(torch.autograd.Function):
    """log softmax(h @ W^T / T)[target] per row, without the [n, V] logits;
    the lm_head weight W is frozen (gradient for h only)."""

    @staticmethod
    def forward(ctx, h, weight, targets, temperature, chunk):
        assert not weight.requires_grad, "TokenLogprob: the lm_head weight must be frozen"
        h = h.to(torch.bfloat16).contiguous()
        targets = targets.to(torch.int64).contiguous()
        logp, lse = _ext.logprob_fwd(h, weight, targets, 1.0 / temperature, chunk)
        ctx.save_for_backward(h, weight, targets, lse)
        ctx.inv_t, ctx.chunk = 1.0 / temperature, chunk
        return logp

    @staticmethod
    def backward(ctx, dlogp):
        h, weight, targets, lse = ctx.saved_tensors
        dh = _ext.logprob_bwd(dlogp.float().contiguous(), h, weight, targets, lse, ctx.inv_t, ctx.chunk)
        return dh, None, None, None, None


def token_logprobs(h, weight, targets, temperature=1.0, chunk=0):
    """h [n, d] (the final hidden states at the scored positions), weight
    [V, d] (lm_head), targets [n] -> fp32 log-probs [n]. chunk: vocab columns
    per pass (0 = auto: 512 MB of fp32 logits)."""
    return TokenLogprob.apply(h, weight, targets, temperature, chunk)


def rope_tables(positions, inv_freq, dtype=torch.bfloat16):
    """cos / sin [tokens, head_dim / 2] for each token's position, exactly as
    HF's Qwen3RotaryEmbedding computes them (fp32 position * inv_freq, cos /
    sin, then cast): pass the model's own rotary_emb.inv_freq. Computed once
    per forward, shared by every layer."""
    freqs = positions.float()[:, None] * inv_freq.float()[None, :]
    return freqs.cos().to(dtype).contiguous(), freqs.sin().to(dtype).contiguous()


class QKNormRope(torch.autograd.Function):
    """y = RoPE(RMSNorm(x)) per head-row (head_dim 128); x [tokens, heads,
    128]; the norm weight is frozen."""

    @staticmethod
    def forward(ctx, x, weight, cos_t, sin_t, eps):
        assert not weight.requires_grad, "QKNormRope: the norm weight must be frozen (LoRA)"
        x = x.contiguous()
        y, rstd = _ext.qk_rope_fwd(x, weight, cos_t, sin_t, eps)
        ctx.save_for_backward(x, weight, cos_t, sin_t, rstd)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, cos_t, sin_t, rstd = ctx.saved_tensors
        dx = torch.empty_like(x)
        _ext.qk_rope_bwd(dy.contiguous(), x, weight, cos_t, sin_t, rstd, dx)
        return dx, None, None, None, None


def qk_norm_rope(x, weight, cos_t, sin_t, eps=1e-6):
    return QKNormRope.apply(x, weight, cos_t, sin_t, eps)


class LoRAGroup(torch.autograd.Function):
    """Projections sharing one input, fused: y[:, slice_i] = x W_i^T + s (x A_i^T) B_i^T.
    weight: the frozen base weights stacked [Out, in] (bf16); a32 / b32: the
    adapters' fp32 masters (they get the gradients); a16 / b16: their bf16
    copies for compute (refreshed after every optimizer step)."""

    @staticmethod
    def forward(ctx, x, weight, scale, a32, a16, *bs):
        m = len(bs) // 2
        b16 = bs[m:]
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).to(torch.bfloat16).contiguous()
        y, xa = _ext.lora_fwd(x2, weight, a16, list(b16), scale)
        ctx.save_for_backward(x2, weight, a16, xa, *b16)
        ctx.scale, ctx.m, ctx.shape = scale, m, shape
        return y.view(*shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        x2, weight, a16, xa, *b16 = ctx.saved_tensors
        dy2 = dy.reshape(-1, dy.shape[-1]).to(torch.bfloat16).contiguous()
        dx, da, *dbs = _ext.lora_bwd(dy2, x2, weight, a16, list(b16), xa, ctx.scale)
        return (dx.view(ctx.shape), None, None, da, None, *dbs, *([None] * ctx.m))


def lora_group(x, weight, scale, a32, a16, b32s, b16s):
    """x [..., in] -> [..., Out]; b32s / b16s: one per member, in W's row order."""
    return LoRAGroup.apply(x, weight, scale, a32, a16, *b32s, *b16s)


class SwiGLUFused(torch.autograd.Function):
    """h = bf16(silu(gate)) * up on the fused gate|up projection output
    gu [N, 2I]; the gradient comes back in the same layout (no slice copies)."""

    @staticmethod
    def forward(ctx, gu):
        ctx.save_for_backward(gu)
        return _ext.swiglu_gu_fwd(gu)

    @staticmethod
    def backward(ctx, dh):
        (gu,) = ctx.saved_tensors
        return _ext.swiglu_gu_bwd(dh.contiguous(), gu)


def swiglu_fused(gu):
    return SwiGLUFused.apply(gu)


class QKVNormRope(torch.autograd.Function):
    """Attention prologue on the fused q|k|v projection output qkv [N, (Hq +
    2 Hkv) * 128]: q = RoPE(qnorm(q)), k = RoPE(knorm(k)) read straight from
    qkv's columns (token-strided); v is returned as a view. The backward writes
    dq, dk and dv into one dqkv buffer -- what the fused LoRA backward wants."""

    @staticmethod
    def forward(ctx, qkv, q_w, k_w, cos_t, sin_t, hq, hkv, eps):
        n, hd = qkv.shape[0], 128
        qc, kc = hq * hd, hkv * hd
        q, rq = _ext.qk_rope_fwd(qkv[:, :qc].view(n, hq, hd), q_w, cos_t, sin_t, eps)
        k, rk = _ext.qk_rope_fwd(qkv[:, qc:qc + kc].view(n, hkv, hd), k_w, cos_t, sin_t, eps)
        v = qkv[:, qc + kc:].view(n, hkv, hd)
        ctx.save_for_backward(qkv, q_w, k_w, cos_t, sin_t, rq, rk)
        ctx.dims = (hq, hkv)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        qkv, q_w, k_w, cos_t, sin_t, rq, rk = ctx.saved_tensors
        hq, hkv = ctx.dims
        n, hd = qkv.shape[0], 128
        qc, kc = hq * hd, hkv * hd
        dqkv = torch.empty_like(qkv)
        for d, w, r, lo, h in ((dq, q_w, rq, 0, hq), (dk, k_w, rk, qc, hkv)):
            out = dqkv[:, lo:lo + h * hd].view(n, h, hd)
            if d is None:
                out.zero_()
            else:
                _ext.qk_rope_bwd(d.contiguous(), qkv[:, lo:lo + h * hd].view(n, h, hd), w, cos_t, sin_t, r, out)
        if dv is None:
            dqkv[:, qc + kc:].zero_()
        else:
            dqkv[:, qc + kc:].view(n, hkv, hd).copy_(dv)
        return dqkv, None, None, None, None, None, None, None


def qkv_norm_rope(qkv, q_w, k_w, cos_t, sin_t, hq, hkv, eps=1e-6):
    return QKVNormRope.apply(qkv, q_w, k_w, cos_t, sin_t, hq, hkv, eps)

