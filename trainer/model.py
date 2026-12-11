"""FastQwen3: the trainer's Qwen3 forward on Lotus's own kernels, for LoRA.

The same function as the baseline (HF Qwen3 + PEFT LoRA on every projection,
bf16 compute, fp32 adapter masters), reorganized for speed:

  - packed varlen batches: a step's trajectories go through as one token
    stream [N] (positions restart per sequence), attention per sequence
    (causal SDPA, GQA), every other op over all N tokens at once;
  - fused LoRA groups: q|k|v and gate|up share one input, so their base
    weights are stacked and run as one GEMM, their A's as one more
    (kernels/lora.cu); o and down are groups of one;
  - fused prologue / epilogue kernels: RMSNorm, q/k-norm + RoPE read straight
    from the q|k|v output, SwiGLU on the gate|up output, lm_head + log-softmax
    + gather chunked over the vocab (no [N, 152K] logits), only at scored
    positions;
  - selective checkpointing: layer inputs are kept, everything else is
    recomputed in backward, except the attention outputs of as many layers as
    --save-attn-gib allows (attention is the one op whose recompute grows
    with sequence length squared).

The adapters keep PEFT's initialization (built from the PEFT model itself);
q|k|v's three A's become one [3r, in] parameter, which AdamW updates exactly
as it would the three (elementwise).
"""
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from ops import lora_group, qkv_norm_rope, rms_norm, rope_tables, swiglu_fused, token_logprobs

HEAD_DIM = 128

_SDPA_OPS = {
    getattr(torch.ops.aten, n).default
    for n in ("_scaled_dot_product_flash_attention", "_scaled_dot_product_efficient_attention",
              "_scaled_dot_product_cudnn_attention")
    if hasattr(torch.ops.aten, n)
}


def _save_attention(ctx, op, *args, **kwargs):
    return CheckpointPolicy.MUST_SAVE if op in _SDPA_OPS else CheckpointPolicy.PREFER_RECOMPUTE


class LoRAProj:
    """One fused group: frozen stacked base weight W [Out, in] (bf16), A
    [members * r, in] (fp32 master + bf16 copy), each member's B [out_i, r]
    (fp32 master, PEFT's own parameter, + bf16 copy)."""

    def __init__(self, layers, scale):
        r = layers[0].lora_A["default"].weight.shape[0]
        self.names = [None] * len(layers)  # checkpoint tensor names, set by FastQwen3
        self.rows = [m.base_layer.weight.shape[0] for m in layers]
        self.r, self.scale = r, scale
        with torch.no_grad():
            self.w = torch.cat([m.base_layer.weight.to(torch.bfloat16) for m in layers]).contiguous()
            a = torch.cat([m.lora_A["default"].weight.float() for m in layers]).contiguous()
        self.a = torch.nn.Parameter(a)
        self.bs = [m.lora_B["default"].weight for m in layers]
        for b in self.bs:
            assert b.dtype == torch.float32 and b.requires_grad
        for m in layers:  # free the per-module copies as we go
            m.base_layer.weight = None
        self.refresh()

    @torch.no_grad()
    def refresh(self):
        """bf16 compute copies of the masters (after every optimizer step)."""
        self.a16 = self.a.detach().to(torch.bfloat16)
        self.b16 = [b.detach().to(torch.bfloat16) for b in self.bs]

    def params(self):
        return [self.a, *self.bs]

    def __call__(self, x):
        return lora_group(x, self.w, self.scale, self.a, self.a16, self.bs, self.b16)

    def members(self):
        """(name, W_i view, B_i, A_i view) per member, for the publish merge."""
        out, row = [], 0
        for i, n in enumerate(self.rows):
            out.append((self.names[i], self.w[row:row + n], self.bs[i], self.a[i * self.r:(i + 1) * self.r]))
            row += n
        return out


class FastQwen3:
    def __init__(self, peft_model, save_attn_gib=4.0, max_pack_tokens=65536):
        cfg = peft_model.config
        self.hq, self.hkv = cfg.num_attention_heads, cfg.num_key_value_heads
        assert cfg.head_dim == HEAD_DIM, "kernels are specialized for head_dim 128"
        self.eps = cfg.rms_norm_eps
        self.save_attn_bytes = int(save_attn_gib * 2**30)
        self.max_pack_tokens = max_pack_tokens
        inner = peft_model.model
        self.inv_freq = inner.rotary_emb.inv_freq.detach().float()
        self.embed = inner.embed_tokens.weight.detach()
        self.norm = inner.norm.weight.detach()
        lm = peft_model.lm_head.weight.detach()
        self.lm_head = lm  # tied to embed for Qwen3-4B: the same storage
        self.frozen = {"model.embed_tokens.weight": self.embed, "model.norm.weight": self.norm}
        if lm.data_ptr() != self.embed.data_ptr():
            self.frozen["lm_head.weight"] = lm
        self.layers = []
        for i, blk in enumerate(inner.layers):
            at, mlp = blk.self_attn, blk.mlp
            scale = at.q_proj.scaling["default"]
            for m in (at.k_proj, at.v_proj, at.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj):
                assert m.scaling["default"] == scale
            p = f"model.layers.{i}."
            L = {
                "ln1": blk.input_layernorm.weight.detach(), "ln2": blk.post_attention_layernorm.weight.detach(),
                "qn": at.q_norm.weight.detach(), "kn": at.k_norm.weight.detach(),
                "qkv": LoRAProj([at.q_proj, at.k_proj, at.v_proj], scale),
                "o": LoRAProj([at.o_proj], scale),
                "gu": LoRAProj([mlp.gate_proj, mlp.up_proj], scale),
                "down": LoRAProj([mlp.down_proj], scale),
            }
            L["qkv"].names = [p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"]
            L["o"].names = [p + "self_attn.o_proj.weight"]
            L["gu"].names = [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"]
            L["down"].names = [p + "mlp.down_proj.weight"]
            for k, n in (("ln1", "input_layernorm"), ("ln2", "post_attention_layernorm"),
                         ("qn", "self_attn.q_norm"), ("kn", "self_attn.k_norm")):
                self.frozen[p + n + ".weight"] = L[k]
            self.layers.append(L)
        torch.cuda.empty_cache()

    # ---- parameters ----
    def projs(self):
        return [L[k] for L in self.layers for k in ("qkv", "o", "gu", "down")]

    def parameters(self):
        return [q for pr in self.projs() for q in pr.params()]

    def refresh(self):
        for pr in self.projs():
            pr.refresh()

    # ---- forward ----
    def _attention(self, q, k, v, spans):
        outs = []
        for s, e in spans:
            # [1, heads, L, 128] views of the packed [N, heads, 128] (no copies)
            o = F.scaled_dot_product_attention(q[s:e].transpose(0, 1)[None], k[s:e].transpose(0, 1)[None],
                                               v[s:e].transpose(0, 1)[None], is_causal=True,
                                               scale=HEAD_DIM ** -0.5, enable_gqa=True)
            outs.append(o[0].transpose(0, 1))
        return torch.cat(outs).reshape(q.shape[0], self.hq * HEAD_DIM)

    def _layer(self, x, L, cos_t, sin_t, spans):
        h = rms_norm(x, L["ln1"], self.eps)
        q, k, v = qkv_norm_rope(L["qkv"](h), L["qn"], L["kn"], cos_t, sin_t, self.hq, self.hkv, self.eps)
        x = x + L["o"](self._attention(q, k, v, spans))
        h = rms_norm(x, L["ln2"], self.eps)
        return x + L["down"](swiglu_fused(L["gu"](h)))

    def logprobs(self, ids, positions, spans, score_idx, targets, temperature):
        """ids / positions [N] (sequences packed, positions restarting at 0),
        spans [(start, end)] per sequence, score_idx [M] packed indices whose
        next token is scored, targets [M] -> fp32 log-probs [M]."""
        n = ids.shape[0]
        x = F.embedding(ids, self.embed)
        cos_t, sin_t = rope_tables(positions, self.inv_freq)
        # attention outputs (bf16 [N, Hq*128] + fp32 lse [Hq, N]) kept for as
        # many layers as the budget allows, recomputed for the rest
        per_layer = n * self.hq * (HEAD_DIM * 2 + 4)
        keep = min(len(self.layers), self.save_attn_bytes // max(per_layer, 1))
        for i, L in enumerate(self.layers):
            ctx = partial(create_selective_checkpoint_contexts, _save_attention) if i < keep else None
            kw = {"context_fn": ctx} if ctx else {}
            x = checkpoint(self._layer, x, L, cos_t, sin_t, spans, use_reentrant=False, **kw)
        h = rms_norm(x[score_idx].contiguous(), self.norm, self.eps)  # per-row: only the scored rows
        return token_logprobs(h, self.lm_head, targets, temperature)

    def packs(self, seqs):
        """Split [(length, item)] into packs of at most max_pack_tokens tokens
        (a longer sequence goes alone), in order."""
        out, cur, used = [], [], 0
        for n, item in seqs:
            if cur and used + n > self.max_pack_tokens:
                out.append(cur)
                cur, used = [], 0
            cur.append(item)
            used += n
        if cur:
            out.append(cur)
        return out

    # ---- publish: the merged weights, straight into the publish buffer ----
    def publish_plan(self):
        """frozen: {checkpoint name: tensor} (copied once); lora: [(name, W_i,
        B_i, A_i, scale)] merged on every publish."""
        lora = [(n, w, b, a, pr.scale) for pr in self.projs() for n, w, b, a in pr.members()]
        return self.frozen, lora
