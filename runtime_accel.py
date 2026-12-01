"""Runtime acceleration patches for Unlimited-SVG (enabled with --fast).

Three changes, all applied by monkeypatching; the model files on disk stay as-is.

1. fast MoE decode: at batch=1 decode the original code walks all 64 experts
   per layer and synchronises the expert-token counts to the CPU. This path
   computes only the selected experts.
2. SDPA attention: the language-model LlamaAttention forward is replaced with
   scaled_dot_product_attention. The memory-efficient backend is available on
   V100 (verified: a 16384x16384 additive mask only added ~30MB peak).
3. AppendCache: K/V buffers are preallocated once and written in place, which
   removes the per-step torch.cat copy of the whole DynamicCache.

Use --fast in infer_svg.py. Compare outputs against the default path before
relying on it: the MoE summation order and SDPA kernels are not guaranteed to
be bitwise identical to the original eager implementation.
"""

from types import MethodType

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


def install_fast_moe(module, variant="loop"):
    original_forward = module.forward

    if variant == "bmm":
        def fast_moe_forward(self, hidden_states, _orig=original_forward):
            if self.training:
                return _orig(hidden_states)
            orig_shape = hidden_states.shape
            identity = hidden_states
            topk_idx, topk_weight, aux_loss = self.gate(hidden_states)
            x = hidden_states.view(-1, hidden_states.shape[-1])
            if x.shape[0] != 1:
                return _orig(hidden_states)
            idx = topk_idx.view(-1)
            k = idx.numel()
            experts = [self.experts[int(i)] for i in idx.tolist()]
            wg = torch.stack([e.gate_proj.weight for e in experts], dim=0)
            wu = torch.stack([e.up_proj.weight for e in experts], dim=0)
            wd = torch.stack([e.down_proj.weight for e in experts], dim=0)
            xi = x.unsqueeze(0).expand(k, 1, x.shape[-1])
            g = torch.bmm(xi, wg.transpose(1, 2))
            u = torch.bmm(xi, wu.transpose(1, 2))
            h = experts[0].act_fn(g) * u
            out = torch.bmm(h, wd.transpose(1, 2))
            y = (out.squeeze(1).type(topk_weight.dtype) * topk_weight.view(-1, 1)).sum(
                dim=0, keepdim=True
            )
            y = y.view(*orig_shape)
            if self.config.n_shared_experts is not None:
                y = y + self.shared_experts(identity)
            return y
    else:
        def fast_moe_forward(self, hidden_states, _orig=original_forward):
            if self.training:
                return _orig(hidden_states)
            orig_shape = hidden_states.shape
            identity = hidden_states
            topk_idx, topk_weight, aux_loss = self.gate(hidden_states)
            x = hidden_states.view(-1, hidden_states.shape[-1])
            if x.shape[0] != 1:
                return _orig(hidden_states)
            outs = [self.experts[int(i)](x) for i in topk_idx.view(-1).tolist()]
            out = torch.cat(outs, dim=0)
            y = (out.type(topk_weight.dtype) * topk_weight.view(-1, 1)).sum(
                dim=0, keepdim=True
            )
            y = y.view(*orig_shape)
            if self.config.n_shared_experts is not None:
                y = y + self.shared_experts(identity)
            return y

    module.forward = MethodType(fast_moe_forward, module)


def install_fast_attention(module):
    original_forward = module.forward

    def fast_attn_forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        if self.training or output_attentions:
            return original_forward(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        bsz, q_len, _ = hidden_states.size()
        q = self.q_proj(hidden_states).view(
            bsz, q_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = self.k_proj(hidden_states).view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(hidden_states).view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        if position_embeddings is not None:
            cos, sin = position_embeddings
        else:
            cos, sin = self.rotary_emb(v, position_ids)
        q, k = apply_rotary_pos_emb(
            q, k, cos.to(dtype=q.dtype), sin.to(dtype=q.dtype), position_ids
        )

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}
            k, v = past_key_value.update(k, v, self.layer_idx, cache_kwargs)

        if q_len == 1:
            attn_output = F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=False
            )
        elif attention_mask is not None:
            attn_output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask.to(dtype=q.dtype), dropout_p=0.0
            )
        else:
            attn_output = F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=True
            )

        if attn_output.numel() != bsz * q_len * self.num_heads * self.head_dim:
            print(
                "[debug] hidden", tuple(hidden_states.shape),
                "q", tuple(q.shape), "k", tuple(k.shape),
                "out", tuple(attn_output.shape),
                "pos", None if position_ids is None else tuple(position_ids.shape),
                "cos", tuple(cos.shape),
                flush=True,
            )
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(
            bsz, q_len, self.num_heads * self.head_dim
        )
        attn_output = self.o_proj(attn_output)
        return attn_output, None, past_key_value

    module.forward = MethodType(fast_attn_forward, module)


class AppendCache(DynamicCache):
    """Preallocated KV cache written in place; same API surface as DynamicCache."""

    def __init__(self, num_layers, num_kv_heads, head_dim, max_len):
        super().__init__()
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_len = max_len
        self._k = None
        self._v = None
        self._len = 0

    def _ensure(self, key_states):
        if self._k is not None:
            return
        bsz = key_states.shape[0]
        self._k = [
            torch.empty(
                bsz, self.num_kv_heads, self.max_len, self.head_dim,
                dtype=key_states.dtype, device=key_states.device,
            )
            for _ in range(self.num_layers)
        ]
        self._v = [torch.empty_like(t) for t in self._k]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        self._ensure(key_states)
        start = self._len
        new = key_states.shape[2]
        end = start + new
        if end > self.max_len:
            raise ValueError("KV cache overflow: %d > %d" % (end, self.max_len))
        self._k[layer_idx][:, :, start:end].copy_(key_states)
        self._v[layer_idx][:, :, start:end].copy_(value_states)
        k = self._k[layer_idx][:, :, :end]
        v = self._v[layer_idx][:, :, :end]
        if layer_idx == self.num_layers - 1:
            self._len = end
        return k, v

    def get_seq_length(self, layer_idx=0):
        return self._len

    @property
    def seen_tokens(self):
        return self._len

    def __len__(self):
        # generate() and prepare_inputs_for_generation use truthiness to decide
        # whether the cache already holds tokens; the parent reads its internal
        # cache list, which this class bypasses, so it must report _len here.
        return self._len

    def get_max_length(self):
        return self.max_len


def enable_fast(model, moe=True, attn=True, moe_variant="loop", max_len=None):
    cfg = model.config
    layers = model.model.layers
    for layer in layers:
        attn_module = getattr(layer, "self_attn", None)
        if attn and attn_module is not None:
            install_fast_attention(attn_module)
        mlp = getattr(layer, "mlp", None)
        if moe and mlp is not None and hasattr(mlp, "experts"):
            install_fast_moe(mlp, variant=moe_variant)

    if not attn:
        return None
    num_heads = int(cfg.num_attention_heads)
    kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    head_dim = int(cfg.hidden_size) // num_heads
    if max_len is None:
        max_len = int(getattr(cfg, "max_position_embeddings", 32768))
    return AppendCache(len(layers), kv_heads, head_dim, max_len)
