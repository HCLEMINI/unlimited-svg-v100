"""CUDA-graph decode for Unlimited-SVG on V100 (enabled with --graph).

A decode step is ~15.6 ms of eager work that is almost entirely kernel-launch
overhead (each individual op is 0.5-1.7 ms). Capturing the step as a CUDA graph
and replaying it drops to ~8.7 ms with bit-identical output (verified on V100,
fp16, SDPA memory-efficient backend + sync-free MoE).

Constraints handled here:

- the graph bakes in the KV cache length, so the cache is bucketed: the
  attention reads a fixed-size slice of size BUCKET and the slice only grows
  at bucket boundaries. Within a bucket, positions beyond the current length
  are masked to -inf, so they do not contribute.
- no CPU sync inside the captured region: expert selection stays on the GPU
  (pre-stacked expert weights gathered by index), the next token is sampled on
  the GPU and fed back through a static input tensor.

Needs --fast (SDPA attention + AppendCache) for the attention path.
"""

import math
import re

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

BUCKET = 256

# attributes whose numbers place or size shapes; numbers elsewhere (colours,
# gradient direction, opacities, stroke widths) are style and stay sampled
GEOMETRY_ATTRS = {'d', 'points', 'cx', 'cy', 'r', 'rx', 'ry', 'x', 'y',
                  'width', 'height', 'viewBox', 'transform', 'dx', 'dy'}
# attributes that name things: sampled freely they invent groups the image does
# not have (panel-1, speech-bubbles-and-captions)
NAME_ATTRS = {'id', 'href'}


class _AttrTracker:
    """Follows the text since the last '<' to tell which attribute is being written."""

    def __init__(self):
        self.text = ''

    def feed(self, piece):
        self.text += piece
        i = self.text.rfind('<')
        if i >= 0:
            self.text = self.text[i:]

    def mode(self):
        """'geometry', 'name' or None for the attribute currently being written."""
        t = self.text
        i = t.rfind('="')
        if i < 0 or '"' in t[i + 2:]:
            return None
        m = re.search(r'([A-Za-z][A-Za-z-]*)$', t[:i])
        if m is None:
            return None
        name = m.group(1)
        if name in GEOMETRY_ATTRS:
            return 'geometry'
        return 'name' if name in NAME_ATTRS else None


class GraphDecoder:
    def __init__(self, model, eos_token_id, tokenizer=None):
        self.model = model
        self.layers = model.model.layers
        self.lm_head = model.lm_head
        self.embed = model.model.embed_tokens
        self.eos = int(eos_token_id)
        self.stacks = {}
        for li, layer in enumerate(self.layers):
            m = layer.mlp
            if hasattr(m, 'experts'):
                self.stacks[li] = (
                    torch.stack([e.gate_proj.weight for e in m.experts], dim=0).contiguous(),
                    torch.stack([e.up_proj.weight for e in m.experts], dim=0).contiguous(),
                    torch.stack([e.down_proj.weight for e in m.experts], dim=0).contiguous(),
                )
        self.graph = None
        self.bucket_len = None
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        # token pieces and the numeric subset, for geometry-aware sampling
        self.pieces = None
        self.is_number = None
        if tokenizer is not None:
            # lm_head is padded to a multiple of 64 beyond the tokenizer; those
            # trailing ids never decode and are marked non-numeric
            n_tok = len(tokenizer)
            n_out = int(self.lm_head.out_features)
            self.pieces = [tokenizer.convert_ids_to_tokens(i) or '' for i in range(n_tok)]
            self.pieces += [''] * (n_out - n_tok)
            self.is_number = torch.tensor(
                [bool(p) and re.match(r'^-?\d', p) is not None for p in self.pieces],
                dtype=torch.bool, device=self.device)
        nl = len(self.layers)
        cfg = model.config
        kv_heads = int(cfg.num_key_value_heads)
        head_dim = int(cfg.hidden_size) // int(cfg.num_attention_heads)
        self.nl, self.kv_heads, self.head_dim = nl, kv_heads, head_dim
        self.max_len = int(cfg.max_position_embeddings)
        self.K = [torch.zeros(1, kv_heads, self.max_len, head_dim, device=self.device, dtype=self.dtype)
                  for _ in range(nl)]
        self.V = [torch.zeros_like(k) for k in self.K]
        self.static_token = torch.zeros(1, 1, device=self.device, dtype=torch.long)
        self.static_pos = torch.zeros(1, 1, device=self.device, dtype=torch.long)
        self.static_pos_idx = 0
        self.static_len = 0
        self.static_mask = torch.zeros(1, 1, 1, BUCKET, device=self.device, dtype=self.dtype)
        self.bucket_len = 0

    # ---- prefill: normal eager path with SDPA attention, fills the cache ----
    def prefill(self, input_ids, images=None, images_seq_mask=None, images_spatial_crop=None):
        model = self.model
        with torch.inference_mode():
            with torch.autocast('cuda', dtype=self.dtype):
                # run through the model so vision tokens get embedded properly
                cache = _PrefillCache(self)
                out = model(
                    input_ids=input_ids,
                    past_key_values=cache,
                    use_cache=True,
                    images=images,
                    images_seq_mask=images_seq_mask,
                    images_spatial_crop=images_spatial_crop,
                    return_dict=True,
                )
                logits = out.logits[:, -1, :]
                next_token = logits.argmax(dim=-1)
        return next_token

    def _moe(self, m, li, x):
        topk_idx, topk_weight, _ = m.gate(x)
        idx = topk_idx.view(-1)
        k = idx.numel()
        WG, WU, WD = self.stacks[li]
        wg, wu, wd = WG[idx], WU[idx], WD[idx]
        xi = x.view(1, -1, x.shape[-1]).expand(k, 1, x.shape[-1])
        g = torch.bmm(xi, wg.transpose(1, 2))
        u = torch.bmm(xi, wu.transpose(1, 2))
        h = F.silu(g) * u
        out = torch.bmm(h, wd.transpose(1, 2))
        y = (out.squeeze(1).type(topk_weight.dtype) * topk_weight.view(-1, 1)).sum(dim=0, keepdim=True)
        return y + m.shared_experts(x)

    def _step(self):
        x = self.embed(self.static_token)
        for li, layer in enumerate(self.layers):
            r = x
            y = layer.input_layernorm(x)
            q = layer.self_attn.q_proj(y).view(1, 1, layer.self_attn.num_heads, -1).transpose(1, 2)
            k = layer.self_attn.k_proj(y).view(1, 1, layer.self_attn.num_key_value_heads, -1).transpose(1, 2)
            v = layer.self_attn.v_proj(y).view(1, 1, layer.self_attn.num_key_value_heads, -1).transpose(1, 2)
            cos, sin = layer.self_attn.rotary_emb(v, self.static_pos)
            from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
            q, k = apply_rotary_pos_emb(q, k, cos.to(q.dtype), sin.to(q.dtype), self.static_pos)
            # write K/V at the current position via a tensor index so the
            # position can change between graph replays
            self.K[li].index_copy_(2, self.static_pos.view(-1), k)
            self.V[li].index_copy_(2, self.static_pos.view(-1), v)
            ks = self.K[li][:, :, :self.bucket_len]
            vs = self.V[li][:, :, :self.bucket_len]
            a = F.scaled_dot_product_attention(q, ks, vs, attn_mask=self.static_mask)
            a = a.transpose(1, 2).reshape(1, 1, -1)
            x = r + layer.self_attn.o_proj(a)
            r = x
            z = layer.post_attention_layernorm(x)
            if li in self.stacks:
                x = r + self._moe(layer.mlp, li, z)
            else:
                x = r + layer.mlp(z)
        # final RMSNorm after the last decoder layer (DeepseekV2Model.norm)
        x = self.model.model.norm(x)
        return self.lm_head(x)

    def _capture(self, bucket_len):
        self.bucket_len = bucket_len
        self.static_mask = torch.zeros(1, 1, 1, bucket_len, device=self.device, dtype=self.dtype)
        # Warm-up and capture each run _step once, which writes K/V at
        # static_pos_idx. Park that write in a scratch slot at the very end of
        # the cache so the real context is never touched.
        self.static_pos.fill_(self.max_len - 1)
        # warm up on a side stream under autocast so every op records fp16
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.autocast('cuda', dtype=self.dtype):
            for _ in range(2):
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.autocast('cuda', dtype=self.dtype):
            self.static_logits = self._step()
        torch.cuda.synchronize()
        self.graph = g

    @torch.inference_mode()
    def decode(self, first_token, max_new_tokens, temperature=0.0, on_token=None, seed=None,
               geo_temperature=None, min_p=0.0):
        """Generate up to max_new_tokens starting from first_token. Returns token list.

        geo_temperature: when set (and a tokenizer was given), numeric tokens inside
        geometry attributes and every token inside id=/href= are drawn at this
        temperature while everything else uses `temperature`. For geometry the
        numeric/other decision itself is still sampled at `temperature`, so how
        many strokes get drawn stays a sampled choice; only their coordinates
        become precise. min_p keeps tokens with probability at least min_p times
        the top one."""
        gen = torch.Generator(device=self.device)
        if seed is not None:
            gen.manual_seed(seed)
        self.static_token.fill_(int(first_token))
        produced = []
        ctx_len = self.static_len
        # bucket boundaries relative to the prefill length
        bucket_len = ((ctx_len // BUCKET) + 1) * BUCKET
        self._capture(bucket_len)
        geo = geo_temperature is not None and self.is_number is not None
        tracker = _AttrTracker() if geo else None
        with torch.autocast('cuda', dtype=self.dtype):
            for step in range(max_new_tokens):
                self.static_pos.fill_(ctx_len)
                self.static_mask[..., :ctx_len + 1].fill_(0)
                self.static_mask[..., ctx_len + 1:].fill_(float('-inf'))
                self.graph.replay()
                ctx_len += 1
                logits = self.static_logits[0, -1].float()
                if temperature > 0:
                    z = logits / temperature
                    if min_p > 0:
                        z = z.masked_fill(z < z.max() + math.log(min_p), float('-inf'))
                    nxt = torch.multinomial(F.softmax(z, dim=-1), 1, generator=gen)
                    mode = tracker.mode() if tracker is not None else None
                    if mode is not None and (mode == 'name' or self.is_number[nxt]):
                        # a number inside d=/cx=/x=... , or any token inside id="...":
                        # redraw it at the lower temperature, restricted to numbers
                        # for geometry
                        base = logits if mode == 'name' else logits.masked_fill(
                            ~self.is_number, float('-inf'))
                        if geo_temperature <= 0:
                            nxt = base.argmax()
                        else:
                            zg = base / geo_temperature
                            if min_p > 0:
                                zg = zg.masked_fill(zg < zg.max() + math.log(min_p), float('-inf'))
                            nxt = torch.multinomial(F.softmax(zg, dim=-1), 1, generator=gen)
                else:
                    nxt = logits.argmax()
                self.static_token.copy_(nxt.view(1, 1))
                tid = int(nxt)
                produced.append(tid)
                if on_token is not None:
                    on_token(tid)
                if tracker is not None:
                    tracker.feed(self.pieces[tid])
                if tid == self.eos:
                    break
                if ctx_len >= bucket_len and ctx_len < self.max_len - 1:
                    bucket_len = min(bucket_len + BUCKET, self.max_len)
                    self._capture(bucket_len)
        self.static_len = ctx_len
        return produced


class _PrefillCache(Cache):
    """Cache view that writes into the GraphDecoder's K/V buffers during prefill."""

    def __init__(self, decoder):
        super().__init__()
        self.d = decoder
        self.len = 0
        self.layer_seen = [False] * decoder.nl

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        new = key_states.shape[2]
        # during prefill every layer writes at the same offset; the length is
        # the prompt length, not the sum over layers
        start = self.len if self.layer_seen[layer_idx] else 0
        self.layer_seen[layer_idx] = True
        self.d.K[layer_idx][:, :, start:start + new].copy_(key_states)
        self.d.V[layer_idx][:, :, start:start + new].copy_(value_states)
        self.len = start + new
        self.d.static_len = self.len
        return self.d.K[layer_idx][:, :, :start + new], self.d.V[layer_idx][:, :, :start + new]

    def get_seq_length(self, layer_idx=0):
        return self.len

    def get_max_cache_shape(self):
        return self.d.max_len

    def get_max_length(self):
        return self.d.max_len

    def __len__(self):
        return self.len
