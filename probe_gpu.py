"""Probe V100 availability, fp16 support and SDPA backend behaviour."""

import torch
import torch.nn.functional as F


def gb(x):
    return round(x / 1024 ** 3, 2)


print("torch", torch.__version__, flush=True)
print("cuda", torch.version.cuda, "available", torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():
    raise SystemExit(1)
print("device", torch.cuda.get_device_name(0), flush=True)
print("bf16_supported", torch.cuda.is_bf16_supported(), flush=True)

torch.cuda.reset_peak_memory_stats()
q = torch.randn(1, 12, 16384, 64, device="cuda", dtype=torch.float16)
o = F.scaled_dot_product_attention(q, q, q)
torch.cuda.synchronize()
print("sdpa_16384 ok", tuple(o.shape), "peak_GB", gb(torch.cuda.max_memory_allocated()), flush=True)
del q, o
torch.cuda.empty_cache()

try:
    torch.cuda.reset_peak_memory_stats()
    q = torch.randn(1, 12, 16384, 64, device="cuda", dtype=torch.float16)
    mask = torch.zeros(1, 12, 16384, 16384, device="cuda", dtype=torch.float16)
    print("mask allocated GB", gb(torch.cuda.memory_allocated()), flush=True)
    o2 = F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
    torch.cuda.synchronize()
    print("sdpa_16384_masked ok", tuple(o2.shape), "peak_GB", gb(torch.cuda.max_memory_allocated()), flush=True)
except RuntimeError as exc:
    print("sdpa_16384_masked FAILED:", str(exc)[:300], flush=True)
