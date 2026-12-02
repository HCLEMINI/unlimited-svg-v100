# Unlimited-SVG on Windows 11 + Tesla V100 16GB

[中文说明](README.md)

Run [baidu/Unlimited-SVG](https://github.com/baidu/Unlimited-SVG) (an image-to-SVG
multimodal model built on DeepSeek-OCR) on **Windows 11** with a **Tesla V100 16GB**,
neither of which the official release supports, and decode **2.1× faster** than
the stock Transformers path.

The official requirements are x86-64 Linux with a BF16-capable NVIDIA GPU.
This repo is the set of fixes and acceleration patches that make it work anyway.

![Original (left) vs. generated SVG (right)](docs/maid_compare.png)

*Two illustrations, original on the left and SVG generated with `--graph` on the
right. Both sides are 2048×2048 squares: a non-square original is padded with the
same grey as at inference time, so proportions match and neither side is
stretched. Top: 17,411 tokens in 312 s (56 tok/s), 42,700 characters of SVG.
Bottom: 12,515 tokens in 195 s (64 tok/s), 29,500 characters. Greedy decoding, no
temperature. Line art, hair highlights, lace frills and the apron whale are
reproduced; the gold embroidery on the skirt hem and the apron print on the top
image are simplified away.*

## What's here

| File | Purpose |
|---|---|
| `convert_fp16_shards.py` | BF16 → FP16 sharded checkpoint with safetensors metadata |
| `patch_model.py` | Patch the remote model code's hard-coded `bfloat16` → `float16` |
| `infer_svg.py` | Inference entry point (CLI, live before/after preview) |
| `runtime_accel.py` | `--fast`: SDPA attention, in-place KV cache, sync-free MoE |
| `graph_decode.py` | `--graph`: CUDA-graph decode loop with a bucketed KV cache; coordinates and group names stay greedy when sampling |
| `preview_server.py` | Local browser page: side-by-side or slider comparison |
| `probe_gpu.py` | Check SDPA backend behaviour on your GPU before trusting it |
| `download_wheel.ps1` | Chunked parallel fetcher for the 2.4 GB CUDA torch wheel |
| `show_result.py` | Re-open the comparison page for a finished run |

`examples/` holds a synthetic smoke-test image and two cartoon illustrations
(`maid_chibi_v.jpg`, `maid_chibi.jpg`) with their SVG outputs and renders.
`docs/` holds the comparison image and screenshots of the preview page.

## Why the stock path fails on V100

1. **No native BF16.** V100 is Volta (sm_70); BF16 compute needs sm_80. The
   checkpoint is BF16 and the remote code casts inputs with `torch.bfloat16` in
   five places that run during inference. Everything is converted to FP16.
2. **Checkpoint has no safetensors metadata.** The single 6.7 GB file lacks a
   `__metadata__` block, so `transformers==4.46.3` refuses to load it shard by
   shard. The official script's fallback reads the whole state_dict into host
   RAM (~13 GB peak). `convert_fp16_shards.py` streams tensor by tensor into
   four ~1.6 GB shards with `{"format": "pt"}` and writes an index file, so the
   low-memory loader path works.
3. **FlashAttention is not the blocker.** The official Transformers example
   already uses eager attention; `flash-attn` is an optional import. Nothing to
   do here, but worth saying because the internet says otherwise.
4. **torch ≥ 2.11 drops Volta.** Stay on `torch==2.6.0` with the `cu124` build.
   `torch.cuda.is_bf16_supported()` returns `True` on V100 — that is PyTorch's
   emulation flag, not real BF16 hardware. Do not switch back to bf16.

## Setup

```powershell
# 1. Python 3.12 environment
uv venv .venv --python 3.12

# 2. torch 2.6.0 + cu124 (the cu124 wheel is 2.4 GB; from mainland China a single
#    connection to download.pytorch.org is ~1.8 MB/s, so use the chunked fetcher)
pwsh -File download_wheel.ps1 -OutFile torch-2.6.0+cu124-cp312-cp312-win_amd64.whl
curl.exe -L -o torchvision-0.21.0+cu124-cp312-cp312-win_amd64.whl `
  https://download.pytorch.org/whl/cu124/torchvision-0.21.0%2Bcu124-cp312-cp312-win_amd64.whl
uv pip install --python .venv\Scripts\python.exe torch-2.6.0+cu124-cp312-cp312-win_amd64.whl torchvision-0.21.0+cu124-cp312-cp312-win_amd64.whl

# 3. the rest, exactly as the official README pins them
uv pip install --python .venv\Scripts\python.exe transformers==4.46.3 tokenizers==0.20.3 `
  safetensors==0.8.0 pillow==13.0.0 einops==0.8.2 addict==2.4.0 easydict==1.14 `
  accelerate==1.16.0 requests==2.34.2 huggingface_hub==0.36.0

# 4. download the checkpoint from Hugging Face or ModelScope:
#    model-00001-of-000001.safetensors  (6,672,547,088 bytes,
#    sha256 50b172bc0f6537cb5c941f3fd0e449e0a96758f2dafde79d42799c648f818cdc)
#    plus config.json, configuration*.py, conversation.py, deepencoder.py,
#    modeling_*.py, processor_config.json, special_tokens_map.json,
#    tokenizer.json, tokenizer_config.json

# 5. convert and patch into one model directory
python convert_fp16_shards.py --raw <raw>/model-00001-of-000001.safetensors --out models/Unlimited-SVG-fp16
python patch_model.py --raw <raw> --out models/Unlimited-SVG-fp16

# 6. sanity-check the GPU
python probe_gpu.py
```

Set `UNLIMITED_SVG_MODEL_DIR` to the model directory, or pass `--model-dir` each time.
To make it a persistent user-level variable in PowerShell (new terminals pick it
up automatically):

```powershell
[Environment]::SetEnvironmentVariable('UNLIMITED_SVG_MODEL_DIR', 'D:\models\Unlimited-SVG-fp16', 'User')
```

## Run

```powershell
.\run_svg.bat image.png --graph                      # diagrams, CAD, line art: greedy, recommended
.\run_svg.bat image.png --graph --temperature 0.6    # illustrations, photos: sampled, more detail; try a few seeds
.\run_svg.bat image.png --graph --temperature 0.6 --seed 3    # reproduce one run
.\run_svg.bat image.png --fast                       # CUDA graph off
.\run_svg.bat image.png                              # stock path, for A/B comparison
```

A browser tab opens at `http://127.0.0.1:8765/` showing the original on the left
and the SVG being drawn on the right. Toggle to slider mode to drag a divider
across both. The terminal prints a progress line every 50 tokens.

Temperature guidance from the official README still applies: keep it at 0 for
diagrams and CAD, use 0.5–0.8 for photos. Greedy decoding on a cluttered photo
can fall into a repetition loop and burn the 30,000-token budget. A sampled run
depends on its random seed: each run picks one at random and prints it, so the
same image gives different results from run to run; pass the printed `--seed`
value to reproduce one. Why a higher temperature adds detail but tends to leave
the picture incomplete, and what the `--graph` path does about it, is in the
Sampling section below.

## Speed

Measured on a Tesla V100-SXM2-16GB, Windows 11, torch 2.6.0+cu124, FP16.

| Mode | 351-token synthetic image | 12k–18k-token illustrations / photos |
|---|---|---|
| stock `infer_hf.py` path | 31.9 tok/s | ~28 tok/s |
| `--fast` | 52.1 tok/s | — |
| `--graph` | 67.7 tok/s | 54–64 tok/s |

Prefill (vision encoder + prompt) is a fixed ~22 s and is not accelerated.

Throughput falls as the context grows (78 tok/s at 5k tokens → 58 at 15k) because
each decode step reads a longer KV cache. This is expected.

### What `--fast` does

Profiling one decode step showed the individual ops are all cheap (attention
0.7–1.7 ms, MoE 0.6–0.7 ms, lm_head 0.45 ms) but the whole step took 18–34 ms.
The time went to Python dispatch and kernel launches, not compute. `--fast`
removes the worst offenders:

- **SDPA attention.** Replaces the hand-written LlamaAttention forward with
  `scaled_dot_product_attention`. On V100 this uses the memory-efficient backend
  (verified: a 16384×16384 additive mask adds only ~30 MB peak).
- **In-place KV cache.** `AppendCache` preallocates K/V once and writes in place
  instead of `torch.cat`-ing the whole `DynamicCache` every step.
- **Sync-free MoE.** At batch size 1 the original loop walks all 64 experts per
  layer and copies the routing counts to the CPU. `--fast` computes only the 6
  selected experts as one batched `bmm`, with routing kept on the GPU.

### What `--graph` adds

Captures the entire decode step as a CUDA graph and replays it. Replay is
8.75 ms/step with ~0.25 ms of host overhead; the remaining time is real
memory traffic. Constraints the implementation handles:

- The graph bakes in the KV length, so the cache is bucketed at 256 tokens and
  re-captured at bucket boundaries (~145 ms each).
- No CPU sync inside the captured region: expert selection gathers pre-stacked
  weights by index, the next token is sampled on the GPU.
- K/V writes use `index_copy_` with a tensor position so the slot can change
  between replays.
- The final RMSNorm after the last decoder layer must be inside the graph. Omit
  it and the first 12 tokens still come out right; the 13th flips.

### Where the ceiling is

Inside the graph, MoE costs 0.29 ms/layer and lm_head 0.47 ms/step. Each step
reads ~1 GB of weights; V100 has ~900 GB/s of bandwidth, so the theoretical floor
is ~1.1 ms versus 8.75 ms actual. The gap is that every expert matmul is
`[1×1280] @ [1280×896]` — a shape that cannot saturate the memory system on
Volta. Fusing q/k/v projections or gate/up projections was measured and made
things marginally *slower* inside a graph. Going further needs speculative
decoding with a draft model, which is out of scope here.

## Sampling: more detail at higher temperature, but why does it stop fitting?

For illustrations and photos, greedy decoding tends to come out flat: no
expression on the face, lace and embroidery omitted. Sampling with a temperature
brings much more detail, but the picture often ends up incomplete. A set of
experiments on one illustration found the cause of both, and a fix.

![Top row, left to right: original, greedy decoding, plain sampling. Bottom row: a derailed plain-sampling run and two geometry-aware runs with different seeds.](docs/sampling_compare.png)

*Top row, left to right: original; greedy decoding, complete but plain; plain
sampling at temperature 0.3, more detail, but the figure is enlarged and the feet
fall off the bottom edge. Bottom row, left to right: plain sampling at 0.6 picked
up a "comic panel" structure and drew panel lines over the hair; geometry-aware
sampling at 0.6, seed 2; same settings, seed 3. The last two were produced with
`--temperature 0.6 --geo-temp 0 --min-p 0.1`, before group names were added to
the greedy set.*

### Cause 1: coordinate noise accumulates

In a normal SVG from this model, 40% of tokens are numbers, and 85% of those are
path coordinates. Plain temperature sampling treats every token alike, so every
coordinate is drawn with noise. The model also draws top-down: the face is placed
relative to the hair it has already written, the skirt relative to the face, so a
head outline that starts slightly too large drifts further with every stroke. In
the experiments the greedy figure spans y 63 to 937 with margins on both sides;
the sampled ones span 0 to 999 and fill the frame. The `legs` and `feet` groups
are all there, just outside the canvas.

### Cause 2: structural derailment

From temperature 0.5 up, group names such as `page-background`,
`panel-1-frame` and `speech-bubbles-and-captions` start to appear, although the
source is a single illustration with no panels or speech bubbles. Manga pages
from the training data become a competing mode at high temperature. Once the
model has written `panel-1-characters` it goes on to draw panel lines and ends
with an empty bubble group. Sampling parameters do not prevent this; a different
seed does.

### It is not caused by the acceleration patches

The stock path, without `--fast` or `--graph`, at the same temperature 0.6 on the
same image, produces the same `panel-1` groups and the same empty groups. The two
paths part at character 93 on a near-tie and then diverge, yet fail the same way.
Under greedy decoding `--graph` matches `generate()` token for token. The kernels
decide speed, not this.

### The fix: keep geometry greedy

Tokens are handled in two classes. Numbers inside the geometry attributes (`d`,
`x`, `y`, `cx`, `cy`, `r`, ...) and the group names inside `id` are decoded
greedily; everything else is sampled. "Add another highlight stroke" is still a
sampled choice, so the detail stays; coordinates carry no noise, so the picture
stays in place. How many numbers get written is still decided by sampling; each
number just takes the most likely value. A small tracker follows which attribute
is being written, token by token; on a real 17,410-token output all 6,888 numeric
tokens were classified correctly. It is on by default with `--graph` and
`--temperature`; `--geo-temp` sets another temperature, and setting it equal to
`--temperature` restores plain sampling. `--min-p` drops tokens whose probability
is below a fraction of the top one; it did not stop the derailment in these tests
and is off by default.

Results on the same image at temperature 0.6:

| Mode | Runs | Figure inside the frame | Acceptable result |
|---|---|---|---|
| plain sampling, independent random streams | 3 | 2 | 2 |
| plain sampling, one shared random stream, temperatures 0.3 to 0.8 | 5 | 0 | 0 |
| geometry kept greedy | 7 | 7 | 5 |

The two failures in the last row were a missing face and a garbled structure.
Both are seed problems, so it is worth running two or three seeds per image and
keeping the best. One run takes about 4 minutes.

### Seeds

With `--temperature` above 0 each run picks a random seed and prints it. Earlier
versions never seeded the generator, so every run used the same random stream:
identical output at a given temperature, and highly correlated output across
temperatures. The second row of the table is that situation. Fixed.

## Correctness notes

- `--fast` with `--moe-variant loop` reproduces the stock path byte-for-byte.
- `--fast` (bmm) and `--graph` differ from stock by FP16 rounding in SDPA /
  bmm kernels: on the synthetic image one coordinate shifts by 1 pixel; on long
  generations a greedy token occasionally flips and the rest diverges. Outputs
  remain valid SVG.
- `--graph` was verified token-for-token against `generate()` on the synthetic
  image and ran two 15k–18k-token photo generations across ~60 bucket boundaries
  without error.
- With geometry kept greedy, the circle on the synthetic image gets exactly the
  greedy coordinates, which shows the geometry really is greedy while structural
  tokens are still sampled.
- Sampled output depends on the seed. Quality varies from seed to seed; an
  occasional seed leaves the face blank or garbles the structure. Pick another.
- If `torch.cuda.is_available()` is `False`, the GPU is probably in TCC mode.
  Switching a Tesla card to WDDM on Windows has been reported to cause boot
  loops on some machines; check your driver setup before changing anything.

## Known limitations

- The model occupies 6.3 GB of VRAM after load; peak during a long generation
  is ~14 GB. 16 GB is comfortable; 12 GB will not fit.
- Non-square inputs are letterboxed to a grey 2048 square before the model sees
  them, and the SVG covers that square. The preview pads the original the same
  way so both sides line up.
- Windows only. Linux with a newer GPU should use the official scripts.
- `--geo-temp` works on the `--graph` path only. The stock path and `--fast`
  alone do not have it, so sampled figures still enlarge and overflow there.
- The model was trained on one prompt only, `<image> SVG:`: one image in, one
  complete SVG out. It cannot edit a finished SVG from a text instruction.
  Tested on the synthetic image: an English instruction appended to the prompt
  produced repeated garbage from the first token until the budget ran out; a
  Chinese instruction, and feeding the existing SVG back together with an
  instruction, both produced DeepSeek-OCR-style box coordinates instead of SVG.
  `--prompt` exists for experiments only; leave it at the default.

## License

The model and its weights are MIT-licensed by Baidu. The code in this repo is
provided as-is under the same license.
