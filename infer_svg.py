"""Unlimited-SVG inference on Windows + V100 16GB (float16).

Adapted from the official infer_hf.py:
- loads float16 sharded weights produced by convert_fp16_shards.py + patch_model.py
- eager attention, no flash-attn
- greedy or sampled decoding, live before/after preview in the browser
- optional runtime acceleration (--fast) and CUDA-graph decoding (--graph)
"""

import argparse
import os
import random
import re
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoTokenizer

from preview_server import LivePreview, repair_svg

DEFAULT_MODEL_DIR = os.environ.get("UNLIMITED_SVG_MODEL_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "Unlimited-SVG-fp16"
)


def flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


class ProgressStreamer:
    """Feeds generated tokens to the live preview and prints progress lines."""

    def __init__(self, tokenizer, preview, interval=50):
        self.tokenizer = tokenizer
        self.preview = preview
        self.interval = interval
        self.ids = []
        self.last_emit = 0
        self.start = None
        self.first = True
        self.init_time = time.time()

    def put(self, value):
        ids = value.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        # generate() passes the prompt through the streamer once before decoding
        if self.first:
            self.first = False
            if len(ids) > 1:
                return
        if self.start is None:
            self.start = time.time()
            print(
                "[progress] first token after %.1fs (vision + prefill)"
                % (self.start - self.init_time),
                flush=True,
            )
        self.ids.extend(ids)
        if len(self.ids) - self.last_emit >= self.interval:
            self.last_emit = len(self.ids)
            text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
            if self.preview is not None:
                self.preview.update(text)
            elapsed = max(time.time() - self.start, 1e-6)
            speed = len(self.ids) / elapsed
            print(
                "[progress] tokens=%d chars=%d speed=%.1f tok/s"
                % (len(self.ids), len(text), speed),
                flush=True,
            )
            if self.preview is not None:
                self.preview.set_status(
                    '正在生成...', '%d 词元 · %d 字符 · %.1f 词元/秒' % (len(self.ids), len(text), speed)
                )

    def end(self):
        elapsed = 0.0 if self.start is None else max(time.time() - self.start, 1e-6)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        if self.preview is not None:
            self.preview.update(text)
        speed = (len(self.ids) / elapsed) if elapsed else 0.0
        print(
            "[progress] finished tokens=%d chars=%d elapsed=%.1fs speed=%.1f tok/s"
            % (len(self.ids), len(text), elapsed, speed),
            flush=True,
        )


def run_graph_decode(model, tokenizer, decoder, streamer, image_file, directory, args):
    """Prefill through the model's own infer() preprocessing, then decode with the CUDA graph."""
    captured = {}
    original_generate = model.generate

    def capture(*a, **kw):
        captured["args"] = a
        captured["kw"] = kw
        return None

    model.generate = capture
    try:
        # infer() tokenizes the prompt, runs the vision encoder and calls generate();
        # we intercept that call to grab the exact inputs it built.
        with torch.inference_mode():
            model.infer(
                tokenizer, prompt=args.prompt, image_file=image_file,
                output_path=directory, base_size=2048, image_size=2048,
                crop_mode=False, eval_mode=True,
            )
    except TypeError:
        pass  # infer() subscripts the None we returned; inputs are already captured
    finally:
        model.generate = original_generate
    kw = captured["kw"]
    input_ids = captured["args"][0]

    t0 = time.time()
    first = decoder.prefill(
        input_ids, images=kw["images"], images_seq_mask=kw["images_seq_mask"],
        images_spatial_crop=kw["images_spatial_crop"],
    )
    torch.cuda.synchronize()
    print("[progress] prefill %.1fs, ctx=%d" % (time.time() - t0, decoder.static_len), flush=True)
    streamer.put(torch.tensor([[int(first)]]))
    ids = decoder.decode(
        first, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
        on_token=lambda t: streamer.put(torch.tensor([[t]])), seed=args.seed,
        geo_temperature=args.geo_temp, min_p=args.min_p,
    )
    streamer.end()
    return tokenizer.decode([int(first)] + ids, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="input image path")
    parser.add_argument("--max-new-tokens", type=int, default=30000)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0 keeps greedy decoding; 0.5-0.8 suits natural photos")
    parser.add_argument("--smoke", action="store_true",
                        help="allow incomplete SVG and print a preview")
    parser.add_argument("--device-map", action="store_true",
                        help="load directly onto the GPU through accelerate")
    parser.add_argument("--no-preview", action="store_true",
                        help="disable the live SVG preview window and server")
    parser.add_argument("--no-browser", action="store_true",
                        help="run the preview server but do not open a browser")
    parser.add_argument("--preview-port", type=int, default=8765)
    parser.add_argument("--strict", action="store_true",
                        help="fail on incomplete SVG instead of saving a repaired partial")
    parser.add_argument("--fast", action="store_true",
                        help="enable runtime acceleration patches (SDPA attention, "
                             "in-place KV cache, fast MoE decode)")
    parser.add_argument("--graph", action="store_true",
                        help="use CUDA-graph decoding (implies --fast); ~2x over --fast on V100")
    parser.add_argument("--fast-moe", action="store_true",
                        help="enable only the fast MoE decode path")
    parser.add_argument("--fast-attn", action="store_true",
                        help="enable only the SDPA attention and in-place cache")
    parser.add_argument("--moe-variant", choices=["loop", "bmm"], default="bmm",
                        help="fast MoE implementation: per-expert loop or batched matmul")
    parser.add_argument("--seed", type=int, default=None,
                        help="sampling seed; a random one is picked and printed unless given")
    parser.add_argument("--min-p", type=float, default=0.0,
                        help="with --temperature: drop tokens below min-p times the top "
                             "probability (e.g. 0.1); 0 samples from the full vocabulary")
    parser.add_argument("--geo-temp", type=float, default=0.0,
                        help="with --graph and --temperature (default 0): temperature for numbers "
                             "inside geometry attributes (d, x, y, cx, cy, r, ...) and for every "
                             "token inside id=\"...\"; 0 keeps coordinates and group names greedy "
                             "while the choice of strokes is still sampled. Set it equal to "
                             "--temperature to sample numbers like everything else")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR,
                        help="float16 model directory (or set UNLIMITED_SVG_MODEL_DIR)")
    parser.add_argument("--out-dir", default="output")
    parser.add_argument("--prompt", default="<image> SVG:",
                        help="task prompt; the model was trained on '<image> SVG:' only, "
                             "other text is passed through for experiments")
    args = parser.parse_args()
    args.seed = args.seed if args.seed is not None else random.randrange(2 ** 31)
    if args.temperature > 0:
        print("[seed] %d  (pass --seed %d to reproduce)" % (args.seed, args.seed), flush=True)

    model_dir = args.model_dir
    # a missing local folder would otherwise be taken for a Hub repo id and
    # fail with a misleading 401 after a network round-trip
    if not os.path.isdir(model_dir):
        parser.error(
            "model directory not found: %s\n"
            "set UNLIMITED_SVG_MODEL_DIR to the float16 model directory, "
            "or pass --model-dir <path>" % model_dir
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("loading tokenizer...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

    print("loading model...", flush=True)
    load_kwargs = dict(
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.float16,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    )
    if args.device_map:
        load_kwargs.pop("low_cpu_mem_usage")
        load_kwargs["device_map"] = "cuda:0"
    model = AutoModel.from_pretrained(model_dir, **load_kwargs).eval()
    if not args.device_map:
        model = model.cuda()
    print(
        "model loaded, cuda memory allocated: %.2f GB"
        % (torch.cuda.memory_allocated() / 1024 ** 3),
        flush=True,
    )

    append_cache = None
    use_moe = args.fast or args.fast_moe or args.graph
    use_attn = args.fast or args.fast_attn or args.graph
    if use_moe or use_attn:
        from runtime_accel import enable_fast
        append_cache = enable_fast(
            model, moe=use_moe, attn=use_attn, moe_variant=args.moe_variant
        )
        print(
            "fast mode enabled (moe=%s:%s, attn=%s)"
            % (use_moe, args.moe_variant, use_attn),
            flush=True,
        )

    graph_decoder = None
    if args.graph:
        from graph_decode import GraphDecoder
        graph_decoder = GraphDecoder(model, eos_token_id=tokenizer.eos_token_id,
                                     tokenizer=tokenizer)
        print("cuda graph decoder ready", flush=True)

    preview = None
    if not args.no_preview:
        with Image.open(args.image) as im:
            original = flatten_alpha(ImageOps.exif_transpose(im))
        # pad exactly like the model input so both panes share one coordinate
        # system and the slider lines up pixel for pixel
        original = ImageOps.pad(
            original, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127)
        )
        preview = LivePreview(original_image=original, port=args.preview_port,
                              open_browser=not args.no_browser)
        preview.set_status('视觉编码中...', '')
        print("live preview:", preview.url, flush=True)

    streamer = ProgressStreamer(tokenizer, preview)
    original_generate = model.generate

    def generate(*a, **kw):
        kw.pop("temperature", None)
        kw.update(
            max_new_tokens=args.max_new_tokens,
            no_repeat_ngram_size=0,
            repetition_penalty=1,
        )
        if args.temperature > 0:
            kw.update(do_sample=True, temperature=args.temperature, top_p=1)
            if args.min_p > 0:
                kw.update(min_p=args.min_p)
            torch.manual_seed(args.seed)
        else:
            kw.update(do_sample=False)
        kw.setdefault("streamer", streamer)
        if append_cache is not None:
            kw.setdefault("past_key_values", append_cache)
        return original_generate(*a, **kw)

    model.generate = generate

    with TemporaryDirectory() as directory:
        prepared = Path(directory) / "input.png"
        with Image.open(args.image) as image:
            ImageOps.pad(
                flatten_alpha(ImageOps.exif_transpose(image)), (2048, 2048),
                method=Image.Resampling.BICUBIC, color=(127, 127, 127),
            ).save(prepared)

        if graph_decoder is not None:
            text = run_graph_decode(model, tokenizer, graph_decoder, streamer,
                                    str(prepared), directory, args)
        else:
            with torch.inference_mode():
                raw = model.infer(
                    tokenizer, prompt=args.prompt, image_file=str(prepared),
                    output_path=directory, base_size=2048, image_size=2048,
                    crop_mode=False, eval_mode=True,
                )
            text = raw if isinstance(raw, str) else str(raw)
    (out_dir / "output.txt").write_text(text, encoding="utf-8")
    if preview is not None:
        preview.update(text)
    print("raw output chars:", len(text), flush=True)

    if args.smoke:
        print("---- preview ----")
        print(text[:400])
        if preview is not None:
            preview.finish(repair_svg(text) or None)
        return 0

    match = re.search(r"<svg\b.*?</svg>", text, re.DOTALL)
    svg, problem = None, "generation ended without a closing </svg> tag"
    if match is not None:
        svg = match.group()
        problem = None
        try:
            ElementTree.fromstring(svg)
        except ElementTree.ParseError as e:
            svg, problem = None, "the SVG is not well-formed XML (%s)" % e
    if problem is None:
        (out_dir / "output.svg").write_text(svg, encoding="utf-8")
        print("saved:", out_dir / "output.svg", flush=True)
        if preview is not None:
            preview.finish(svg)
        return 0
    # keep whatever can still be rendered as a repaired partial
    repaired = repair_svg(text)
    if preview is not None:
        preview.finish(repaired or None)
    if repaired:
        incomplete = out_dir / "output_incomplete.svg"
        incomplete.write_text(repaired, encoding="utf-8")
        print("WARNING: %s." % problem, flush=True)
        print("saved repaired partial:", incomplete, flush=True)
        if not args.strict:
            return 2
    raise RuntimeError("Incomplete SVG (%s). See output.txt." % problem)


if __name__ == "__main__":
    sys.exit(main())
