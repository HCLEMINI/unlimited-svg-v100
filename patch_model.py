"""Copy model code/config into the local model directory and patch bf16 -> fp16.

The remote code in baidu/Unlimited-SVG hard-codes bfloat16 in five places that
run during inference (three image-tensor casts, two autocast contexts) plus
one default in deepencoder.py. V100 cannot execute BF16, so all of them become
float16 here. The config's torch_dtype is updated to match.

Run this AFTER convert_fp16_shards.py, into the same output directory.

Usage:
    python patch_model.py --raw <dir with original code/config files> --out <model_dir>
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

FILES = [
    "config.json",
    "configuration.json",
    "configuration_deepseek_v2.py",
    "conversation.py",
    "deepencoder.py",
    "modeling_deepseekv2.py",
    "modeling_unlimitedsvg.py",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="directory holding the original code/config files")
    parser.add_argument("--out", required=True, help="model directory to write into")
    args = parser.parse_args()
    raw_dir, out_dir = Path(args.raw), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copy2(raw_dir / name, out_dir / name)
    print("copied", len(FILES), "files")

    p = out_dir / "modeling_unlimitedsvg.py"
    s = p.read_text(encoding="utf-8")
    # 3 active image casts plus 1 occurrence inside a comment line
    n_casts = s.count(".to(torch.bfloat16)")
    s = s.replace(".to(torch.bfloat16)", ".to(torch.float16)")
    needle = 'torch.autocast("cuda", dtype=torch.bfloat16)'
    n_auto = s.count(needle)
    s = s.replace(needle, 'torch.autocast("cuda", dtype=torch.float16)')
    p.write_text(s, encoding="utf-8")
    print("modeling_unlimitedsvg.py: image casts", n_casts, "autocast", n_auto)

    d = out_dir / "deepencoder.py"
    ds = d.read_text(encoding="utf-8")
    n_dec = ds.count("torch.bfloat16")
    if n_dec:
        ds = ds.replace("torch.bfloat16", "torch.float16")
        d.write_text(ds, encoding="utf-8")
    print("deepencoder.py: replaced", n_dec)

    c = out_dir / "config.json"
    cfg = json.loads(c.read_text(encoding="utf-8"))
    changed = []
    if cfg.get("torch_dtype") != "float16":
        cfg["torch_dtype"] = "float16"
        changed.append("top")
    lang = cfg.get("language_config")
    if isinstance(lang, dict) and lang.get("torch_dtype") != "float16":
        lang["torch_dtype"] = "float16"
        changed.append("language_config")
    c.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("config.json torch_dtype updated:", changed)

    if n_casts != 4 or n_auto != 2:
        print("WARNING: expected 4 image cast occurrences and 2 autocast replacements")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
