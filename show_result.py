"""Open the comparison page for a finished run: original image + saved SVG.

Usage: python show_result.py <original image> <output.svg> [stats text]
The server stays up until the window is closed or the process is stopped.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image, ImageOps
from preview_server import LivePreview


def main():
    image_path, svg_path = sys.argv[1], sys.argv[2]
    stats = sys.argv[3] if len(sys.argv) > 3 else ''
    with Image.open(image_path) as im:
        img = ImageOps.exif_transpose(im).convert('RGB')
    # pad exactly like the model input so both panes share one coordinate system
    img = ImageOps.pad(img, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    svg = Path(svg_path).read_text(encoding='utf-8')
    pv = LivePreview(original_image=img, port=8765, open_browser=True)
    pv.set_status('生成完成', stats)
    pv.update(svg)
    pv.finish(svg)
    print('serving', pv.url, '- close this window or press Ctrl+C to stop', flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
