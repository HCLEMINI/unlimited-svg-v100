"""Create a simple synthetic image for the first smoke test.

Usage: python make_test_image.py [output.png]
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("test_input.png")


def main():
    img = Image.new("RGB", (1024, 1024), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([80, 80, 480, 380], outline=(20, 20, 20), width=6)
    d.rectangle([110, 110, 450, 160], fill=(230, 230, 230), outline=(20, 20, 20), width=2)
    d.ellipse([560, 100, 920, 460], outline=(20, 60, 160), width=6)
    d.line([80, 520, 944, 520], fill=(20, 20, 20), width=5)
    d.line([80, 560, 500, 800], fill=(160, 20, 20), width=5)
    d.polygon([(620, 620), (900, 700), (700, 860)], outline=(20, 120, 60), width=5)
    d.text((100, 620), "Unlimited SVG smoke test", fill=(0, 0, 0))
    d.text((100, 900), "rectangle / circle / line / polygon", fill=(0, 0, 0))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
