"""Build docs/maid_compare.png: two rows, each original (padded) on the left and
the SVG render on the right. Both sides are 1024x1024 so nothing is stretched."""
from PIL import Image, ImageOps

proj = r'E:\DESKTOP\学术\研究\【code】\Unlimited-SVG'
ex = proj + r'\examples'
PAD = (127, 127, 127)


def pair(src_path, render_path):
    a = ImageOps.pad(Image.open(src_path).convert('RGB'), (1024, 1024),
                     method=Image.Resampling.BICUBIC, color=PAD)
    b = Image.open(render_path).convert('RGB')
    assert b.size == (1024, 1024), b.size
    c = Image.new('RGB', (1024 * 2 + 20, 1024), PAD)
    c.paste(a, (0, 0))
    c.paste(b, (1024 + 20, 0))
    return c


p1 = pair(ex + r'\maid_chibi_v.jpg', ex + r'\maid_chibi_v_render.png')
p2 = pair(ex + r'\maid_chibi.jpg', ex + r'\maid_chibi_render.png')
canvas = Image.new('RGB', (p1.width, 1024 * 2 + 20), PAD)
canvas.paste(p1, (0, 0))
canvas.paste(p2, (0, 1024 + 20))
canvas.save(proj + r'\docs\maid_compare.png')
print('compare', canvas.size)
