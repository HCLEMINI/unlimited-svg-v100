"""Live side-by-side preview for Unlimited-SVG: original image vs SVG being drawn.

The model output is truncated mid-tag most of the time, so `repair_svg` keeps
only the longest well-formed prefix (up to the last complete tag) and closes
any open elements before handing it to the browser. Unparsable snapshots are
ignored and the previous good frame stays on screen.

The page shows the original image on the left and the SVG on the right, with a
slider for before/after comparison. The original is served once at /original
and never changes; /current is polled while generation runs.
"""

import base64
import http.server
import io
import re
import threading
import webbrowser
from xml.etree import ElementTree

TAG_RE = re.compile(
    r'<(/?)([A-Za-z][\w:.-]*)((?:"[^"]*"|\'[^\']*\'|[^>"\'])*?)(/?)>',
    re.S,
)

PAGE = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>Unlimited-SVG 对比</title>
<style>
:root{--bg:#f4f5f7;--fg:#24292f;--bar:#24292f;--barfg:#e6edf3;--acc:#0969da}
html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);
  font-family:Segoe UI,Microsoft YaHei,Arial,sans-serif;overflow:hidden}
#bar{position:fixed;top:0;left:0;right:0;height:34px;line-height:34px;padding:0 12px;
  background:var(--bar);color:var(--barfg);font-size:12px;display:flex;gap:16px;align-items:center;z-index:10}
#bar .spacer{flex:1}
#bar button{background:#30363d;color:var(--barfg);border:1px solid #6e7681;border-radius:4px;
  padding:2px 10px;font-size:12px;cursor:pointer}
#bar button:hover{background:#3c444d}
#bar a{color:#79c0ff;text-decoration:none;font-size:12px}
#wrap{position:absolute;top:34px;bottom:0;left:0;right:0;display:flex}
.pane{flex:1;position:relative;overflow:hidden;display:flex;align-items:center;justify-content:center}
.pane img,.pane svg{max-width:100%;max-height:100%;background:#fff;box-shadow:0 1px 6px rgba(0,0,0,.15)}
.label{position:absolute;top:8px;left:8px;background:rgba(36,41,47,.78);color:#fff;
  font-size:11px;padding:2px 8px;border-radius:3px;pointer-events:none}
#divider{width:6px;background:#d0d7de;cursor:default}
/* slider mode */
#slider{position:absolute;inset:0;display:none}
#slider .frame{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);overflow:hidden;
  box-shadow:0 1px 6px rgba(0,0,0,.15);background:#fff}
#slider .frame > img{position:absolute;left:0;top:0;width:100%;height:100%;display:block}
#slider .clip{position:absolute;top:0;left:0;bottom:0;overflow:hidden}
/* an opaque plate sits under the SVG so the original photo cannot show through
   the SVG's empty or semi-transparent areas. It uses the same grey as the
   padding around the model input, so areas the model left blank (the letterbox
   bars) match the original instead of flashing white */
#slider .clip > div{position:absolute;left:0;top:0;width:var(--fw);height:var(--fh);background:#7f7f7f}
#slider .clip > div > svg{position:absolute;left:0;top:0;width:var(--fw);height:var(--fh);display:block}
#slider .handle{position:absolute;top:0;bottom:0;width:4px;background:#0969da;cursor:ew-resize;z-index:3}
#slider .handle::after{content:'';position:absolute;top:50%;left:50%;width:22px;height:22px;
  margin:-11px 0 0 -11px;border-radius:50%;background:#0969da;border:2px solid #fff;
  box-shadow:0 1px 4px rgba(0,0,0,.4)}
#slider .hint{position:absolute;bottom:10px;left:50%;transform:translateX(-50%);
  background:rgba(36,41,47,.78);color:#fff;font-size:11px;padding:3px 10px;border-radius:3px;pointer-events:none}
</style></head>
<body>
<div id="bar">
  <span id="status">等待生成...</span>
  <span id="stats"></span>
  <span class="spacer"></span>
  <button id="modeBtn">切换为滑动对比</button>
  <a id="dl" href="/current" download="output.svg" style="display:none">下载 SVG</a>
</div>
<div id="wrap">
  <div class="pane"><div class="label">原图</div><img id="orig" alt="原图"></div>
  <div id="divider"></div>
  <div class="pane"><div class="label">生成的 SVG</div><div id="svgbox"></div></div>
</div>
<div id="slider">
  <div class="frame" id="frame">
    <img id="sOrig" alt="原图">
    <div class="clip" id="clip"><div id="sSvg"></div></div>
    <div class="handle" id="handle"></div>
  </div>
  <div class="hint">左右拖动比较原图与生成结果</div>
</div>
<script>
let last = '', sliderMode = false, ratio = 1, done = false;

function fit() {
  if (!sliderMode) return;
  const f = document.getElementById('frame');
  const W = window.innerWidth - 40, H = window.innerHeight - 34 - 40;
  let w = W, h = W / ratio;
  if (h > H) { h = H; w = H * ratio; }
  f.style.width = w + 'px'; f.style.height = h + 'px';
  f.style.setProperty('--fw', w + 'px');
  f.style.setProperty('--fh', h + 'px');
  setClip(0.5);
}
function setClip(r) {
  const f = document.getElementById('frame');
  const w = f.offsetWidth;
  document.getElementById('clip').style.width = Math.round(w * r) + 'px';
  document.getElementById('handle').style.left = Math.round(w * r) - 2 + 'px';
}
(function () {
  const frame = document.getElementById('frame'), handle = document.getElementById('handle');
  let drag = false;
  function move(e) {
    if (!drag) return;
    const x = (e.touches ? e.touches[0].clientX : e.clientX) - frame.getBoundingClientRect().left;
    setClip(Math.min(1, Math.max(0, x / frame.offsetWidth)));
  }
  handle.addEventListener('mousedown', () => drag = true);
  handle.addEventListener('touchstart', () => drag = true, {passive: true});
  window.addEventListener('mousemove', move); window.addEventListener('touchmove', move, {passive: true});
  window.addEventListener('mouseup', () => drag = false);
  window.addEventListener('touchend', () => drag = false);
  window.addEventListener('resize', fit);
})();
document.getElementById('modeBtn').onclick = () => {
  sliderMode = !sliderMode;
  document.getElementById('wrap').style.display = sliderMode ? 'none' : 'flex';
  document.getElementById('slider').style.display = sliderMode ? 'block' : 'none';
  document.getElementById('modeBtn').textContent = sliderMode ? '切换为并排对比' : '切换为滑动对比';
  if (sliderMode) fit();
};
async function tick() {
  try {
    if (!done) {
      const r = await fetch('/current?t=' + Date.now(), {cache: 'no-store'});
      const t = await r.text();
      if (t && t !== last) {
        last = t;
        document.getElementById('svgbox').innerHTML = t;
        const holder = document.getElementById('sSvg');
        holder.innerHTML = t;
        // pin the inserted SVG to the frame size so its own width/height
        // attributes never fight with the CSS sizing
        const s = holder.querySelector('svg');
        if (s) { s.setAttribute('width', '100%'); s.setAttribute('height', '100%'); }
      }
      const m = await fetch('/status?t=' + Date.now(), {cache: 'no-store'});
      const s = await m.json();
      document.getElementById('status').textContent = s.status;
      document.getElementById('stats').textContent = s.stats;
      if (s.done) { done = true; document.getElementById('dl').style.display = 'inline'; }
    }
  } catch (e) {}
  setTimeout(tick, 800);
}
(async () => {
  const o = await fetch('/original'); const b = await o.blob();
  const url = URL.createObjectURL(b);
  const img = new Image();
  img.onload = () => {
    ratio = img.naturalWidth / img.naturalHeight;
    document.getElementById('orig').src = url;
    document.getElementById('sOrig').src = url;
    fit();
  };
  img.src = url;
})();
tick();
</script></body></html>"""


def _autoclose(s):
    """Close every tag left open in s. Returns (svg, None), or (None, offset) where a
    closing tag has no matching opener."""
    stack = []
    for match in TAG_RE.finditer(s):
        closing, name, attrs, selfclose = match.groups()
        if selfclose == '/':
            continue
        if closing == '/':
            low = name.lower()
            if any(n.lower() == low for n in stack):
                while stack and stack[-1].lower() != low:
                    stack.pop()
                stack.pop()
            else:
                return None, match.start()
        else:
            stack.append(name)
    return s + ''.join('</%s>' % n for n in reversed(stack)), None


def _parses(svg):
    try:
        ElementTree.fromstring(svg)
        return True
    except Exception:
        return False


def repair_svg(text):
    """Return a well-formed SVG made from the longest readable prefix of text.

    Handles a generation that was cut off (open tags get closed) and one that
    went wrong half-way (the part after the first unmatched closing tag is
    dropped, then open tags are closed)."""
    start = text.find('<svg')
    if start < 0:
        return ''
    s = text[start:]
    end = s.rfind('>')
    if end <= 0:
        return ''
    s = s[:end + 1]

    svg, stray = _autoclose(s)
    if stray is None and _parses(svg):
        return svg
    # shorten to whole tags before the first unmatched closer until it parses
    ends = [m.end() for m in TAG_RE.finditer(s) if stray is None or m.end() <= stray]
    for cut in reversed(ends[:-1]):
        svg, _ = _autoclose(s[:cut])
        if _parses(svg):
            return svg
    return ''


class LivePreview:
    """Serves the original image and the growing SVG to a local browser page."""

    def __init__(self, original_image=None, port=8765, open_browser=True):
        self.latest = ''
        self.lock = threading.Lock()
        self.status = '等待生成...'
        self.stats = ''
        self.done = False
        self.original = None
        if original_image is not None:
            buf = io.BytesIO()
            original_image.save(buf, format='PNG')
            self.original = buf.getvalue()
        preview = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _send(self, data, ctype):
                self.send_response(200)
                self.send_header('Content-Type', ctype)
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path.startswith('/current'):
                    with preview.lock:
                        data = preview.latest.encode('utf-8')
                    self._send(data, 'image/svg+xml; charset=utf-8')
                elif self.path.startswith('/original'):
                    self._send(preview.original or b'', 'image/png')
                elif self.path.startswith('/status'):
                    import json
                    with preview.lock:
                        body = json.dumps({
                            'status': preview.status, 'stats': preview.stats, 'done': preview.done,
                        }, ensure_ascii=False).encode('utf-8')
                    self._send(body, 'application/json; charset=utf-8')
                else:
                    self._send(PAGE.encode('utf-8'), 'text/html; charset=utf-8')

            def log_message(self, *args):
                pass

        self.httpd = None
        last_error = None
        for candidate in range(port, port + 20):
            try:
                self.httpd = http.server.ThreadingHTTPServer(
                    ('127.0.0.1', candidate), Handler
                )
                self.port = candidate
                break
            except OSError as exc:
                last_error = exc
        if self.httpd is None:
            raise RuntimeError('cannot start preview server: %s' % last_error)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = 'http://127.0.0.1:%d/' % self.port
        if open_browser:
            webbrowser.open(self.url)

    def update(self, text):
        svg = repair_svg(text)
        if svg:
            with self.lock:
                self.latest = svg

    def set_status(self, status, stats=''):
        with self.lock:
            self.status = status
            if stats:
                self.stats = stats

    def finish(self, final_svg=None):
        if final_svg:
            with self.lock:
                self.latest = final_svg
        with self.lock:
            self.done = True
            self.status = '生成完成'
