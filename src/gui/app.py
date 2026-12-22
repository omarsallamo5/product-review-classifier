"""Bonus B2 - a small local GUI for the trained model.

A dependency-free web app: the Python standard library serves one page, the
browser posts the review text back, and the page shows the predicted class
with its confidence and the full probability distribution.

    python -m src.gui.app                 # http://127.0.0.1:8000
    python -m src.gui.app --port 8080 --no-browser
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import joblib

from src import config
from src.preprocess import clean_text

EXAMPLES = [
    "These cookies arrived stale and half of the box was crushed. Complete waste of money.",
    "It was okay. Nothing special about the taste, but it did the job and the price was fair.",
    "Absolutely delicious coffee, rich flavour and it arrived two days early. Buying again.",
]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Product Review Classifier</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin:0; min-height:100vh; font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
         background:#0b1020; color:#e8ecf7; display:flex; justify-content:center; padding:32px 16px; }
  .wrap { width:100%; max-width:760px; }
  h1 { font-size:1.5rem; margin:0 0 4px; letter-spacing:-0.02em; }
  .sub { color:#8d9ab8; font-size:.9rem; margin-bottom:20px; }
  textarea { width:100%; min-height:130px; padding:14px; border-radius:12px; border:1px solid #26304d;
             background:#131a30; color:#e8ecf7; font-size:1rem; resize:vertical; line-height:1.5; }
  textarea:focus { outline:2px solid #4d7cfe; border-color:transparent; }
  .row { display:flex; gap:10px; align-items:center; margin-top:12px; flex-wrap:wrap; }
  button { border:0; border-radius:10px; padding:11px 18px; font-size:.95rem; font-weight:600; cursor:pointer; }
  #go { background:#4d7cfe; color:white; }
  #go:disabled { opacity:.6; cursor:progress; }
  .ghost { background:#1b2440; color:#b9c4de; font-weight:500; font-size:.82rem; padding:8px 12px; }
  .card { margin-top:22px; background:#101733; border:1px solid #1f2942; border-radius:14px; padding:20px; }
  .verdict { display:flex; align-items:baseline; gap:12px; margin-bottom:16px; }
  .badge { padding:6px 14px; border-radius:999px; font-weight:700; font-size:1rem; }
  .Positive { background:#0f3d2a; color:#4ade80; }
  .Neutral  { background:#3d350f; color:#facc15; }
  .Negative { background:#3d1418; color:#f87171; }
  .conf { color:#8d9ab8; font-size:.9rem; }
  .bar { margin:9px 0; }
  .bar .lab { display:flex; justify-content:space-between; font-size:.82rem; color:#a9b5d1; margin-bottom:4px; }
  .track { height:9px; background:#1b2440; border-radius:999px; overflow:hidden; }
  .fill { height:100%; border-radius:999px; transition:width .35s ease; }
  .fill.Positive { background:#4ade80; } .fill.Neutral { background:#facc15; } .fill.Negative { background:#f87171; }
  .meta { color:#6d7a99; font-size:.75rem; margin-top:14px; }
  .err { color:#f87171; margin-top:14px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Product Review Classifier</h1>
  <div class="sub">Amazon Fine Food Reviews &middot; TF-IDF + Logistic Regression &middot; Positive / Neutral / Negative</div>
  <textarea id="text" placeholder="Type a product review here..."></textarea>
  <div class="row">
    <button id="go">Classify</button>
    <span style="color:#6d7a99;font-size:.82rem">or try:</span>
    <button class="ghost" data-ex="0">negative</button>
    <button class="ghost" data-ex="1">neutral</button>
    <button class="ghost" data-ex="2">positive</button>
  </div>
  <div id="out"></div>
  <div class="meta">Runs entirely on your machine. Model: models/best_model.joblib</div>
</div>
<script>
const EXAMPLES = __EXAMPLES__;
const out = document.getElementById('out');
const btn = document.getElementById('go');
const ta = document.getElementById('text');
document.querySelectorAll('.ghost').forEach(b => b.onclick = () => { ta.value = EXAMPLES[+b.dataset.ex]; });
async function classify() {
  const text = ta.value.trim();
  if (!text) { out.innerHTML = '<div class="err">Write a review first.</div>'; return; }
  btn.disabled = true;
  try {
    const res = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({text})});
    const data = await res.json();
    if (data.error) { out.innerHTML = '<div class="err">' + data.error + '</div>'; return; }
    let html = '<div class="card"><div class="verdict"><span class="badge ' + data.label + '">' + data.label +
               '</span><span class="conf">' + (data.confidence*100).toFixed(1) + '% confidence</span></div>';
    for (const [label, p] of Object.entries(data.probabilities).sort((a,b) => b[1]-a[1])) {
      html += '<div class="bar"><div class="lab"><span>' + label + '</span><span>' + (p*100).toFixed(1) + '%</span></div>' +
              '<div class="track"><div class="fill ' + label + '" style="width:' + (p*100).toFixed(1) + '%"></div></div></div>';
    }
    html += '<div class="meta">' + data.words + ' words after cleaning &middot; ' + data.ms + ' ms</div></div>';
    out.innerHTML = html;
  } catch (e) {
    out.innerHTML = '<div class="err">' + e + '</div>';
  } finally { btn.disabled = false; }
}
btn.onclick = classify;
ta.addEventListener('keydown', e => { if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') classify(); });
</script>
</body>
</html>
"""


def build_handler(model):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):   # keep the console quiet
            pass

        def _send(self, code, body, content_type="application/json"):
            payload = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                page = PAGE.replace("__EXAMPLES__", json.dumps(EXAMPLES))
                self._send(200, page, "text/html; charset=utf-8")
            else:
                self._send(404, json.dumps({"error": "not found"}))

        def do_POST(self):
            if self.path != "/predict":
                self._send(404, json.dumps({"error": "not found"}))
                return
            length = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                text = str(body.get("text", ""))
                if not text.strip():
                    self._send(400, json.dumps({"error": "empty review"}))
                    return
                start = time.perf_counter()
                clean = clean_text(text)
                proba = model.predict_proba([clean])[0]
                classes = list(model.classes_)
                ms = round((time.perf_counter() - start) * 1000, 1)
                best = int(proba.argmax())
                self._send(200, json.dumps({
                    "label": classes[best],
                    "confidence": float(proba[best]),
                    "probabilities": {c: float(p) for c, p in zip(classes, proba)},
                    "words": len(clean.split()),
                    "ms": ms,
                }))
            except Exception as exc:            # surface any error to the page
                self._send(500, json.dumps({"error": str(exc)}))

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    model_path = config.MODELS / "best_model.joblib"
    if not model_path.exists():
        raise SystemExit(f"Model not found at {model_path}. Run: python -m src.train && python -m src.tune && python -m src.finalize")
    model = joblib.load(model_path)
    server = ThreadingHTTPServer((args.host, args.port), build_handler(model))
    url = f"http://{args.host}:{args.port}"
    print(f"Product Review Classifier running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
