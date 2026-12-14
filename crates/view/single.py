#!/usr/bin/env python3
"""Fold wasm-bindgen output (glue .js + _bg.wasm) into one self-contained HTML (gzip + base64 wasm, inline JS): double-click to run.
usage: single.py dist/web dist/tem/index.html"""
import base64, glob, gzip, json, sys
d, out = sys.argv[1:3]
js = open(glob.glob(f"{d}/*.js")[0]).read()
glue = json.dumps(js).replace("</", "<\\/")  # a JS string literal that cannot close the script
wasm = base64.b64encode(gzip.compress(open(glob.glob(f"{d}/*_bg.wasm")[0], "rb").read(), 9)).decode()
open(out, "w").write(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"><meta name="theme-color" content="#101514"><title>TEM twin</title>
<style>
html,body{{margin:0;width:100%;height:100%;overflow:hidden;overscroll-behavior:none;background:#101514;color:#e6e8df;font:16px system-ui,sans-serif}}
canvas{{width:100%;height:100%;touch-action:none;display:block}}
#loading{{position:fixed;z-index:2;inset:0;display:grid;place-content:center;padding:32px;background:radial-gradient(ellipse at 50% 65%,#24302c,#0e1212);line-height:1.6}}
#loading strong{{font-size:28px;letter-spacing:.14em;font-weight:500}}
#loading p{{max-width:32em;color:#a8b9ad}}
</style>
</head><body><canvas id="tem" tabindex="0" aria-label="Interactive transmission electron microscope"></canvas>
<div id="loading" role="status"><strong>TEMTWIN / 200 kV</strong><p>Loading the microscope…<br>Landscape works best on a phone. Drag knobs to turn them; pinch to zoom. The TEM controls menu opens the camera and specimen labs.</p></div>
<script id="wasm" type="application/octet-stream">{wasm}</script>
<script type="module">
// The wasm-bindgen glue becomes a module URL so a worker can run the same code: the simulation steps there
// and the page only draws. A worker that does not answer in 8 s (old browser, file:// limits) is dropped
// and the simulation runs on the page.
const glue = URL.createObjectURL(new Blob([{glue}], {{ type: "text/javascript" }}));
const fail = error => {{
  const el = document.getElementById("loading");
  if (el) el.textContent = "TEM could not start: " + error + ". Try opening the downloaded HTML in Chrome or Safari with WebGL 2 enabled.";
}};
window.addEventListener("unhandledrejection", event => fail(event.reason));
try {{
  if (!location.hash) location.hash = "03-au-hrtem";
  const b = Uint8Array.from(atob(document.getElementById("wasm").textContent), c => c.charCodeAt(0));
  const s = new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"));
  const module = await WebAssembly.compile(await new Response(s).arrayBuffer());
  const boot = `import init, {{ sim_worker }} from "${{glue}}";
const q = []; let started = false;
onmessage = async e => {{ if (started) return q.push(e.data); started = true; await init({{ module_or_path: e.data }}); postMessage("ready"); sim_worker(q); }};`;
  const worker = await new Promise(ok => {{
    try {{
      const w = new Worker(URL.createObjectURL(new Blob([boot], {{ type: "text/javascript" }})), {{ type: "module" }});
      const t = setTimeout(() => {{ w.terminate(); ok(null); }}, 8000);
      w.onmessage = () => {{ clearTimeout(t); ok(w); }};
      w.onerror = () => {{ clearTimeout(t); w.terminate(); ok(null); }};
      w.postMessage(module);
    }} catch {{ ok(null); }}
  }});
  if (worker) globalThis.temSimWorker = () => worker;
  const {{ default: init }} = await import(glue);
  await init({{ module_or_path: module }});
}} catch (error) {{ fail(error); }}
</script></body></html>
""")
