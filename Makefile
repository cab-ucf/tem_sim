# Single-file browser builds: dist/tem/index.html and dist/tem/talos/index.html. Needs cargo (wasm32 target), wasm-bindgen 0.2.129,
# wasm-opt and python3; the Containerfile provides exactly those.
W := target/wasm32-unknown-unknown/release/tem-view.wasm
# Pages: tem (opens the JEOL teaching lab) and talos (the Talos F200X in its lab); labs by URL hash either way.
# A page's TEM_PAGE_INSTRUMENT is the instrument it opens without one in the hash.
.PHONY: web page
web:
	$(MAKE) page PAGE=tem TEM_PAGE_INSTRUMENT=
	$(MAKE) page PAGE=tem/talos TEM_PAGE_INSTRUMENT=talos-f200x

page:
	TEM_PAGE_INSTRUMENT=$(TEM_PAGE_INSTRUMENT) cargo build --release --locked --target wasm32-unknown-unknown -p tem-view
	wasm-bindgen --target web --no-typescript --out-dir dist/web $(W)
	wasm-opt -Oz -o dist/web/tem-view_bg.wasm dist/web/tem-view_bg.wasm
	mkdir -p dist/$(PAGE)
	python3 crates/view/single.py dist/web dist/$(PAGE)/index.html
