# tem_sim

A transmission electron microscope, simulated from gun to camera. Specimens are atoms (carbon nanotubes,
nanoparticles, crystals, films), imaged by multislice through the lenses' aberrations, with dose, drift, damage and
detector noise. Rust; no network, no telemetry. In the browser: **https://cab-ucf.github.io/tem/**

One engine, one set of `key value` controls in SI units, three ways in:

| | |
|---|---|
| Python | `pip install ./py` (needs Rust), then [py/demo.ipynb](py/demo.ipynb) |
| Command line | `cargo run --release -p tem -- scenarios/03-au-hrtem.toml out/` writes frames (PGM) and readouts (TSV) |
| 3D console | `cargo run --release -p tem-view`, or the page above |

```python
import temtwin

scope, truth = temtwin.open("cnt-mix", seed=1)  # the microscope, and what only the experimenter knows
scope.set({"mag": 4e4, "obj.focus": -6e-7})     # temtwin.CONTROLS: every control, its unit and default
frame = scope.acquire(0.5)                      # electrons per pixel; frame.dx is the pixel size (m)
scope.move_to(2e-6, 0)                          # the stage takes the time it takes; scope.t is the clock (s)
truth.tubes(-1e-6, -1e-6, 1e-6, 1e-6)           # nanotubes in a rectangle: ends, diameters, walls, length
```

Specimens are TOML: the presets, [samples/](samples), or your own through `temtwin.add_sample(text)`.
[scenarios/](scenarios) are course labs with goals; a `v*` tag publishes binaries and the web page.

```
cargo test --release --workspace --exclude tem-view
pip install ./py pytest && pytest py/tests
```

Checked against the literature and abTEM in [validation/](validation). GPL-3.0-or-later.
