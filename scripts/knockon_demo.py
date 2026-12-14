#!/usr/bin/env python3
"""One single-walled tube, suspended over a hole of the holey film, imaged before and after 1e6 and 1e7 e/A^2 at
80, 200 and 300 kV (ideal stage, so the view stays put; no hydrocarbon contamination, which would otherwise bury
the tube at these doses). Atoms go where the knock-on physics says; nothing else is injected.
Usage: scripts/knockon_demo.py <out.png>"""
import sys, zlib, struct, numpy as np, temtwin

R, PITCH = 500e-9, 1400e-9  # samples/cnt-mix.toml holes

def png(a, f):
    a = np.clip((a - np.percentile(a, 1)) / (np.percentile(a, 99) - np.percentile(a, 1) + 1e-9) * 255, 0, 255).astype(np.uint8)
    c = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    raw = b''.join(b'\x00' + r.tobytes() for r in a)
    head = struct.pack('>IIBBBBB', a.shape[1], a.shape[0], 8, 0, 0, 0, 0)
    open(f, 'wb').write(b'\x89PNG\r\n\x1a\n' + c(b'IHDR', head) + c(b'IDAT', zlib.compress(raw)) + c(b'IEND', b''))

def suspended(t):
    """A point of the tube at least 100 nm inside a hole, if any."""
    for f in np.linspace(0.05, 0.95, 200):
        p = [t['a'][i] + f * (t['b'][i] - t['a'][i]) for i in range(2)]
        u, v = [x - round(x / PITCH) * PITCH for x in p]
        if np.hypot(u, v) < R - 100e-9:
            return p

temtwin.add_sample(open('samples/cnt-mix.toml').read().replace('name = "cnt-mix"', 'name = "cnt-clean"').replace('contam = 2e-4', 'contam = 0'))
rows = []
for kv in (80e3, 200e3, 300e3):
    s = temtwin.Sim(scene='cnt-clean', n=256, seed=5, wander=0.0, backlash=0.0)
    t, p = next((t, p) for t in s.tubes(-6e-6, -6e-6, 6e-6, 6e-6)
                if t['bundle'] == 0 and len(t['walls']) == 1 and (p := suspended(t)))
    s.update({'ht': kv, 'stage.x': p[0], 'stage.y': p[1], 'screen.up': 1, 'mag': 5e5, 'obj.focus': -50e-9,
              'cond_ap.r': 150e-6, 'c2': 21.2, 'exposure': 10.0})
    s.step(1.0, 12)
    s.step(300.0)  # let the stage settle
    s.step(1.0, 11)
    frames, rate = [s.image('screen')], s.obs()['obs.dose_rate']
    for dose in (1e26, 9e26):  # to 1e6, then 1e7 e/A^2
        s.step(dose / rate)
        s.step(1.0, 11)
        frames.append(s.image('screen'))
    # Wall contrast: the profile across the tube, averaged along it, relative to the first frame.
    ang = np.arctan2(t['b'][1] - t['a'][1], t['b'][0] - t['a'][0])
    y, x = np.mgrid[:256, :256] - 128
    across = np.round(-x * np.sin(ang) + y * np.cos(ang)).astype(int) + 200
    prof = lambda f: np.bincount(across.ravel(), f.ravel(), 400) / np.maximum(np.bincount(across.ravel(), None, 400), 1)
    c = [prof(f)[150:250].std() for f in frames]
    print(f"{kv / 1e3:.0f} kV: tube {t['outer'] * 1e9:.2f} nm {t['walls'][0]}, {rate * 1e-20:.0f} e/A^2/s; wall contrast "
          f"after 1e6 and 1e7 e/A^2: {c[1] / c[0]:.2f}, {c[2] / c[0]:.2f}", file=sys.stderr)
    rows.append(np.hstack([(f - f.mean()) / f.std() for f in frames]))
png(np.vstack(rows), sys.argv[1])
