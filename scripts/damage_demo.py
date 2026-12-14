#!/usr/bin/env python3
"""What the beam does, from the physics in the twin (nothing injected): each row is one specimen imaged fresh and
after a dose at 80 and 300 kV (rows 1-3: aberration-corrected FEG, 10 s frames) or after increasing dose (rows 4-5:
cryo lamella at 300 kV, stained section at 120 kV with an objective aperture). Under each 2D-material row, the
twin's ground truth: projected atom density in view. Same frame, ideal stage, no hydrocarbon contamination. Each frame is shown relative to its own
mean, scaled by the fresh frame's contrast. Usage: scripts/damage_demo.py <out.png>"""
import sys, zlib, struct, numpy as np, temtwin


def png(a, f):
    a = np.clip(a * 40 + 128, 0, 255).astype(np.uint8)
    c = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    raw = b''.join(b'\x00' + r.tobytes() for r in a)
    head = struct.pack('>IIBBBBB', a.shape[1], a.shape[0], 8, 0, 0, 0, 0)
    open(f, 'wb').write(b'\x89PNG\r\n\x1a\n' + c(b'IHDR', head) + c(b'IDAT', zlib.compress(raw)) + c(b'IEND', b''))


def clean(name):
    src = open(f'samples/{name}.toml').read().replace('contam = 2e-4', 'contam = 0')
    return temtwin.add_sample(src.replace(f'name = "{name}"', f'name = "{name}-clean"'))


CORRECTED = dict(cs=1e-6, de_ev=0.25)


def contrast_focus(kv, d):
    """Defocus giving the lattice spacing d a pi/2 phase shift (strong contrast with Cs ~ 0)."""
    lam = 12.2643e-10 / np.sqrt(kv * (1 + 0.97848e-6 * kv))
    return -d * d / (2 * lam)


def run(scene, kv, xy, mag, focus, doses, c2=21.2, ap=0.0, scope={}, exposure=1.0):
    """Frames before and after each cumulative dose (e/A^2); returns frames, dose rate."""
    s = temtwin.Sim(scene=scene, n=256, seed=5, wander=0.0, backlash=0.0, **scope)
    s.update({'ht': kv, 'stage.x': xy[0], 'stage.y': xy[1], 'screen.up': 1, 'mag': mag, 'obj.focus': focus,
              'cond_ap.r': 150e-6, 'c2': c2, 'exposure': exposure, 'cold_trap': 1, 'obj.ap': ap})
    s.step(exposure, 3)
    frames, truth, rate, done = [s.image('screen')], [s.image('truth')], s.obs()['obs.dose_rate'] * 1e-20, 0.0
    for d in doses:
        s.step((d - done) / rate)
        done = d
        s.step(exposure, 3)
        frames.append(s.image('screen'))
        truth.append(s.image('truth'))
    run.truth = truth
    return frames, rate


def norm(f, ref):
    return (f / f.mean() - 1) / (ref / ref.mean()).std()


rows = []
hole = (100e-9, 50e-9)  # in a hole (500 nm radius, 1400 nm lattice through the origin): suspended sheet
for name, dose, d in [('mos2', 1e6, 0.274e-9), ('graphene', 3e6, 0.213e-9)]:
    sc, row, atoms = clean(name), [], []
    for kv in (80e3, 300e3):
        f, rate = run(sc, kv, hole, 5e5, contrast_focus(kv, d), [dose], scope=CORRECTED, exposure=10.0)
        t = run.truth
        row += [norm(f[0], f[0])] * (not row) + [norm(f[1], f[0])]
        atoms += [norm(t[0], t[0])] * (not atoms) + [(t[1] / t[0].mean() - 1) / (t[0] / t[0].mean()).std()]
        print(f"{name} {kv / 1e3:.0f} kV, {dose:.0e} e/A^2 at {rate:.0f} e/A^2/s: {t[1].sum() / t[0].sum():.3f} of the atoms in view left; "
              f"image contrast {f[1].std() / f[1].mean() / (f[0].std() / f[0].mean()):.2f}x the fresh frame", file=sys.stderr)
    rows += [np.hstack(row), np.hstack(atoms) / 3]
film = temtwin.add_sample('name = "a-c-10"\n[[part]]\nbox = [[-3000, -3000, 0], [3000, 3000, 10]]\n'
                          'amorphous = [[6, 100]]\nstructure = "carbon"\nknock_on = "a-c"\n')
row = []
for kv in (80e3, 300e3):  # a bare 10 nm amorphous carbon film
    f, rate = run(film, kv, (0.0, 0.0), 5e5, contrast_focus(kv, 0.4e-9), [1e8], scope=CORRECTED, exposure=10.0)
    row += [norm(f[0], f[0])] * (not row) + [norm(f[1], f[0])]
    print(f"a-C film {kv / 1e3:.0f} kV, 1e8 e/A^2: mean intensity {f[1].mean() / f[0].mean():.3f}x", file=sys.stderr)
rows.append(np.hstack(row))
for scene, kv, ap in (('fibroblast', 300e3, 0.0), ('fibroblast-rt', 120e3, 10e-3)):  # nucleus; stained: 120 kV, aperture
    f, rate = run(scene, kv, (-1.0e-6, 1.5e-6), 3e4, -3e-6, [60.0, 300.0], c2=21.6, ap=ap)
    print(f"{scene}: {rate:.1f} e/A^2/s; mean intensity after 60 and 300 e/A^2: "
          f"{f[1].mean() / f[0].mean():.3f}x, {f[2].mean() / f[0].mean():.3f}x; contrast {f[1].std() / f[1].mean() / (f[0].std() / f[0].mean()):.2f}x, {f[2].std() / f[2].mean() / (f[0].std() / f[0].mean()):.2f}x", file=sys.stderr)
    rows.append(np.hstack([(x / f[0].mean() - 1) / (f[0] / f[0].mean()).std() for x in f]))
png(np.vstack(rows), sys.argv[1])
