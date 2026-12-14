#!/usr/bin/env python3
"""Baseline agent for scenarios/09-bench-stig.toml: fit each frame's Thon rings for A1 (CTF matching at
the console's defocus and the spec-sheet Cs), cancel it with the stigmator until the fit is noise, then
blank the beam while the goal holds.
Usage: SEED=3 scripts/stig.py target/release/tem scenarios/09-bench-stig.toml <outdir>"""
import subprocess, sys, numpy as np

CS = 1e-3  # the instrument's spherical aberration (m), from its spec sheet
NOISE = 3e-9  # a fit this small is noise: leave the stigmator, blank the beam, let the goal hold

def pgm(f):
    b = open(f, 'rb').read().split(b'\n', 3)
    w, h = map(int, b[1].split())
    return np.frombuffer(b[3], np.uint8).reshape(h, w).astype(float)

def a1(im, dx, kv, c1):
    n, lam = len(im), 12.2643e-10 / np.sqrt(kv * (1 + 0.97848e-6 * kv))
    p = np.abs(np.fft.fftshift(np.fft.fft2(im - im.mean()))) ** 2
    y, x = np.mgrid[:n, :n] - n // 2
    q = np.hypot(x, y)
    r, m = q.astype(int), (q > 10) & (q < n // 5) & (y > 0)
    i = np.arange(10, n // 5)
    bg = np.polyfit(i, np.log(np.bincount(r.ravel(), p.ravel())[i] / np.bincount(r.ravel())[i]), 4)
    b = p[m] / np.exp(np.polyval(bg, q[m])) - 1
    k2, c, s = (q[m] / (n * dx)) ** 2, (x[m] ** 2 - y[m] ** 2) / q[m] ** 2, 2 * x[m] * y[m] / q[m] ** 2
    e = np.zeros(2)
    for h in 300e-9, 30e-9, 3e-9:
        g = e + np.stack(np.meshgrid(*[np.linspace(-h, h, 21)] * 2), -1).reshape(-1, 2)
        e = g[np.argmax([-(np.cos(2 * np.pi * lam * k2 * (c1 + u * c + v * s + CS * lam ** 2 * k2 / 2)) * b).sum() for u, v in g])]
    return e

if __name__ == '__main__':
    cmd, out = sys.argv[1:], sys.argv[-1]
    tem = subprocess.Popen(cmd + ['-'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    keys, stig, say = tem.stdout.readline().split(), np.zeros(2), lambda s: print(s, file=tem.stdin, flush=True)
    for line in tem.stdout:
        o = dict(zip(keys, line.split()))
        e = a1(pgm(f"{out}/screen_{int(o['step']):05d}.pgm"), *(float(o[k]) for k in ('obs.dx', 'obs.kv', 'obs.defocus')))
        print(f"t {o['t']} s  A1 fit {e[0] * 1e9:+.1f} {e[1] * 1e9:+.1f} nm", file=sys.stderr)
        if np.hypot(*e) < NOISE:
            say('beam.blank 1'), say('')
            break
        stig -= e
        say(f'obj.stig_x {stig[0]} obj.stig_y {stig[1]}')
    tem.stdin.close()
    tem.wait()
