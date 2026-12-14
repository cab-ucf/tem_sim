#!/usr/bin/env python3
"""Dose price of stigmation: the Cramer-Rao bound on A1 (per axis) from one frame of an unknown amorphous
specimen, i.e. the Whittle information of its power spectrum, against the error of the baseline fit
(stig.py) at the same doses. From the twin at Lab 9's conditions and A1 = 0: K frames on each of S
specimen areas (seeds); noise spectrum from frame differences, signal from the rest; m summed frames
are one frame of m times the dose.
Usage: scripts/crb.py target/release/tem <outdir>"""
import os, subprocess, sys, numpy as np
from numpy.polynomial import chebyshev as ch
from stig import CS, a1, pgm

tem, out = sys.argv[1:3]
S, K, E = 8, 17, 0.2
toml = (f'scene = "a-c"\nn = 512\nsteps = {2 * K}\nevery = 2\n'
        f'[controls]\nmag = 2e5\n"obj.focus" = -500e-9\nc2 = 21.4\nexposure = {E}\n')
runs = []
for s in range(1, S + 1):
    os.makedirs(d := f'{out}/{s}', exist_ok=True)
    open(f'{d}/s.toml', 'w').write(toml)
    env = {**os.environ, 'SEED': str(s)}
    runs.append(subprocess.Popen([tem, f'{d}/s.toml', d], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env))
rows = [[l.split('\t') for l in p.communicate()[0].splitlines()] for p in runs]
o = dict(zip(rows[0][0], rows[0][2]))
dx, kv, c1 = (float(o[k]) for k in ('obs.dx', 'obs.kv', 'obs.defocus'))
d0, lam = float(o['obs.dose_rate']) * E * 1e-20, 12.2643e-10 / np.sqrt(kv * (1 + 0.97848e-6 * kv))
f = np.array([[pgm(f'{out}/{s + 1}/screen_{int(r[0]):05d}.pgm') for r in rs[2:]] for s, rs in enumerate(rows)])
f = (f - f.mean((2, 3), keepdims=True)) / f.std((2, 3), keepdims=True)

n = f.shape[-1]
y, x = np.mgrid[:n, :n] - n // 2
q = np.hypot(x, y)
r, k = q.astype(int), q / (n * dx)
chi = np.pi * lam * k ** 2 * c1 + np.pi / 2 * CS * lam ** 3 * k ** 4
rad = lambda a: np.bincount(r.ravel(), a.ravel()) / np.bincount(r.ravel())
psd = lambda a: (np.abs(np.fft.fftshift(np.fft.fft2(a), axes=(-2, -1))) ** 2).reshape(-1, n, n).mean(0)
noise = rad(psd(f[:, 1:] - f[:, :-1]) / 2)
sig = rad(psd(f)) - noise
# Signal = G(k) sin^2 chi + H(k), G and H smooth (envelopes; amplitude contrast and drift fill the zeros).
i, s2 = np.arange(4, n // 2), np.sin(chi[n // 2, n // 2:]) ** 2
v = ch.chebvander(i / (n / 2), 8)
c = np.linalg.lstsq(np.hstack([v * s2[i, None], v]), sig[i], rcond=None)[0]
G, H = (ch.chebval(q / (n / 2), cc) for cc in (c[:9], c[9:]))
res = sig[i] - np.hstack([v * s2[i, None], v]) @ c
print(f'signal model: rms residual {res.std() / sig[i].std():.2f} of the signal spread')

m = ((y > 0) | ((y == 0) & (x > 0))) & (q >= 4) & (q < n // 2)
ds = G * np.sin(2 * chi) * np.pi * lam * k ** 2 * (x ** 2 - y ** 2) / np.maximum(q, 1) ** 2
bound = lambda d: ((ds / np.maximum(G * np.sin(chi) ** 2 + H + noise[r] * d0 / d, 1e-30)) ** 2)[m].sum() ** -0.5
print(f'dose/frame (e/A^2)  CRB per axis (nm)  baseline rms (nm)  efficiency (CRB/rms)^2   [{S} areas]')
for j in 1, 2, 4, 8, 16:
    e = np.array([a1(fs[:j].sum(0), dx, kv, c1) for fs in f])
    rms = np.sqrt((e ** 2).mean())
    print(f'{j * d0:17.1f}  {bound(j * d0) * 1e9:17.2f}  {rms * 1e9:17.2f}  {(bound(j * d0) / rms) ** 2:9.2f}')
