"""(n, m) of single-walled nanotubes from the twin's nanobeam diffraction, by the standard analysis (Liu & Qin 2005;
Jiang et al. 2007). Graphene's {10} reflections put layer lines at q = (n - m) k, p = (2m + n) k and s = p + q,
k = 1 / (sqrt3 pi D), its {11} at 2p - s and 2s - p: their heights give the chiral angle, tan = (2p - s) / (sqrt3 s).
The equator is J0^2(pi D R): its beading gives D. Navigation uses the sample's ground truth; only the pattern is
measured. Usage: python scripts/nbed_chirality.py [tubes]"""
import sys
import numpy as np
import temtwin
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks
from scipy.special import j0

A = 0.246  # graphene lattice constant, nm
temtwin.add_sample('''
name = "swcnt"
[[cnt]]
area = [[-50000, -50000], [50000, 50000]]
z = 0
density = 0.03
length = [3000, 0.2]
[[cnt.kind]]
weight = 1
d = [1.4, 0.25]
walls = [1, 1]
''')


def pattern(s, tube):
    """Parallel beam (C2 11.2) over the tube's middle, 0.25 m camera; the view re-centred against drift."""
    c = (np.array(tube["a"]) + np.array(tube["b"]))[:2] / 2
    s.update({"mode": 1, "cam.l": 0.25, "c2": 11.2, "exposure": 1.0, "screen.up": 1})
    go = c.copy()
    for _ in range(3):
        s.update({"stage.x": go[0], "stage.y": go[1]})
        s.step(1.0)
        go += c - [s.obs()["obs.view_x"], s.obs()["obs.view_y"]]
    s.step(1.0, 3)
    return s.image("screen")


def chirality(im, k0):
    """(n, m), D (nm), chiral angle (deg) and equator fit (0-1) from a pattern; k0: nm^-1 per pixel."""
    y, x = np.nonzero(im >= 0.9 * im.max())
    c = np.array([y.mean(), x.mean()])
    rr = np.hypot(*(np.indices(im.shape) - c[:, None, None])).astype(int)
    halo = np.array([np.median(im[rr == r]) for r in range(rr.max() + 1)])
    f = np.clip(im / np.maximum(halo[rr], 1e-3) - 1, -1, 5) * (rr < 165)  # lines over the halo, inside the band
    h, w = np.arange(-165, 165.1, 0.25), np.r_[-160:-8:2, 9:161:2]
    H, W = np.meshgrid(h, w, indexing="ij")
    axes = lambda t: (np.array([np.sin(t), np.cos(t)]), np.array([np.cos(t), -np.sin(t)]))
    def prof(t):
        e, u = axes(t)
        p = map_coordinates(f, [c[0] + H * u[0] + W * e[0], c[1] + H * u[1] + W * e[1]], order=1).mean(1)
        p = (p + p[::-1]) / 2
        return p - gaussian_filter1d(p, 24)
    sharp = lambda t: (prof(t)[np.abs(h) > 40] ** 2).sum()  # layer lines are sharp only when edge-on
    t0 = max(np.radians(np.arange(0, 180, 0.5)), key=sharp)
    th = max(t0 + np.radians(np.arange(-0.5, 0.51, 0.02)), key=sharp)
    P = prof(th)
    i, _ = find_peaks(P, prominence=0.1 * P[h > 20].max())
    i = i[(h[i] > 20) & (i < len(h) - 1)]
    a, b, cc = (np.log(np.maximum(P[i + d], 1e-9)) for d in (-1, 0, 1))
    pk = (h[i] + 0.125 * (a - cc) / np.minimum(a - 2 * b + cc, -1e-9)) * k0  # parabola vertices, nm^-1
    amp = dict(zip(pk, P[i]))
    near = lambda x: next((v for v in pk if abs(v - x) < 0.05), None)
    def support(p, s):  # the comb's lines found in the pattern
        lines = {p, s} | {near(x) for x in (s - p, 2 * p - s, 2 * s - p) if 0.65 < x < 5.1}
        return sum(amp[v] for v in lines if v is not None)
    p, s = max(((p, s) for s in pk if 3.95 <= s <= 4.8 for p in pk if 2.25 <= p <= s), key=lambda ps: support(*ps))
    e, _ = axes(th)
    ws = np.arange(25, 200, 0.5)
    R = ws * k0
    eq = sum(map_coordinates(im.astype(float), [c[0] + g * ws * e[0], c[1] + g * ws * e[1]], order=1) for g in (-1, 1))
    hp = lambda v: (v := v / gaussian_filter1d(v, 30) - 1) - v.mean()
    yv = hp(eq)
    corr = lambda d: yv @ (m := hp(j0(np.pi * d * R) ** 2 + 0.05 / (np.pi * d * R))) / np.sqrt((yv @ yv) * (m @ m))
    ds = np.arange(0.6, 4.0, 0.002)
    cs = np.array([corr(d) for d in ds])
    d = ds[cs.argmax()]
    D = lambda n, m: A * np.sqrt(n * n + n * m + m * m) / np.pi
    angle = lambda p, s: np.degrees(np.arctan((2 * p - s) / (np.sqrt(3) * s)))
    # The comb's lines, or an armchair's single line (p = s): the chirality agreeing best with the equator's D,
    # the chiral angle and s on the nominal scale.
    err = lambda n, m, p, s: (((D(n, m) - d) / (0.015 * d)) ** 2 + (angle(2 * m + n, 2 * n + m) - angle(p, s)) ** 2
                              + ((2 * n + m) / (np.sqrt(3) * np.pi * D(n, m) * s) - 1) ** 2 / 0.02 ** 2)
    nm, (p, s) = min((((n, m), ps) for ps in ((p, s), (s, s)) for n in range(4, 60) for m in range(n + 1)), key=lambda c: err(*c[0], *c[1]))
    ang = angle(p, s)
    return nm, d, ang, cs.max()


if __name__ == "__main__":
    s = temtwin.Sim(scene="swcnt", n=512, seed=3)
    tubes = [t for t in s.tubes(-30e-6, -30e-6, 30e-6, 30e-6) if t["bundle"] == 0][: int(sys.argv[1]) if len(sys.argv) > 1 else 20]
    right = seen = 0
    for t in tubes:
        im = pattern(s, t)
        nm, d, ang, fit = chirality(im, 1 / (im.shape[0] * s.obs()["obs.dx"] * 1e9))
        truth = tuple(t["walls"][0])
        if fit < 0.5:  # no equator: the tube is not in the selected area
            print(f"{str(truth):9} D {t['outer'] * 1e9:.3f} nm | no tube in view (fit {fit:.2f})")
            continue
        seen, right = seen + 1, right + (nm == truth)
        print(f"{str(truth):9} D {t['outer'] * 1e9:.3f} nm | measured {str(nm):9} D {d:.3f} nm, {ang:4.1f} deg, fit {fit:.2f}", "" if nm == truth else "WRONG")
    print(f"{right}/{seen} chiralities from diffraction ({len(tubes) - seen} tubes not in view)")
