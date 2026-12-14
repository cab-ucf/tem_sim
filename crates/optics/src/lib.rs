//! Electron-optical primitives: constants, reciprocal grid, 2D FFT, wave aberration
//! function (Krivanek complex notation), partial-coherence envelopes.
use num_complex::Complex;
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

pub type C32 = Complex<f32>;
pub type C64 = Complex<f64>;

pub const H: f64 = 6.626_070_15e-34;
pub const ME: f64 = 9.109_383_7e-31;
pub const QE: f64 = 1.602_176_634e-19;
pub const CL: f64 = 299_792_458.0;

/// Relativistic wavelength (m) at accelerating voltage `v` (V).
pub fn wavelength(v: f64) -> f64 {
    H / (2.0 * ME * QE * v * (1.0 + QE * v / (2.0 * ME * CL * CL))).sqrt()
}

/// Interaction constant (rad V^-1 m^-1): phase = sigma * projected potential.
pub fn sigma(v: f64) -> f64 {
    TAU * ME * (1.0 + QE * v / (ME * CL * CL)) * QE * wavelength(v) / (H * H)
}

/// Extended Scherzer defocus (m), Krivanek sign (negative = underfocus).
pub fn scherzer(cs: f64, v: f64) -> f64 {
    -1.2 * (cs * wavelength(v)).sqrt()
}

/// Square real-space grid; FFT layout is unshifted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub n: usize,
    pub dx: f64,
}

impl Grid {
    pub fn freq(&self, i: usize) -> f64 {
        let (n, i) = (self.n as i64, i as i64);
        (if i < (n + 1) / 2 { i } else { i - n }) as f64 / (self.n as f64 * self.dx)
    }
    pub fn dk(&self) -> f64 {
        1.0 / (self.n as f64 * self.dx)
    }
    pub fn kmax(&self) -> f64 {
        0.5 / self.dx
    }
    /// `f(kx, ky)` over the grid, row-major (y, x).
    pub fn kmap<T: Send>(&self, f: impl Fn(f64, f64) -> T + Sync) -> Vec<T> {
        let n = self.n;
        (0..n * n).into_par_iter().map(|i| f(self.freq(i % n), self.freq(i / n))).collect()
    }
}

/// Grids that depend only on their inputs (scattering kernels, propagators), built once and shared: a bake
/// renders in chunks and every chunk asked for the same ones. `key` must cover every input.
pub fn memo<T: Send + Sync + 'static>(key: u64, f: impl FnOnce() -> T) -> Arc<T> {
    use std::{any::Any, collections::HashMap, sync::Mutex};
    type Cache = HashMap<(std::any::TypeId, u64), Arc<dyn Any + Send + Sync>>;
    static CACHE: Mutex<Option<Cache>> = Mutex::new(None);
    let k = (std::any::TypeId::of::<T>(), key);
    if let Some(v) = CACHE.lock().unwrap().get_or_insert_with(HashMap::new).get(&k) {
        return v.clone().downcast().unwrap();
    }
    let v = Arc::new(f());
    let mut c = CACHE.lock().unwrap();
    let c = c.get_or_insert_with(HashMap::new);
    if c.len() >= 64 {
        c.clear();
    }
    c.insert(k, v.clone());
    v
}

/// Hash of the bits of some numbers, for `memo` keys.
pub fn key(xs: &[f64]) -> u64 {
    xs.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x.to_bits()).wrapping_mul(0x100_0000_01b3))
}

pub struct Fft2 {
    n: usize,
    fwd: Arc<dyn Fft<f32>>,
    inv: Arc<dyn Fft<f32>>,
}

impl Fft2 {
    pub fn new(n: usize) -> Self {
        let mut p = FftPlanner::<f32>::new();
        Self { n, fwd: p.plan_fft_forward(n), inv: p.plan_fft_inverse(n) }
    }
    pub fn n(&self) -> usize {
        self.n
    }
    /// Rows, transpose into scratch, rows again, transpose back (scaled on the way). The transposes are tiled and
    /// parallel; the scratch is the calling thread's own, kept between calls (no allocation, no page faults).
    fn run(&self, a: &mut [C32], f: &Arc<dyn Fft<f32>>, scale: f32) {
        // Taken out of the slot while in use: rayon may run another transform on this thread meanwhile (it then
        // finds the slot empty and allocates its own).
        thread_local!(static SCRATCH: std::cell::Cell<Vec<C32>> = const { std::cell::Cell::new(Vec::new()) });
        let n = self.n;
        let mut t = SCRATCH.take();
        t.resize(n * n, C32::default());
        rows(a, f, n, |_, _| ());
        transpose_into(a, &mut t, n, 1.0);
        rows(&mut t, f, n, |_, _| ());
        transpose_into(&t, a, n, scale);
        SCRATCH.set(t);
    }
    pub fn forward(&self, a: &mut [C32]) {
        self.run(a, &self.fwd, 1.0)
    }
    pub fn inverse(&self, a: &mut [C32]) {
        self.run(a, &self.inv, 1.0 / (self.n * self.n) as f32)
    }
    /// Forward transform of `a` into `out` with the spectrum transposed (out[kx * n + ky]); `a` is clobbered. With
    /// `inverse_t` a filter round trip costs two transposes, not four: filters only need building transposed.
    pub fn forward_t(&self, a: &mut [C32], out: &mut [C32]) {
        let n = self.n;
        rows(a, &self.fwd, n, |_, _| ());
        transpose_into(a, out, n, 1.0);
        rows(out, &self.fwd, n, |_, _| ());
    }
    /// Inverse of a transposed spectrum `a` into `out`, normal layout; `a` is clobbered.
    pub fn inverse_t(&self, a: &mut [C32], out: &mut [C32]) {
        let n = self.n;
        rows(a, &self.inv, n, |_, _| ());
        transpose_into(a, out, n, 1.0 / (n * n) as f32);
        rows(out, &self.inv, n, |_, _| ());
    }
    /// `a` <- inverse(filter x forward(a)), the filter applied by `f(row, spectrum row)` in the transposed layout
    /// `forward_t` leaves: the middle forward and inverse row transforms and the filter run as one pass, each row
    /// while it is in cache. `t` is scratch.
    pub fn filter_t(&self, a: &mut [C32], t: &mut [C32], f: impl Fn(usize, &mut [C32]) + Sync) {
        let n = self.n;
        rows(a, &self.fwd, n, |_, _| ());
        transpose_into(a, t, n, 1.0);
        let inv = &self.inv;
        rows(t, &self.fwd, n, |i, r| {
            f(i, r);
            inv.process(r);
        });
        transpose_into(t, a, n, 1.0 / (n * n) as f32);
        rows(a, &self.inv, n, |_, _| ());
    }
}

/// Every row of `a` transformed by `f`, then `then(row, it)`, in parallel; each task keeps its own FFT scratch.
fn rows(a: &mut [C32], f: &Arc<dyn Fft<f32>>, n: usize, then: impl Fn(usize, &mut [C32]) + Sync) {
    let len = f.get_inplace_scratch_len();
    a.par_chunks_mut(n).enumerate().for_each_init(|| vec![C32::default(); len], |s, (i, r)| {
        f.process_with_scratch(r, s);
        then(i, r);
    });
}

/// dst = scale * src^T (n x n), in 32 x 32 tiles through a stack buffer: every read and every write is a contiguous
/// 256-byte run. Parallel over bands of 32 output rows.
fn transpose_into(src: &[C32], dst: &mut [C32], n: usize, scale: f32) {
    const B: usize = 32;
    dst.par_chunks_mut(n * B).enumerate().for_each(|(bi, band)| {
        let (i0, rows) = (bi * B, band.len() / n);
        let mut tile = [[C32::default(); B]; B];
        for j0 in (0..n).step_by(B) {
            let cols = B.min(n - j0);
            for (jj, row) in tile.iter_mut().enumerate().take(cols) {
                row[..rows].copy_from_slice(&src[(j0 + jj) * n + i0..][..rows]);
            }
            for r in 0..rows {
                let out = &mut band[r * n + j0..][..cols];
                for (jj, o) in out.iter_mut().enumerate() {
                    *o = tile[jj][r] * scale;
                }
            }
        }
    });
}

/// Move zero frequency to the center (even n).
pub fn fftshift<T: Copy>(a: &[T], n: usize) -> Vec<T> {
    let h = n / 2;
    (0..n * n).map(|i| a[((i / n + h) % n) * n + (i % n + h) % n]).collect()
}

/// Axial aberrations, Krivanek notation, SI units. Complex coefficients carry azimuth.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Aberr {
    pub c1: f64,
    pub a1: C64,
    pub b2: C64,
    pub a2: C64,
    pub c3: f64,
}

impl Aberr {
    /// chi(omega) (rad) for complex scattering angle omega = lambda (kx + i ky).
    pub fn chi(&self, w: C64, lambda: f64) -> f64 {
        let wb = w.conj();
        let r2 = w.norm_sqr();
        let s = 0.5 * self.c1 * r2
            + (0.5 * self.a1 * wb * wb).re
            + (self.b2 * w * wb * wb / 3.0).re
            + (self.a2 * wb * wb * wb / 3.0).re
            + 0.25 * self.c3 * r2 * r2;
        TAU / lambda * s
    }
}

/// Live (per-frame) imaging state of the objective.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Imaging {
    pub kv: f64,
    pub ab: Aberr,
    /// Beam tilt (rad), complex x + iy.
    pub tilt: C64,
    /// Objective aperture semi-angle (rad), 0 = none.
    pub obj_ap: f64,
    /// Objective aperture centre (rad from the optical axis): displaced-aperture dark field.
    pub ap_off: C64,
    /// rms illumination divergence (rad).
    pub alpha_s: f64,
    /// rms focal spread (m) = Cc * rms(dE/E).
    pub focal_spread: f64,
}

impl Imaging {
    /// Average intensities over Gaussian defocus, not amplitudes: beams interfere with weight exp(-(u - v)^2 / 2),
    /// u = pi lambda Delta (|k + t|^2 - |t|^2) the temporal envelope's argument. That kernel is a sum over ring bands,
    /// exp(-(u - v)^2 / 2) ~ sum_s e^-(u - s)^2 e^-(v - s)^2, s every 0.75: one coherent image per band, exact to
    /// 2 e^(-pi^2 / 2 0.75^2) ~ 5e-4 at any spread, normalised so every beam keeps its intensity. Spatial coherence
    /// keeps its quasi-coherent envelope.
    /// `preview` (while a control moves): two images, the quasi-coherent one and what each beam's envelope takes
    /// from it. Exact against the central beam and around each ring; intensity kept.
    pub fn intensity(&self, spectrum: &[C32], g: Grid, fft: &Fft2, preview: bool) -> Vec<f32> {
        // Transfer functions depend on the optics only, not on the specimen: a panning view reuses them.
        let id = |tag: f64| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            format!("{self:?}{g:?}{tag}").hash(&mut h);
            h.finish()
        };
        let base = memo(id(1.0), || Self { focal_spread: 0.0, ..*self }.transfer(&g));
        let l = wavelength(self.kv);
        let u = memo(id(2.0), || g.kmap(|x, y| PI * l * self.focal_spread * (x * x + y * y + 2.0 * (x * self.tilt.re + y * self.tilt.im) / l)));
        let mut image = vec![0f32; spectrum.len()];
        let mut add = |w: &(dyn Fn(usize) -> f64 + Sync)| {
            let mut wave: Vec<C32> = spectrum.par_iter().zip(base.par_iter()).enumerate().map(|(i, (p, t))| p * t * w(i) as f32).collect();
            fft.inverse(&mut wave);
            image.par_iter_mut().zip(wave).for_each(|(i, w)| *i += w.norm_sqr());
        };
        if self.focal_spread == 0.0 {
            add(&|_| 1.0);
        } else if preview {
            add(&|i| (-u[i] * u[i] / 2.0).exp());
            add(&|i| (1.0 - (-u[i] * u[i]).exp()).sqrt());
        } else {
            let beam = |i: usize| (spectrum[i] * base[i]).norm_sqr() as f64;
            let total: f64 = (0..u.len()).map(beam).sum();
            let (lo, hi) = (0..u.len()).filter(|&i| beam(i) > 1e-12 * total).fold((f64::MAX, f64::MIN), |(a, b), i| (a.min(u[i]), b.max(u[i])));
            if lo <= hi {
                let s: Vec<f64> = (((lo - 2.5) / 0.75).floor() as i64..=((hi + 2.5) / 0.75).ceil() as i64).map(|j| j as f64 * 0.75).collect();
                let norm: Vec<f64> = u.par_iter().map(|&u| s.iter().map(|&s| (-2.0 * (u - s) * (u - s)).exp()).sum::<f64>().sqrt()).collect();
                for &s in &s {
                    add(&|i| if norm[i] > 0.0 { (-(u[i] - s) * (u[i] - s)).exp() / norm[i] } else { 0.0 });
                }
            }
        }
        image
    }

    /// Transfer function. Beam tilt enters exactly as chi(omega + tau): tilt-induced coma,
    /// astigmatism, defocus and image shift all emerge (coma-free / rotation-center alignment).
    /// Envelopes are taken relative to the (tilted) central beam, so T(0) = 1 and tilted
    /// illumination shows the anisotropic achromatic circle:
    /// spatial exp(-1/2 (alpha/lambda)^2 |grad chi(w) - grad chi(0)|^2), temporal exp(-1/2 (pi lambda Delta (|k+t|^2 - |t|^2))^2).
    pub fn transfer(&self, g: &Grid) -> Vec<C32> {
        let l = wavelength(self.kv);
        let (t, ab) = (self.tilt, self.ab);
        let chi = move |w: C64| ab.chi(w + t, l);
        let h = 1e-3 * l * g.kmax();
        let (hx, hy) = (C64::new(h, 0.0), C64::new(0.0, h));
        let grad = |w: C64| C64::new(chi(w + hx) - chi(w - hx), chi(w + hy) - chi(w - hy)) * (l / (2.0 * h));
        let (c0, g0) = (chi(C64::default()), grad(C64::default()));
        let ks = (self.alpha_s / l).powi(2);
        g.kmap(|kx, ky| {
            let w = C64::new(kx * l, ky * l);
            if self.obj_ap > 0.0 && (w + t - self.ap_off).norm() > self.obj_ap {
                return C32::default();
            }
            let d = ((w + t).norm_sqr() - t.norm_sqr()) / (l * l);
            let env = (-0.5 * ks * (grad(w) - g0).norm_sqr() - 0.5 * (PI * l * self.focal_spread * d).powi(2)).exp();
            C32::from_polar(env as f32, -(chi(w) - c0) as f32)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants() {
        assert!((wavelength(300e3) / 1.9687e-12 - 1.0).abs() < 1e-3);
        assert!((wavelength(200e3) / 2.5079e-12 - 1.0).abs() < 1e-3);
        assert!((sigma(300e3) / 6.526e6 - 1.0).abs() < 2e-3); // 6.526e-4 rad/(V A)
    }

    #[test]
    fn fft_roundtrip() {
        let f = Fft2::new(16);
        let a: Vec<C32> = (0..256).map(|i| C32::new((i as f32).sin(), (i % 7) as f32)).collect();
        let mut b = a.clone();
        f.forward(&mut b);
        f.inverse(&mut b);
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).norm() < 1e-4));
    }

    #[test]
    fn ctf_zero_is_analytic() {
        // Cs = 0: first zero of sin(chi) at k1 = 1/sqrt(lambda |C1|).
        let (v, c1) = (300e3, -200e-9);
        let g = Grid { n: 256, dx: 0.1e-9 };
        let im = Imaging { kv: v, ab: Aberr { c1, ..Default::default() }, tilt: C64::default(), obj_ap: 0.0, ap_off: C64::default(), alpha_s: 0.0, focal_spread: 0.0 };
        let tf = im.transfer(&g);
        let k1 = 1.0 / (wavelength(v) * c1.abs()).sqrt();
        let i = (k1 / g.dk()).round() as usize;
        assert!((tf[i].arg().abs() - std::f32::consts::PI).abs() < 0.2);
    }

    #[test]
    fn tilted_envelope_keeps_central_beam() {
        let g = Grid { n: 32, dx: 0.05e-9 };
        let im = Imaging { kv: 200e3, ab: Aberr { c1: -60e-9, c3: 1e-3, ..Default::default() }, tilt: C64::new(10e-3, 0.0), obj_ap: 0.0, ap_off: C64::default(), alpha_s: 5e-4, focal_spread: 4e-9 };
        assert!((im.transfer(&g)[0].norm() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn axial_coma_matches_polar_c21_convention() {
        let (alpha, phi, azimuth, b2, l) = (0.012_f64, 0.7_f64, 0.2_f64, 2e-6, wavelength(200e3));
        let ab = Aberr { b2: C64::from_polar(b2, azimuth), ..Default::default() };
        let expected = TAU / l * b2 * alpha.powi(3) * (phi - azimuth).cos() / 3.0;
        assert!((ab.chi(C64::from_polar(alpha, phi), l) - expected).abs() < 1e-12);
    }

    #[test]
    fn defocus_ensemble_matches_gaussian_two_wave_interference() {
        let g = Grid { n: 32, dx: 0.1e-9 };
        let fft = Fft2::new(g.n);
        for spread in [0.0, 5e-9, 40e-9] {
            let im = Imaging { kv: 200e3, ab: Aberr::default(), tilt: C64::default(), obj_ap: 0.0, ap_off: C64::default(), alpha_s: 0.0, focal_spread: spread };
            for equal_radius in [false, true] {
                let mut p = vec![C32::default(); g.n * g.n];
                let (a, b) = (if equal_radius { g.n - 10 } else { 0 }, 10);
                p[a] = C32::new((g.n * g.n) as f32 / 2.0_f32.sqrt(), 0.0);
                p[b] = p[a];
                let image = im.intensity(&p, g, &fft, false);
                let damp = (-0.5 * (PI * wavelength(im.kv) * spread * (g.freq(b).powi(2) - g.freq(a).powi(2))).powi(2)).exp();
                for (i, &v) in image.iter().enumerate() {
                    let expected = 1.0 + damp * (TAU * (g.freq(b) - g.freq(a)) * (i % g.n) as f64 * g.dx).cos();
                    assert!((v as f64 - expected).abs() < 3e-5, "spread={spread}, equal={equal_radius}: {v} vs {expected}");
                }
                assert!((image.iter().sum::<f32>() / image.len() as f32 - 1.0).abs() < 2e-6);
            }
        }
    }

    #[test]
    fn defocus_ensemble_converges_for_strong_scattering_and_large_spread() {
        // A strong random object over the whole band, tilted beam; spread 40 nm puts ~20 rad at the grid's edge.
        // Reference: the coherent image averaged over 1601 defocus values.
        let (g, fft) = (Grid { n: 64, dx: 0.05e-9 }, Fft2::new(64));
        let mut seed = 1u64;
        let mut p: Vec<C32> = (0..g.n * g.n).map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            C32::from_polar(1.0, (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0)
        }).collect();
        fft.forward(&mut p);
        let im = Imaging { kv: 200e3, ab: Aberr { c1: -50e-9, c3: 1e-3, ..Default::default() }, tilt: C64::new(3e-3, -1e-3), obj_ap: 0.0, ap_off: C64::default(), alpha_s: 0.0, focal_spread: 40e-9 };
        let mut want = vec![0f64; g.n * g.n];
        for j in -800..=800 {
            let x = j as f64 / 100.0;
            let at = Imaging { ab: Aberr { c1: im.ab.c1 + x * im.focal_spread, ..im.ab }, focal_spread: 0.0, ..im };
            let w = (-x * x / 2.0).exp() / 100.0 / TAU.sqrt();
            want.iter_mut().zip(at.intensity(&p, g, &fft, false)).for_each(|(a, v)| *a += w * v as f64);
        }
        let err = |v: Vec<f32>| v.iter().zip(&want).map(|(&v, w)| (v as f64 - w).abs()).fold(0.0, f64::max);
        let mean = |v: &[f32]| v.iter().map(|&v| v as f64).sum::<f64>() / v.len() as f64;
        assert!(err(im.intensity(&p, g, &fft, false)) < 1e-3, "ensemble off by {}", err(im.intensity(&p, g, &fft, false)));
        let preview = im.intensity(&p, g, &fft, true);
        assert!((mean(&preview) / (want.iter().sum::<f64>() / want.len() as f64) - 1.0).abs() < 1e-5, "preview keeps the intensity");
    }
}
