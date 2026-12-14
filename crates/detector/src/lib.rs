//! Pixelated electron detector: signal through the MTF, shot noise at DQE(0) through its own noise spectrum,
//! so DQE falls with frequency as measured (McMullan et al. 2014). Shared by TEM/SEM/STEM twins.
use rayon::prelude::*;
use std::f64::consts::PI;
use tem_optics::{C32, Fft2, Grid};
use twin_core::Rng;

/// Integrate expected counts before sampling the detector once per completed exposure.
/// A slow renderer may skip readouts, but it must not speed up the acquisition clock.
#[derive(Default)]
pub struct Acquisition {
    /// Expected counts of the exposure so far.
    pub sum: Vec<f32>,
    pub elapsed: f64,
    pub frames: u64,
}

impl Acquisition {
    /// Forget all but the last `t` seconds of the exposure so far and start counting frames again (a live view
    /// following a turned control: what it shows is no older than `t`).
    pub fn keep(&mut self, t: f64) {
        if self.elapsed > t {
            let k = (t / self.elapsed) as f32;
            self.sum.iter_mut().for_each(|s| *s *= k);
            self.elapsed = t;
        }
        self.frames = 0;
    }

    pub fn integrate(&mut self, rate: &[f32], mut dt: f64, duration: f64) -> Option<Vec<f32>> {
        assert!(dt.is_finite() && dt >= 0.0 && duration.is_finite() && duration > 0.0);
        if self.sum.len() != rate.len() {
            self.sum = vec![0.0; rate.len()];
            self.elapsed = 0.0;
        }
        let take = dt.min((duration - self.elapsed).max(0.0));
        self.sum.iter_mut().zip(rate).for_each(|(s, r)| *s += *r * take as f32);
        self.elapsed += take;
        dt -= take;
        if self.elapsed < duration * (1.0 - 1e-10) {
            return None;
        }
        let extra = (dt / duration).floor() as u64;
        let frame = if extra == 0 { self.sum.clone() } else { rate.iter().map(|r| r * duration as f32).collect() };
        self.frames += 1 + extra;
        self.elapsed = (dt - extra as f64 * duration).max(0.0);
        self.sum.iter_mut().zip(rate).for_each(|(s, r)| *s = *r * self.elapsed as f32);
        Some(frame)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Detector {
    pub dqe0: f64,
    /// Gaussian MTF width (cycles/px) on top of pixel sinc.
    pub nu0: f64,
    /// Read noise and full well, in incident electrons per pixel.
    pub read: f64,
    pub full: f64,
    /// Fraction of the shot-noise power left unblurred: NNPS(f) = (1 - white) MTF^2 + white, so
    /// DQE(f) = DQE(0) MTF^2 / NNPS(f). Counting detectors ~1 (each electron counted once); a scintillator CCD
    /// spreads most of each electron's light like the signal, plus aliased and secondary noise (~0.2).
    pub white: f64,
}

impl Detector {
    pub const DIRECT: Self = Self { dqe0: 0.8, nu0: 0.7, read: 0.0, full: f64::INFINITY, white: 1.0 };
    pub const CCD: Self = Self { dqe0: 0.4, nu0: 0.25, read: 0.5, full: 1e4, white: 0.2 };

    pub fn mtf(&self, n: usize) -> Vec<f32> {
        let sinc = |x: f64| if x == 0.0 { 1.0 } else { (PI * x).sin() / (PI * x) };
        Grid { n, dx: 1.0 }.kmap(|u, v| (sinc(u) * sinc(v) * (-(u * u + v * v) / (self.nu0 * self.nu0)).exp()) as f32)
    }

    /// `mean`: incident electrons per pixel; `mtf`: [`Self::mtf`] (cached by the caller); `smear`: image motion (px).
    /// Returns the recorded frame in incident-electron units: motion blur, signal through the MTF, shot noise at
    /// DQE(0) through the noise spectrum, read noise, full well.
    pub fn expose(&self, mean: &[f32], mtf: &[f32], smear: [f64; 2], seed: u64, fft: &Fft2) -> Vec<f32> {
        let (n, q) = (fft.n(), self.dqe0);
        let mut m: Vec<C32> = mean.iter().map(|&x| C32::new(x, 0.0)).collect();
        fft.forward(&mut m);
        if smear[0].hypot(smear[1]) > 0.3 {
            let sinc = |x: f64| if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
            m.par_iter_mut().zip(Grid { n, dx: 1.0 }.kmap(|u, v| sinc(PI * (u * smear[0] + v * smear[1])) as f32)).for_each(|(a, s)| *a *= s);
        }
        let mut blurred = m.clone();
        fft.inverse(&mut blurred);
        // Zero-mean shot noise, variance mean / DQE(0) per pixel.
        let mut a = vec![C32::default(); n * n];
        a.par_chunks_mut(n).zip(blurred.par_chunks(n)).enumerate().for_each(|(j, (o, m))| {
            let mut r = Rng::hash(seed, j as i64, 7);
            o.iter_mut().zip(m).for_each(|(o, m)| { let m = m.re.max(0.0) as f64; o.re = (r.poisson(m * q) / q - m) as f32 });
        });
        fft.forward(&mut a);
        let w = self.white as f32;
        a.par_iter_mut().zip(&m).zip(mtf).for_each(|((a, m), t)| *a = m * t + *a * ((1.0 - w) * t * t + w).sqrt());
        fft.inverse(&mut a);
        a.par_chunks_mut(n).enumerate().for_each(|(j, row)| {
            let mut r = Rng::hash(seed, j as i64, 11);
            // MTF filtering of a near-saturated spot rings; real counts never go below the read-noise floor.
            row.iter_mut().for_each(|c| c.re = (c.re + (self.read * r.normal()) as f32).clamp(-4.0 * self.read as f32, self.full as f32));
        });
        a.into_iter().map(|c| c.re).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_mean_and_is_deterministic() {
        let (n, fft) = (64, Fft2::new(64));
        let m = vec![100.0; n * n];
        let a = Detector::CCD.expose(&m, &Detector::CCD.mtf(fft.n()), [0.0; 2], 3, &fft);
        assert_eq!(a, Detector::CCD.expose(&m, &Detector::CCD.mtf(fft.n()), [0.0; 2], 3, &fft));
        let mu = a.iter().sum::<f32>() / (n * n) as f32;
        assert!((mu / 100.0 - 1.0).abs() < 0.01);
    }

    #[test]
    fn dqe_falls_with_frequency_as_the_noise_spectrum_says() {
        // Flat field: the noise power per frequency band matches mean / DQE(0) x NNPS(f) + read^2, so
        // DQE(f) = DQE(0) MTF^2 / ((1 - white) MTF^2 + white).
        let (n, m) = (64, 200.0f32);
        let (fft, g) = (Fft2::new(n), Grid { n, dx: 1.0 });
        for d in [Detector::CCD, Detector::DIRECT] {
            let mtf = d.mtf(n);
            let (mut got, mut want) = ([0.0f64; 4], [0.0f64; 4]);
            for s in 0..60 {
                let f = d.expose(&vec![m; n * n], &mtf, [0.0; 2], s, &fft);
                let mu = f.iter().sum::<f32>() / (n * n) as f32;
                let mut a: Vec<C32> = f.iter().map(|&x| C32::new(x - mu, 0.0)).collect();
                fft.forward(&mut a);
                for i in 1..n * n {
                    let (b, t) = ((g.freq(i % n).hypot(g.freq(i / n)) * 8.0) as usize, mtf[i] as f64);
                    if b < 4 {
                        got[b] += a[i].norm_sqr() as f64 / (n * n) as f64;
                        want[b] += m as f64 / d.dqe0 * ((1.0 - d.white) * t * t + d.white) + d.read * d.read;
                    }
                }
            }
            for b in 0..4 { assert!((got[b] / want[b] - 1.0).abs() < 0.1, "white {} band {b}: {:.3}", d.white, got[b] / want[b]); }
        }
        let t = Detector::CCD.mtf(64)[16] as f64; // half Nyquist along x
        let ccd = Detector::CCD.dqe0 * t * t / ((1.0 - Detector::CCD.white) * t * t + Detector::CCD.white);
        assert!(ccd < 0.2 && ccd > 0.1, "CCD DQE at half Nyquist {ccd:.3}");
    }

    #[test]
    fn exposure_integrates_changes_and_carries_time() {
        let mut a = Acquisition::default();
        assert!(a.integrate(&[100.0], 0.4, 1.0).is_none());
        assert_eq!(a.integrate(&[0.0], 0.6, 1.0), Some(vec![40.0]));
        assert_eq!(a.integrate(&[100.0], 2.25, 1.0), Some(vec![100.0]));
        assert_eq!(a.frames, 3);
        assert!((a.elapsed - 0.25).abs() < 1e-12);
        assert_eq!(a.integrate(&[0.0], 0.75, 1.0), Some(vec![25.0]));
    }
}
