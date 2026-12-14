//! Magnetization and the phase it gives the beam (Aharonov-Bohm): phi(k) = i (mu0 / Phi0) (Mx ky - My kx) / k^2 over
//! the projected in-plane magnetization (A), Phi0 = h / e (Mansuripur 1991; Beleggia & Zhu 2003), so a domain of
//! thickness t deflects by beta = e mu0 Ms t lambda / h (~30 urad for 50 nm of permalloy at 200 kV), along the Lorentz
//! force -e v x B (phi = -(e / hbar) int A_z dz, so d phi / dx = (e / hbar) t B_y: a +y domain sends the beam to +x).
//! Stray fields outside the film come with the Fourier form. The objective lens's ~2 T field saturates a soft film along the
//! beam, leaving no in-plane magnetization: domains show only with the objective off (Lorentz mode).
use crate::{Rotation, Scene, Window};
use serde::Deserialize;
use std::f64::consts::TAU;
use tem_optics::{C32, Fft2};

/// Saturation magnetization (A/m) and texture: "x", "y" (uniform), "stripes" (+-y domains, `period` nm along x, Neel
/// walls `wall` nm wide), "vortex" (circulating about the part's centre, 10 nm core out of plane).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Magnet {
    pub ms: f64,
    pub texture: String,
    #[serde(default)]
    pub period: f64,
    #[serde(default)]
    pub wall: f64,
}

impl Magnet {
    /// In-plane magnetization (A/m) at specimen-plane point (x, y) of a part centred at c.
    pub fn m(&self, x: f64, y: f64, c: [f64; 2]) -> [f64; 2] {
        let (x, y) = (x - c[0], y - c[1]);
        let u = match self.texture.as_str() {
            "x" => [1.0, 0.0],
            "y" => [0.0, 1.0],
            "stripes" => {
                let my = ((TAU * x / (self.period * 1e-9)).sin() * self.period / (TAU * self.wall.max(1.0))).tanh();
                [(1.0 - my * my).max(0.0).sqrt(), my]
            }
            "vortex" => [-y / x.hypot(y).hypot(10e-9), x / x.hypot(y).hypot(10e-9)],
            _ => [0.0, 0.0],
        };
        u.map(|v| v * self.ms)
    }
}

/// The magnetic phase (rad) over a window, n x n, or None if nothing in view is magnetic. It is computed over twice
/// the window and cropped: the Fourier form is periodic, and the window's own edge would read as a domain wall.
pub fn phase(scene: &Scene, w0: &Window, rotation: Rotation) -> Option<Vec<f32>> {
    let (n0, half) = (w0.g.n, w0.g.n as f64 * w0.g.dx / 2.0);
    let w = &Window { x0: w0.x0 - half, y0: w0.y0 - half, g: tem_optics::Grid { n: 2 * n0, dx: w0.g.dx } };
    let fft = &Fft2::new(2 * n0);
    let parts = scene.parts_in(w, rotation);
    let magnets: Vec<_> = parts.iter().filter_map(|p| p.mat.magnet.as_ref().map(|m| (p, m))).collect();
    if magnets.is_empty() {
        return None;
    }
    let (n, dx) = (w.g.n, w.g.dx);
    let beam = rotation.inverse([0.0, 0.0, 1.0]);
    // Projected magnetization (A), lab frame.
    let mut mt = [vec![C32::default(); n * n], vec![C32::default(); n * n]];
    for (p, mag) in magnets {
        let (lo, hi) = p.shape.bbox();
        let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
        for i in 0..n * n {
            let o = rotation.inverse([w.x0 + ((i % n) as f64 + 0.5) * dx, w.y0 + ((i / n) as f64 + 0.5) * dx, 0.0]);
            let path: f64 = p.shape.ray(o, beam).iter().map(|&(a, b)| b - a).sum();
            if path > 0.0 {
                let m = mag.m(o[0], o[1], c);
                let lab = rotation.apply([m[0], m[1], 0.0]);
                mt[0][i].re += (lab[0] * path) as f32;
                mt[1][i].re += (lab[1] * path) as f32;
            }
        }
    }
    mt.iter_mut().for_each(|a| fft.forward(a));
    let k = 4e-7 * std::f64::consts::PI / 4.135_667_7e-15; // mu0 / Phi0
    let mut phi: Vec<C32> = w.g.kmap(|kx, ky| {
        let k2 = kx * kx + ky * ky;
        C32::new(0.0, if k2 > 0.0 { k / k2 } else { 0.0 } as f32)
    });
    let ks = w.g.kmap(|kx, ky| C32::new(kx as f32, ky as f32));
    phi.iter_mut().zip(&ks).enumerate().for_each(|(i, (f, q))| *f *= mt[0][i] * q.im - mt[1][i] * q.re);
    fft.inverse(&mut phi);
    Some((0..n0 * n0).map(|i| phi[(i / n0 + n0 / 2) * n + i % n0 + n0 / 2].re).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Material, Part, Shape};
    use tem_optics::Grid;

    #[test]
    fn a_domain_wall_deflects_by_the_textbook_angle() {
        // 50 nm permalloy (8e5 A/m) in +-y stripes: across a domain the phase slope is 2 pi e mu0 Ms t / h, the
        // deflection beta = lambda slope / 2 pi = 30 urad at 200 kV (lambda 2.51 pm), toward +x in a +y domain (the
        // Lorentz force on an electron going down the column, -e v z x B y).
        let mag = Magnet { ms: 8e5, texture: "stripes".into(), period: 1000.0, wall: 5.0 };
        let part = Part { shape: Shape::Box([-5e-6, -5e-6, 0.0], [5e-6, 5e-6, 50e-9]), mat: Material { magnet: Some(std::sync::Arc::new(mag)), ..Material::continuum(&[(28, 9e28)]) } };
        let scene = Scene { parts: vec![part], ..Default::default() };
        let (n, dx) = (256, 4e-9);
        let w = Window { x0: -512e-9, y0: -512e-9, g: Grid { n, dx } };
        let phi = phase(&scene, &w, Rotation::default()).unwrap();
        // Inside the +y domain (x from 0 to 500 nm, walls at 0 and 500): slope along x on the middle row.
        let row = n / 2;
        let at = |x: f64| phi[row * n + ((x + 512e-9) / dx) as usize] as f64;
        let slope = (at(350e-9) - at(150e-9)) / 200e-9;
        let beta = 2.51e-12 * slope / TAU;
        assert!((beta / 30.4e-6 - 1.0).abs() < 0.1, "{beta:e} rad");
    }
}
