//! Multislice STEM by PRISM (Ophus 2017): the plane waves inside the probe-forming aperture, every f-th of the
//! window's reciprocal grid, go through the specimen once (the compact S-matrix); the probe at any scan position is
//! their phased sum over a 1/f window around it, and its far field is what the detectors integrate. Channelling,
//! thickness oscillations and dynamical scattering come with the multislice, which the incoherent model lacks.
//! Intensities are averaged over frozen-phonon configurations (one slice stack each): thermal diffuse scattering,
//! most of the high-angle signal, is what they differ by.
use rayon::prelude::*;
use std::f64::consts::{PI, TAU};
use tem_optics::{Aberr, C32, C64, Fft2, wavelength};
use tem_specimen::{Slices, propagate_all};

/// Fraction of the probe's electrons on each detector (inner, outer semi-angles, rad) at each scan position (m, in
/// the slices' window), for a probe cone of semi-angle `alpha` about `cone` (rad), aberrations `ab` about the axis and
/// an rms focal spread `spread` (m); interpolation factor `f`.
pub fn stem(configs: &[Slices], kv: f64, ab: Aberr, spread: f64, (alpha, cone): (f64, C64), f: usize, detectors: &[(f64, f64)], scan: &[[f64; 2]]) -> Vec<Vec<f32>> {
    let (n, dx, l) = (configs[0].g.n, configs[0].g.dx, wavelength(kv));
    let (fft, dk, h) = (Fft2::new(n), 1.0 / (n as f64 * dx), n as i64 / 2);
    let beams: Vec<[f64; 2]> = (-h..h).step_by(f).flat_map(|i| (-h..h).step_by(f).map(move |j| [i as f64 * dk, j as f64 * dk])).filter(|k| (C64::new(k[0] * l, k[1] * l) - cone).norm() <= alpha).collect();
    let norm = 1.0 / (beams.len() as f32).sqrt();
    // Focal spread: exact in the bilinear forms below (each beam pair's phase averaged over the Gaussian), else
    // probes at defocus steps over +-4 rms, fine enough for the cone edge's rms phase (aliasing ~1e-3).
    let phase = PI * spread * (alpha + cone.norm()).powi(2) / l;
    let (step, nk) = (TAU / (phase + 4.0), if f == 1 || spread == 0.0 { 0 } else { (4.0 * (phase + 4.0) / TAU).ceil() as i64 });
    let g: Vec<f64> = (-nk..=nk).map(|i| (-(i as f64 * step).powi(2) / 2.0).exp()).collect();
    let probes: Vec<(f32, Vec<C32>)> = (-nk..=nk).zip(&g).map(|(i, w)| {
        let ab = Aberr { c1: ab.c1 + i as f64 * step * spread, ..ab };
        ((w / g.iter().sum::<f64>()) as f32, beams.iter().map(|k| C32::from_polar(norm, -ab.chi(C64::new(k[0] * l, k[1] * l), l) as f32)).collect())
    }).collect();
    let w = n / f;
    let fw = Fft2::new(w);
    let fold = |u: usize| if u < w / 2 { u as f64 } else { u as f64 - w as f64 };
    let masks: Vec<Vec<bool>> = detectors.iter().map(|&(a, b)| (0..w * w).map(|i| {
        let t = fold(i % w).hypot(fold(i / w)) * f as f64 * dk * l;
        t >= a && t < b
    }).collect()).collect();
    let incident = (w * w) as f32 * (w * w) as f32 * configs.len() as f32;
    let mut out = vec![vec![0f32; detectors.len()]; scan.len()];
    // The whole field as the window (f = 1): each detector's signal is a bilinear form in the beams,
    // sum_bb' c_b c_b'* e^(-2 pi i (k_b - k_b') p) M_bb', M_bb' = sum over the detector of S_b(q) S_b'(q)*: built once,
    // beams^2 per scan position instead of a window's transform.
    let nb = beams.len();
    let mut forms = vec![vec![C32::default(); nb * nb]; detectors.len()];
    for s in configs {
        let mut smat: Vec<Vec<C32>> = beams.iter().map(|k| (0..n * n).map(|i| C32::from_polar(1.0, (TAU * (k[0] * (i % n) as f64 + k[1] * (i / n) as f64) * dx) as f32)).collect()).collect();
        propagate_all(&mut smat.iter_mut().map(|v| v.as_mut_slice()).collect::<Vec<_>>(), s, kv, [0.0; 2], &fft, true);
        if f == 1 {
            smat.par_iter_mut().for_each(|v| fft.forward(v));
            for (form, mask) in forms.iter_mut().zip(&masks) {
                let add = (0..n * n).into_par_iter().filter(|&q| mask[q]).fold(|| vec![C32::default(); nb * nb], |mut m, q| {
                    for (b, sb) in smat.iter().enumerate() {
                        let a = sb[q];
                        m[b * nb..(b + 1) * nb].iter_mut().zip(&smat).for_each(|(m, sc)| *m += a * sc[q].conj());
                    }
                    m
                }).reduce(|| vec![C32::default(); nb * nb], |a, b| a.iter().zip(b).map(|(a, b)| a + b).collect());
                form.iter_mut().zip(add).for_each(|(f, a)| *f += a);
            }
            continue;
        }
        out.par_iter_mut().zip(scan).for_each(|(o, p)| {
            let (cx, cy) = ((p[0] / dx).round() as i64 - w as i64 / 2, (p[1] / dx).round() as i64 - w as i64 / 2);
            for (wt, chi) in &probes {
                let mut psi = vec![C32::default(); w * w];
                for ((k, sj), c) in beams.iter().zip(&smat).zip(chi) {
                    let a = c * C32::from_polar(1.0, -(TAU * (k[0] * p[0] + k[1] * p[1])) as f32);
                    for (q, v) in psi.iter_mut().enumerate() {
                        let (x, y) = ((cx + (q % w) as i64).rem_euclid(n as i64), (cy + (q / w) as i64).rem_euclid(n as i64));
                        *v += a * sj[y as usize * n + x as usize];
                    }
                }
                fw.forward(&mut psi);
                o.iter_mut().zip(&masks).for_each(|(o, m)| *o += wt * psi.iter().zip(m).filter(|(_, b)| **b).map(|(c, _)| c.norm_sqr()).sum::<f32>() / incident);
            }
        });
    }
    if f == 1 {
        let k2: Vec<f64> = beams.iter().map(|k| k[0] * k[0] + k[1] * k[1]).collect();
        forms.iter_mut().for_each(|m| m.iter_mut().enumerate().for_each(|(i, m)| *m *= (-(PI * l * spread * (k2[i / nb] - k2[i % nb])).powi(2) / 2.0).exp() as f32));
        out.par_iter_mut().zip(scan).for_each(|(o, p)| {
            let v: Vec<C32> = beams.iter().zip(&probes[0].1).map(|(k, c)| c * C32::from_polar(1.0, -(TAU * (k[0] * p[0] + k[1] * p[1])) as f32)).collect();
            o.iter_mut().zip(&forms).for_each(|(o, m)| *o = (0..nb).map(|b| v[b] * (0..nb).map(|c| m[b * nb + c] * v[c].conj()).sum::<C32>()).sum::<C32>().re / incident);
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tem_optics::Grid;
    use tem_specimen::{Part, Rotation, Scene, Shape, Window, fcc};

    #[test]
    fn in_vacuum_bright_field_takes_every_electron() {
        // No specimen: a 20 mrad probe lands wholly inside a 25 mrad bright-field disk, none on the annulus.
        let g = Grid { n: 128, dx: 0.02e-9 };
        let s = Slices { g, dz: 1e-9, z0: 0.0, v: vec![vec![0.0; 128 * 128]], rho: vec![], xid: vec![], xt: vec![] };
        let out = stem(&[s], 200e3, Aberr::default(), 0.0, (0.02, C64::default()), 2, &[(0.0, 0.025), (0.03, 0.06)], &[[1.28e-9, 1.28e-9], [0.5e-9, 2e-9]]);
        for o in out {
            assert!((o[0] - 1.0).abs() < 0.02 && o[1] < 1e-3, "{o:?}");
        }
    }

    #[test]
    fn the_whole_field_is_conventional_multislice_at_every_probe_position() {
        // f = 1 (the field, by bilinear forms) against the probe itself carried through the same slices.
        let part = Part { shape: Shape::Box([-1e-6, -1e-6, 0.0], [1e-6, 1e-6, 1e-9]), mat: fcc(79, 0.4078e-9) };
        let (n, fft) = (64, Fft2::new(64));
        let g = Grid { n, dx: 2e-9 / 64.0 };
        let s = Scene { parts: vec![part], ..Default::default() }.render_rotated(&Window { x0: 0.0, y0: 0.0, g }, 0.25e-9, Rotation::default(), &fft, None);
        let (l, det) = (wavelength(200e3), [(0.0, 0.02), (0.025, 0.04)]);
        let scan = [[1.0e-9, 1.0e-9], [0.9e-9, 1.2e-9], [0.3e-9, 0.7e-9]];
        let prism = stem(std::slice::from_ref(&s), 200e3, Aberr::default(), 0.0, (0.02, C64::default()), 1, &det, &scan);
        for (p, got) in scan.iter().zip(prism) {
            let mut psi = g.kmap(|x, y| if x.hypot(y) * l <= 0.02 { C32::from_polar(1.0, -(TAU * (x * p[0] + y * p[1])) as f32) } else { C32::default() });
            fft.inverse(&mut psi);
            let norm: f32 = psi.iter().map(|c| c.norm_sqr()).sum();
            propagate_all(&mut [psi.as_mut_slice()], &s, 200e3, [0.0; 2], &fft, true);
            fft.forward(&mut psi);
            let want = det.map(|(a, b)| (0..n * n).filter(|&i| (a..b).contains(&(g.freq(i % n).hypot(g.freq(i / n)) * l))).map(|i| psi[i].norm_sqr()).sum::<f32>() / (n * n) as f32 / norm);
            assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-4 * b.max(1e-2)), "{got:?} vs {want:?}");
        }
    }

    #[test]
    fn focal_spread_averages_the_probe_over_defocus() {
        // 10 nm rms at 15 mrad (2.8 rad at the cone's edge): the bilinear forms' envelope and the windowed probes'
        // defocus steps against a fine brute-force average of probes at fixed defocus.
        let part = Part { shape: Shape::Box([-1e-6, -1e-6, 0.0], [1e-6, 1e-6, 1e-9]), mat: fcc(79, 0.4078e-9) };
        let (n, fft) = (64, Fft2::new(64));
        let g = Grid { n, dx: 2e-9 / 64.0 };
        let s = [Scene { parts: vec![part], ..Default::default() }.render_rotated(&Window { x0: 0.0, y0: 0.0, g }, 0.25e-9, Rotation::default(), &fft, None)];
        let (det, scan, sd) = ([(0.0, 0.01), (0.02, 0.05)], [[1.0e-9, 1.0e-9], [0.9e-9, 1.2e-9]], 10e-9);
        for f in [1, 2] {
            let run = |c1: f64, spread: f64| stem(&s, 200e3, Aberr { c1, ..Aberr::default() }, spread, (0.015, C64::default()), f, &det, &scan);
            let w: Vec<f64> = (-25..=25).map(|i| (-(i as f64 / 5.0).powi(2) / 2.0).exp()).collect();
            let (ws, mut want) = (w.iter().sum::<f64>(), vec![vec![0f32; 2]; 2]);
            for (i, w) in (-25..=25).zip(&w) {
                run(i as f64 / 5.0 * sd, 0.0).iter().zip(&mut want).for_each(|(a, b)| b.iter_mut().zip(a).for_each(|(b, a)| *b += a * (w / ws) as f32));
            }
            let (got, sharp) = (run(0.0, sd), run(0.0, 0.0));
            assert!(got.iter().flatten().zip(want.iter().flatten()).all(|(a, b)| (a - b).abs() < 2e-3 * b.max(1e-2)), "f {f}: {got:?} vs {want:?}");
            assert!((got[0][0] - sharp[0][0]).abs() > 0.02 * sharp[0][0], "f {f}: the spread matters: {got:?} {sharp:?}");
        }
    }

    #[test]
    fn thermal_diffuse_scattering_carries_the_haadf_signal() {
        // 5 nm of Au [110]: the static lattice sends few electrons past 70 mrad (Bragg beams fade with the
        // Debye-Waller factor); frozen phonons, the thermal vibration itself, send several times more.
        let part = Part { shape: Shape::Box([-1e-6, -1e-6, 0.0], [1e-6, 1e-6, 5e-9]), mat: fcc(79, 0.4078e-9).zone([1.0, 1.0, 0.0]) };
        let w = Window { x0: 0.0, y0: 0.0, g: Grid { n: 256, dx: 1e-9 / 256.0 } };
        let fft = Fft2::new(256);
        let render = |phonon| Scene { parts: vec![part.clone()], phonon, ..Default::default() }.render_rotated(&w, 0.25e-9, Rotation::default(), &fft, None);
        let scan: Vec<[f64; 2]> = (0..16).map(|i| [(i % 4) as f64 * 0.25e-9, (i / 4) as f64 * 0.25e-9]).collect();
        let haadf = |c: &[Slices]| stem(c, 200e3, Aberr::default(), 0.0, (0.02, C64::default()), 2, &[(0.07, 0.2)], &scan).iter().map(|o| o[0]).sum::<f32>() / 16.0;
        let (still, warm) = (haadf(&[render(None)]), haadf(&(0..4).map(|k| render(Some(k))).collect::<Vec<_>>()));
        eprintln!("HAADF share: static {still:.4}, frozen phonons {warm:.4}");
        assert!(warm > 2.0 * still && warm < 0.5, "{still} {warm}");
    }
}
