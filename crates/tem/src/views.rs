//! Views: detectors that read one frame's physics. Each is a function of what the beam and the specimen did this
//! frame (`Frame`), so a new modality is a new view. Here the two spectrometers.
use std::f64::consts::PI;
use twin_core::{Image, Rng};

/// What a view can read: the field of view (n x n pixels), the electrons that crossed each pixel during the exposure
/// and all the beam's electrons, the specimen under them (projected density per element, m^-2; t / lambda), and the
/// instrument.
pub struct Frame<'a> {
    pub kv: f64,
    pub n: usize,
    pub electrons: &'a [f32],
    pub beam: f64,
    pub rho: &'a [(u8, Vec<f32>)],
    pub tl: &'a [f32],
    /// Mean plasmon energy (eV), gun energy spread (eV rms), collection semi-angle (rad).
    pub ep: f64,
    pub de: f64,
    pub beta: f64,
    pub seed: u64,
}

/// A detector: the screen it fills, when the controls switch it on.
pub trait View: Send {
    fn render(&mut self, f: &Frame, c: &dyn Fn(&str) -> f64) -> Option<(&'static str, Image)>;
}

const CHANNELS: usize = 2048;
const MC2: f64 = 510_998.95;

fn beta2(kv: f64) -> f64 {
    1.0 - 1.0 / (1.0 + kv / MC2).powi(2)
}

/// Electron-weighted sums over the field: electrons x quantity.
fn weighted(f: &Frame, q: &[f32]) -> f64 {
    f.electrons.iter().zip(q).map(|(&e, &v)| e as f64 * v as f64).sum()
}

fn counted(spec: Vec<f64>, seed: u64, name: &'static str) -> Option<(&'static str, Image)> {
    let mut r = Rng::hash(seed, CHANNELS as i64, name.len() as i64);
    Some((name, Image { w: CHANNELS, h: 1, px: spec.into_iter().map(|m| r.poisson(m.max(0.0)) as f32).collect() }))
}

/// X-ray lines of element z: (line eV, edge eV, shell electrons, Bethe b, fluorescence yield, share of the shell's
/// emission). Screened Moseley energies (K: 10.2 (Z-1)^2 eV with a relativistic term; L: 1.889 (Z-7.4)^2; M: 0.661
/// (Z-22)^2; within ~2 % of tables), yields Z^4 / (a + Z^4).
fn lines(z: u8) -> Vec<[f64; 6]> {
    let zf = z as f64;
    let w = |a: f64| zf.powi(4) / (a + zf.powi(4));
    let mut out = vec![];
    if z >= 4 {
        let ka = 10.2 * (zf - 1.0).powi(2) * (1.0 + 1.07e-5 * zf * zf);
        let kb = if z >= 11 { 0.12 } else { 0.0 };
        out.push([ka, ka * (1.0 + 0.0033 * zf), 2.0, 0.35, w(9e5), 1.0 - kb]);
        out.push([ka * (1.0 + 0.0028 * zf), ka * (1.0 + 0.0033 * zf), 2.0, 0.35, w(9e5), kb]);
    }
    if z >= 20 {
        let la = 1.889 * (zf - 7.4).powi(2);
        out.push([la, 1.08 * la, 8.0, 0.25, w(1e8), 0.7]);
        out.push([1.06 * la, 1.08 * la, 8.0, 0.25, w(1e8), 0.3]);
    }
    if z >= 57 {
        let ma = 0.661 * (zf - 22.0).powi(2);
        out.push([ma, 1.05 * ma, 18.0, 0.25, w(1.2e9), 1.0]);
    }
    out
}

/// Energy-dispersive X-ray spectrometer (0-20.48 keV, 10 eV channels): every element's lines (relativistic Bethe
/// ionization cross section x fluorescence yield) on a thin-target bremsstrahlung continuum, through a 0.7 sr
/// silicon-drift detector's window and crystal, at its resolution (127 eV at Mn Ka), counted. It sees everything the
/// beam hits: all the beam's electrons, on the composition of the view (taken as that of the illuminated area).
pub struct Eds;

impl View for Eds {
    fn render(&mut self, f: &Frame, c: &dyn Fn(&str) -> f64) -> Option<(&'static str, Image)> {
        if c("eds") == 0.0 {
            return None;
        }
        let (de, b2) = (10.0, beta2(f.kv));
        let t = MC2 * b2 / 2.0 / 1e3; // m v^2 / 2, keV
        let (solid, eff) = (0.7 / (4.0 * PI), |e: f64| (-(350.0 / e).powi(3)).exp() * (1.0 - (-(25e3 / e).powi(3)).exp()));
        let fwhm = |e: f64| (127f64.powi(2) + 2.47 * (e - 5895.0)).max(1600.0).sqrt();
        let mut spec = vec![0.0; CHANNELS];
        let seen: f64 = f.electrons.iter().map(|&e| e as f64).sum();
        for (z, rho) in f.rho {
            let mean = if seen > 0.0 { weighted(f, rho) / seen } else { rho.iter().map(|&v| v as f64).sum::<f64>() / rho.len().max(1) as f64 };
            let hits = f.beam * mean; // electrons x atoms m^-2
            for [e, edge, n, b, omega, share] in lines(*z) {
                let ec = edge / 1e3;
                let sigma = if t > ec { 6.51e-24 * n * b / (ec * t) * ((t / ec).ln() - (1.0 - b2).ln() - b2) } else { 0.0 };
                let counts = hits * sigma * omega * share * solid * eff(e);
                let s = fwhm(e) / 2.355;
                for (k, v) in spec.iter_mut().enumerate() {
                    let x = (k as f64 + 0.5) * de - e;
                    *v += counts * de * (-0.5 * (x / s).powi(2)).exp() / (s * (2.0 * PI).sqrt());
                }
            }
            // Thin-target bremsstrahlung, (16/3) alpha r_e^2 Z^2 / (beta^2 E) per eV.
            let k = 16.0 / 3.0 / 137.036 * 7.94e-30 * (*z as f64).powi(2) / b2;
            for (j, v) in spec.iter_mut().enumerate() {
                let e = (j as f64 + 0.5) * de;
                *v += hits * k / e * de * solid * eff(e);
            }
        }
        counted(spec, f.seed, "eds")
    }
}

/// Core edges (eV) by element: K, L3 and M5 onsets (tables), and the edge's oscillator strength and shape exponent.
fn edges(z: u8) -> Vec<(f64, f64, f64)> {
    const K: [(u8, f64); 12] = [(5, 188.0), (6, 284.0), (7, 401.0), (8, 532.0), (9, 685.0), (11, 1072.0), (12, 1305.0), (13, 1560.0), (14, 1839.0), (15, 2146.0), (16, 2472.0), (17, 2822.0)];
    const L: [(u8, f64); 24] = [(12, 51.0), (13, 73.0), (14, 99.0), (15, 132.0), (16, 165.0), (17, 200.0), (19, 294.0), (20, 346.0), (22, 456.0), (23, 513.0), (24, 575.0), (25, 640.0), (26, 708.0), (27, 779.0), (28, 855.0), (29, 931.0), (30, 1022.0), (31, 1115.0), (32, 1217.0), (33, 1323.0), (34, 1436.0), (40, 2222.0), (42, 2520.0), (47, 3351.0)];
    const M: [(u8, f64); 12] = [(42, 227.0), (47, 367.0), (50, 485.0), (56, 781.0), (57, 832.0), (72, 1662.0), (74, 1809.0), (76, 1960.0), (78, 2122.0), (79, 2206.0), (82, 2484.0), (92, 3552.0)];
    let find = |t: &[(u8, f64)]| t.iter().find(|e| e.0 == z).map(|e| e.1);
    [(find(&K), 1.0, 3.0), (find(&L), 3.0, 2.5), (find(&M), 4.0, 2.0)].into_iter().filter_map(|(e, f, r)| e.map(|e| (e, f, r))).collect()
}

/// Electron energy-loss spectrometer (`eels.offset` eV, `eels.disp` eV per channel): the zero-loss peak (gun
/// spread), plasmons as a Drude loss function at the view's plasmon energy, Poisson in t / lambda, and each element's
/// core edges (hydrogenic shape, strength from the Bethe sum rule over the collection angle), convolved with the
/// low loss (plural scattering), counted.
pub struct Eels;

impl View for Eels {
    fn render(&mut self, f: &Frame, c: &dyn Fn(&str) -> f64) -> Option<(&'static str, Image)> {
        if c("eels") == 0.0 {
            return None;
        }
        let (e0, de) = (c("eels.offset"), c("eels.disp").max(1e-3));
        let energy = |k: usize| e0 + (k as f64 + 0.5) * de;
        let total: f64 = f.electrons.iter().map(|&e| e as f64).sum();
        if total <= 0.0 {
            return counted(vec![0.0; CHANNELS], f.seed, "eels");
        }
        let tl = weighted(f, f.tl) / total;
        // Low loss per electron: zero loss (gun spread) and n plasmons (Drude at n Ep, width n Ep / 4), Poisson in t/lambda.
        let wd = f.de.max(0.05);
        let drude = |e: f64, ep: f64| if e <= 0.0 { 0.0 } else { e * 0.25 * ep * ep * ep / ((e * e - ep * ep).powi(2) + (0.25 * e * ep).powi(2)) };
        let area = |ep: f64| (1..4000).map(|i| drude(i as f64 * ep / 400.0, ep)).sum::<f64>() * ep / 400.0;
        let plasmons: Vec<(f64, f64)> = (1..8).scan((-tl).exp(), |p, n| { *p *= tl / n as f64; Some((*p, n as f64 * f.ep)) }).map(|(p, ep)| (p / area(ep), ep)).collect();
        let low = |e: f64| (-tl).exp() * (-0.5 * (e / wd).powi(2)).exp() / (wd * (2.0 * PI).sqrt()) + plasmons.iter().map(|&(w, ep)| w * drude(e, ep)).sum::<f64>();
        let mut spec: Vec<f64> = (0..CHANNELS).map(|k| total * low(energy(k)) * de).collect();
        // Core losses, single scattering, then folded with the low loss.
        let b2 = beta2(f.kv);
        let (gamma, t) = (1.0 + f.kv / MC2, MC2 * b2 / 2.0);
        let mut core = vec![0.0; CHANNELS];
        for (z, rho) in f.rho {
            let hits = weighted(f, rho);
            for (ek, osc, r) in edges(*z) {
                let theta = ek / (2.0 * gamma * t);
                let sigma = 4.0 * PI * 0.529_177e-10f64.powi(2) * (13.606 / ek) * (13.606 / t) * osc * (1.0 + (f.beta / theta).powi(2)).ln();
                for (k, v) in core.iter_mut().enumerate() {
                    let e = energy(k);
                    if e >= ek {
                        let delayed = if r < 2.9 { 1.0 - (-(e - ek) / (0.05 * ek)).exp() } else { 1.0 };
                        *v += hits * sigma * (r - 1.0) / ek * (e / ek).powf(-r) * delayed * de;
                    }
                }
            }
        }
        let kernel: Vec<f64> = (0..CHANNELS).map(|k| low(k as f64 * de) * de).collect();
        for (k, v) in spec.iter_mut().enumerate() {
            *v += (0..=k).map(|j| core[k - j] * kernel[j]).sum::<f64>();
        }
        counted(spec, f.seed, "eels")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame<'a>(e: &'a [f32], rho: &'a [(u8, Vec<f32>)], tl: &'a [f32]) -> Frame<'a> {
        Frame { kv: 200e3, n: 4, electrons: e, beam: 1.6e10, rho, tl, ep: 25.0, de: 0.5, beta: 0.02, seed: 1 }
    }

    #[test]
    fn eds_sees_sulfur_and_molybdenum_where_the_tables_put_them() {
        // MoS2: S Ka (2.307 keV) and Mo La (2.293 keV) overlap, the classic EDS trap; Mo Ka at 17.48 keV.
        let (e, tl) = (vec![1e9f32; 16], vec![0.05f32; 16]);
        let rho = vec![(42, vec![5.6e18f32; 16]), (16, vec![1.1e19f32; 16])];
        let ctl = |k: &str| if k == "eds" { 1.0 } else { 0.0 };
        let px = Eds.render(&frame(&e, &rho, &tl), &ctl).unwrap().1.px;
        let peak = |a: f64, b: f64| (a as usize / 10..b as usize / 10).max_by(|&i, &j| px[i].total_cmp(&px[j])).unwrap() as f64 * 10.0 + 5.0;
        let (low, high) = (peak(2000.0, 2600.0), peak(16500.0, 18500.0));
        assert!((low - 2300.0).abs() < 40.0 && (high - 17480.0).abs() < 300.0, "{low} {high}");
    }

    #[test]
    fn eels_gives_back_its_thickness_and_shows_the_carbon_edge() {
        // Amorphous carbon at t / lambda = 0.4: ln(total / zero loss) recovers it; the C K edge rises at 284 eV.
        let (e, tl) = (vec![1e8f32; 16], vec![0.4f32; 16]);
        let rho = vec![(6, vec![2e21f32; 16])];
        let ctl = |k: &str| match k { "eels" => 1.0, "eels.offset" => -10.0, "eels.disp" => 0.25, _ => 0.0 };
        let px = Eels.render(&frame(&e, &rho, &tl), &ctl).unwrap().1.px;
        let zl: f64 = px[..80].iter().map(|&v| v as f64).sum();
        let all: f64 = px.iter().map(|&v| v as f64).sum();
        assert!(((all / zl).ln() - 0.4).abs() < 0.05, "t/lambda {}", (all / zl).ln());
        let ctl = |k: &str| match k { "eels" => 1.0, "eels.offset" => 200.0, "eels.disp" => 0.1, _ => 0.0 };
        let px = Eels.render(&frame(&e, &rho, &tl), &ctl).unwrap().1.px;
        let at = |ev: f64| px[((ev - 200.0) / 0.1) as usize] as f64;
        assert!(at(300.0) > 1.5 * at(275.0), "edge jump {} -> {}", at(275.0), at(300.0));
    }
}
