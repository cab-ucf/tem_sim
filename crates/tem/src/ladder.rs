//! The physics ladder: what a TEM simulation must get right, rung by rung, from constants to many-body
//! scattering. Each task is measured against a reference (exact solution, table or measurement, cited) at
//! increasing fidelity and timed, so every revision lands as points on an error-vs-time chart.
//! `cargo run --release -p tem --example ladder [filter]`: table on stdout, history in validation/ladder.tsv,
//! chart in validation/ladder.svg; exits non-zero if a task misses its tolerance at its finest fidelity.
use super::*;
use tem_specimen::multislice;
use std::{fmt::Write as _, time::Instant};
use tem_specimen::{Material, Part, Shape, Slices, fcc, knockon, magnet, zincblende};

pub struct Task {
    pub tier: u8,
    pub name: &'static str,
    pub source: &'static str,
    pub reference: Box<dyn Fn() -> f64>,
    /// Relative tolerance at the finest fidelity.
    pub tol: f64,
    /// Fidelity settings, coarse to fine (grid size, samples, configurations, ...).
    pub knobs: Vec<f64>,
    pub f: Box<dyn Fn(f64) -> f64>,
}

pub struct Point {
    pub tier: u8,
    pub task: &'static str,
    pub knob: f64,
    pub value: f64,
    pub reference: f64,
    pub err: f64,
    pub secs: f64,
    pub ok: bool,
}

/// References are computed only for tasks that run (some are minutes of exact solution).
fn task(tier: u8, name: &'static str, source: &'static str, reference: impl Fn() -> f64 + 'static, tol: f64, knobs: &[f64], f: impl Fn(f64) -> f64 + 'static) -> Task {
    Task { tier, name, source, reference: Box::new(reference), tol, knobs: knobs.to_vec(), f: Box::new(f) }
}

/// Si [001] slab, 37 cells (20.1 nm), at the zone axis: strongly dynamical. Its square cell tiles a square window,
/// and whole cells make the atomic layers fill the slab the Bloch-wave reference assumes.
fn si001() -> (Material, f64) {
    (zincblende(14, 14, 0.5431e-9).zone([0.0, 0.0, 1.0]), 37.0 * 0.5431e-9)
}

fn slab(mat: Material, t: f64) -> Scene {
    Scene { parts: vec![Part { shape: Shape::Box([-1e-6, -1e-6, 0.0], [1e-6, 1e-6, t]), mat }], ..Default::default() }
}

/// (Taken from the direct beam, through an aperture of semi-angle `beta` centred on `off`) at thickness t: by every
/// zero-layer beam to 24 /nm solved exactly (Bloch waves), or by `strong` beams with the rest as Bethe potentials.
fn bloch(m: &Material, t: f64, off: [f64; 2], beta: f64, strong: Option<usize>) -> (f64, f64) {
    let lat = m.lattice.clone().unwrap();
    let r = match strong {
        Some(ns) => many_beam(&lat, 200e3, Rotation::default(), [0.0; 2], off, beta, t, ns),
        None => {
            let b: Vec<_> = tem_specimen::beam_list(&lat, 24e9).into_iter().filter(|b| b.1[2].abs() < 1e7).collect();
            let n = b.len();
            let u: Vec<C64> = (0..n * n).map(|k| tem_specimen::potential_coeff(&lat, 200e3, [0, 1, 2].map(|d| b[k / n].0[d] - b[k % n].0[d]))).collect();
            let g: Vec<[f64; 3]> = b.iter().map(|b| b.1).collect();
            column(&g, |i, j| u[i * n + j], 200e3, Rotation::default(), [0.0; 2], off, beta, t)
        }
    };
    let end = r.last().unwrap();
    (end.0 as f64, end.1 as f64)
}

/// Direct-beam fraction of the Si slab.
fn si001_direct(strong: Option<usize>) -> f64 {
    let (m, t) = si001();
    1.0 - bloch(&m, t, [0.0; 2], 1.0, strong).0
}

/// Dark field of Au [001], 25 cells (10.2 nm): the share through a 3 mrad aperture on (200) (12.3 mrad at 200 kV).
fn au() -> (Material, f64, [f64; 2]) {
    (fcc(79, 0.4078e-9).zone([0.0, 0.0, 1.0]), 25.0 * 0.4078e-9, [wavelength(200e3) * 2.0 / 0.4078e-9, 0.0])
}

fn au_df(strong: usize) -> f64 {
    let (m, t, off) = au();
    bloch(&m, t, off, 3e-3, Some(strong)).1
}

/// The same by multislice on an n x n window of 12 x 12 cells, slices a / 2 (one atomic layer each).
fn au_df_multislice(n: usize) -> f64 {
    let (m, t, off) = au();
    let a = 0.4078e-9;
    let fft = Fft2::new(n);
    let w = Window { x0: 0.0, y0: 0.0, g: Grid { n, dx: 12.0 * a / n as f64 } };
    let mut ex = multislice(&slab(m, t).render(&w, a / 2.0, &fft), 200e3, [0.0; 2], &fft);
    fft.forward(&mut ex);
    let (l, tot) = (wavelength(200e3), ex.iter().map(|c| c.norm_sqr() as f64).sum::<f64>());
    let inside = |i: usize| (w.g.freq(i % n) * l - off[0]).hypot(w.g.freq(i / n) * l - off[1]) < 3e-3;
    ex.iter().enumerate().filter(|(i, _)| inside(*i)).map(|(_, c)| c.norm_sqr() as f64).sum::<f64>() / tot
}

/// Same slab by multislice on an n x n window of 12 x 12 cells, slices a / 4 (one atomic layer each).
fn si001_multislice(n: usize) -> f64 {
    let (si, t) = si001();
    let fft = Fft2::new(n);
    let w = Window { x0: 0.0, y0: 0.0, g: Grid { n, dx: 12.0 * 0.5431e-9 / n as f64 } };
    let mut ex = multislice(&slab(si, t).render(&w, 0.5431e-9 / 4.0, &fft), 200e3, [0.0; 2], &fft);
    fft.forward(&mut ex);
    let tot: f64 = ex.iter().map(|c| c.norm_sqr() as f64).sum();
    ex.iter().enumerate().filter(|(i, _)| w.g.freq(i % n).hypot(w.g.freq(i / n)) < 2.5 * w.g.dk()).map(|(_, c)| c.norm_sqr() as f64).sum::<f64>() / tot
}

/// First Thon-ring minimum (1/m) of a noise-free a-C phase-contrast image, 200 kV, C1 = -300 nm, Cs = 0, on an
/// n x n window of 0.1 nm pixels (frequency resolution grows with n).
fn thon(n: usize) -> f64 {
    let (v, c1) = (200e3, -300e-9);
    let g = Grid { n, dx: 0.1e-9 };
    let fft = Fft2::new(n);
    let s = presets::carbon_film(10e-9).render(&Window { x0: 0.0, y0: 0.0, g }, 0.5e-9, &fft);
    let mut w = phase_object(&s, v, [0.0; 2], &fft);
    fft.forward(&mut w);
    let im = Imaging { kv: v, ab: Aberr { c1, ..Default::default() }, tilt: C64::default(), obj_ap: 0.0, ap_off: C64::default(), alpha_s: 0.0, focal_spread: 0.0 };
    w.iter_mut().zip(im.transfer(&g)).for_each(|(a, t)| *a *= t);
    fft.inverse(&mut w);
    let mut i: Vec<C32> = w.iter().map(|a| C32::new(a.norm_sqr(), 0.0)).collect();
    fft.forward(&mut i);
    let mut rad = vec![(0.0, 0.0); n];
    for (j, p) in i.iter().enumerate() {
        let r = g.freq(j % n).hypot(g.freq(j / n)) / g.dk();
        rad[r.round() as usize].0 += p.norm_sqr() as f64;
        rad[r.round() as usize].1 += 1.0;
    }
    let k1 = 1.0 / (wavelength(v) * c1.abs()).sqrt() / g.dk();
    let r = ((0.7 * k1) as usize..(1.3 * k1) as usize).min_by(|&a, &b| (rad[a].0 / rad[a].1).total_cmp(&(rad[b].0 / rad[b].1))).unwrap();
    // Parabola through the minimum and its neighbours: sub-bin position.
    let y = |k: usize| rad[k].0 / rad[k].1;
    let d = 0.5 * (y(r - 1) - y(r + 1)) / (y(r - 1) - 2.0 * y(r) + y(r + 1));
    (r as f64 + d) * g.dk()
}

/// HAADF (70-200 mrad) share of a 20 mrad probe over 1 nm^2 of 5 nm Au [110], `k` frozen-phonon configurations.
fn haadf(k: usize) -> f64 {
    let w = Window { x0: 0.0, y0: 0.0, g: Grid { n: 256, dx: 1e-9 / 256.0 } };
    let fft = Fft2::new(256);
    let sc = |p| Scene { phonon: Some(p), ..slab(fcc(79, 0.4078e-9).zone([1.0, 1.0, 0.0]), 5e-9) };
    let c: Vec<Slices> = (0..k as u64).map(|p| sc(p).render_rotated(&w, 0.25e-9, Rotation::default(), &fft, None)).collect();
    let scan: Vec<[f64; 2]> = (0..16).map(|i| [(i % 4) as f64 * 0.25e-9, (i / 4) as f64 * 0.25e-9]).collect();
    prism::stem(&c, 200e3, Aberr::default(), 0.0, (0.02, C64::default()), 2, &[(0.07, 0.2)], &scan).iter().map(|o| o[0] as f64).sum::<f64>() / 16.0
}

fn carbon_sim() -> Sim {
    let mut s = Sim::new(0.5).add(Tem::new(Scope::lab6_200kv(), vec![Arc::new(presets::carbon_film(10e-9))], 0, 64, 7));
    s.step(0.1);
    s
}

pub fn tasks() -> Vec<Task> {
    let graphene = move |kv: f64, n: f64| knockon::Table::new(kv, knockon::Species::SP2, n as usize).sigma(knockon::Site { cos: 1.0, delta: 0.3, ..knockon::Site::FREE }).0 / 1e-28;
    let ln = |z: u8| (sigma_out(z, 58e-3, 60e3) - sigma_out(z, 0.2, 60e3) + sigma_ee(z, 58e-3, 60e3) - sigma_ee(z, 0.2, 60e3)).ln();
    vec![
        task(1, "wavelength 200 kV (m)", "NIST CODATA", || 2.50793e-12, 1e-4, &[0.0], |_| wavelength(200e3)),
        task(1, "interaction constant 300 kV", "Kirkland 2010, 6.526e-4 /V/A", || 6.526e6, 2e-3, &[0.0], |_| sigma(300e3)),
        task(1, "Thon ring k1, C1 -300 nm (1/m)", "analytic 1/sqrt(lambda C1)", || 1.0 / (wavelength(200e3) * 300e-9).sqrt(), 0.01, &[128.0, 256.0, 512.0], |n| thon(n as usize)),
        task(2, "fe(0) carbon (m)", "Kirkland 2010", || 2.51e-10, 0.02, &[0.0], |_| tem_specimen::fe(6, 0.0)),
        task(2, "extinction Si(220) 200 kV (m)", "Hirsch et al. 1977, 75.7 nm x 1.27", || 96.1e-9, 0.15, &[0.0], |_| xi(zincblende(14, 14, 0.5431e-9), 8f64.sqrt() / 0.5431e-9)),
        task(2, "extinction Au(111) 200 kV (m)", "Hirsch et al. 1977, 18.3 nm x 1.27", || 23.2e-9, 0.15, &[0.0], |_| xi(fcc(79, 0.4078e-9), 3f64.sqrt() / 0.4078e-9)),
        task(2, "HAADF Z exponent, single atoms (B..O, 60 kV)", "Krivanek et al. 2010 (measured, probe + detector)", || 1.64, 0.1, &[0.0], move |_| {
            let p: Vec<(f64, f64)> = [5u8, 6, 7, 8].iter().map(|&z| ((z as f64).ln(), ln(z))).collect();
            let (mx, my) = p.iter().fold((0.0, 0.0), |a, q| (a.0 + q.0 / 4.0, a.1 + q.1 / 4.0));
            p.iter().map(|q| (q.0 - mx) * (q.1 - my)).sum::<f64>() / p.iter().map(|q| (q.0 - mx).powi(2)).sum::<f64>()
        }),
        task(3, "Si[001] 20.1 nm direct beam: multislice", "exact Bloch waves (all beams < 24/nm)", || si001_direct(None), 0.05, &[64.0, 128.0, 256.0, 512.0], |n| si001_multislice(n as usize)),
        task(3, "Si[001] 20.1 nm direct beam: strong beams + Bethe", "exact Bloch waves (all beams < 24/nm)", || si001_direct(None), 0.05, &[10.0, 20.0, 40.0, 80.0], |ns| si001_direct(Some(ns as usize))),
        task(3, "Au[001] 10 nm (200) dark field: strong beams + Bethe", "converged multislice (exact Bloch waves agree)", || au_df_multislice(1024), 0.1, &[10.0, 20.0, 40.0, 80.0], |ns| au_df(ns as usize)),
        task(4, "domain-wall deflection, 50 nm permalloy (rad)", "textbook e mu0 Ms t lambda / h", || 30.4e-6, 0.1, &[64.0, 256.0], |n| deflection(n as usize)),
        task(4, "t / lambda_in, 10 nm a-C", "Malis et al. 1988 (161 nm)", || 10.0 / 161.0, 0.15, &[0.0], |_| carbon_sim().bus.obs["obs.t_lambda"]),
        task(4, "plasmon energy a-C (eV)", "Egerton 2011", || 25.0, 0.05, &[0.0], |_| carbon_sim().bus.obs["obs.plasmon_ev"]),
        task(5, "radiolysis 100/300 kV per electron", "Peet et al. 2019 (measured 1.57)", || 1.57, 0.04, &[0.0], |_| sigma_in(6, 100e3) / sigma_in(6, 300e3)),
        task(5, "graphene knock-on 95 kV (b)", "Susi et al. 2016 (measured 56.6 mb)", || 56.6e-3, 0.45, &[1e4, 1e5, 4e5], move |n| graphene(95e3, n)),
        task(5, "graphene knock-on 100 kV (b)", "Susi et al. 2016 (measured 328 mb)", || 328e-3, 0.4, &[1e4, 1e5, 4e5], move |n| graphene(100e3, n)),
        task(5, "HAADF Au[110] 5 nm, frozen phonons", "converged (32 configurations)", || haadf(32), 0.05, &[1.0, 2.0, 4.0, 8.0], |k| haadf(k as usize)),
    ]
}

/// Extinction distance of the reflection at |g|.
fn xi(m: Material, g: f64) -> f64 {
    tem_specimen::reflections(m.lattice.as_ref().unwrap(), 200e3, g * 1.01).iter().filter(|r| (r.0.iter().map(|x| x * x).sum::<f64>().sqrt() / g - 1.0).abs() < 1e-3).map(|r| r.1).fold(f64::MAX, f64::min)
}

/// Deflection across a +y domain of 50 nm permalloy stripes at 200 kV, phase on an n x n grid over 1 um.
fn deflection(n: usize) -> f64 {
    let mag = magnet::Magnet { ms: 8e5, texture: "stripes".into(), period: 1000.0, wall: 5.0 };
    let mat = Material { magnet: Some(Arc::new(mag)), ..Material::continuum(&[(28, 9e28)]) };
    let dx = 1024e-9 / n as f64;
    let phi = magnet::phase(&slab(mat, 50e-9), &Window { x0: -512e-9, y0: -512e-9, g: Grid { n, dx } }, Rotation::default()).unwrap();
    let at = |x: f64| phi[n / 2 * n + ((x + 512e-9) / dx) as usize] as f64;
    wavelength(200e3) * ((at(350e-9) - at(150e-9)) / 200e-9).abs() / TAU
}

pub fn run(filter: &str) -> Vec<Point> {
    let mut out = vec![];
    for t in tasks().into_iter().filter(|t| t.name.contains(filter)) {
        let reference = (t.reference)();
        for &k in &t.knobs {
            let t0 = Instant::now();
            let value = (t.f)(k);
            let secs = t0.elapsed().as_secs_f64();
            let err = (value / reference - 1.0).abs();
            out.push(Point { tier: t.tier, task: t.name, knob: k, value, reference, err, secs, ok: err <= t.tol });
            let p = out.last().unwrap();
            println!("T{} {:48} knob {:>8.3e}  {:>11.4e} vs {:>11.4e}  err {:>8.2e} (tol {:.0e})  {:>8.3} s  {}  [{}]", p.tier, p.task, k, value, reference, err, t.tol, secs, if p.ok { "ok" } else { "MISS" }, t.source);
        }
    }
    out
}

/// Error vs time, log-log: every task a colour, the newest revision solid, older ones faint.
/// Rows: revision, task, seconds, error, within tolerance.
pub fn svg(rows: &[(String, String, f64, f64, bool)]) -> String {
    let (w, h, l, b) = (980.0, 600.0, 70.0, 50.0);
    let x = |s: f64| l + (s.max(1e-6).log10() + 6.0) / 9.0 * (w - l - 330.0);
    let y = |e: f64| 10.0 + (1.0 - e.clamp(1e-7, 10.0).log10()) / 8.0 * (h - b - 10.0);
    let uniq = |f: fn(&(String, String, f64, f64, bool)) -> &String| rows.iter().map(f).fold(vec![], |mut v: Vec<&String>, r| { if !v.contains(&r) { v.push(r) } v });
    let names = uniq(|r| &r.1);
    let last = rows.last().map(|r| r.0.clone()).unwrap_or_default();
    let mut s = format!(r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="sans-serif" font-size="11"><rect width="{w}" height="{h}" fill="white"/>"#);
    for d in -6..=3 {
        let _ = write!(s, r#"<line x1="{0}" x2="{0}" y1="10" y2="{1}" stroke="gainsboro"/><text x="{0}" y="{2}" text-anchor="middle">1e{d} s</text>"#, x(10f64.powi(d)), h - b, h - b + 15.0);
    }
    for d in -1..=7 {
        let _ = write!(s, r#"<line x1="{l}" x2="{0}" y1="{1}" y2="{1}" stroke="gainsboro"/><text x="{2}" y="{1}" text-anchor="end">1e{3}</text>"#, w - 330.0, y(10f64.powi(-d)), l - 5.0, -d);
    }
    let _ = write!(s, r#"<text x="{}" y="{}" text-anchor="middle">time</text><text transform="translate(14 {}) rotate(-90)" text-anchor="middle">relative error vs reference</text>"#, (w - 260.0) / 2.0, h - 10.0, h / 2.0);
    for (i, n) in names.iter().enumerate() {
        let c = format!("hsl({} 70% 42%)", i * 360 / names.len().max(1));
        for rev in uniq(|r| &r.0) {
            let op = if *rev == last { 1.0 } else { 0.2 };
            let pts: Vec<_> = rows.iter().filter(|r| &r.0 == rev && &r.1 == *n).map(|r| (x(r.2), y(r.3), r.4)).collect();
            let path: Vec<String> = pts.iter().map(|p| format!("{:.1},{:.1}", p.0, p.1)).collect();
            let _ = write!(s, r#"<polyline points="{}" fill="none" stroke="{c}" opacity="{op}"/>"#, path.join(" "));
            for p in pts {
                let _ = write!(s, r#"<circle cx="{:.1}" cy="{:.1}" r="3.5" fill="{}" stroke="{c}" opacity="{op}"/>"#, p.0, p.1, if p.2 { c.as_str() } else { "white" });
            }
        }
        let _ = write!(s, r#"<circle cx="{}" cy="{}" r="4" fill="{c}"/><text x="{}" y="{}">{n}</text>"#, w - 315.0, 20.0 + 16.0 * i as f64, w - 305.0, 24.0 + 16.0 * i as f64);
    }
    let _ = write!(s, r#"<text x="{}" y="{}">filled: within tolerance · revision {last}</text></svg>"#, w - 315.0, 30.0 + 16.0 * names.len() as f64);
    s
}

/// Where the multislice runs.
pub fn backend() -> &'static str {
    if tem_gpu::available() { "gpu" } else { "cpu" }
}
