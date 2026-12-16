//! TEM twin: column + stage + specimen + objective + detector composed into one `Module`.
//! The expensive, sample-dependent part (render + exit wave + projected densities) is baked over a
//! guard-banded region; views resample from it, so pan, drift and small beam tilts reuse the bake. Rebakes are
//! synchronous (deterministic replay) or background (`sim_live`, stale-but-in-budget frames meanwhile).
//! Per view: absorption and diffuse scattering for the current objective aperture, mass loss, contamination
//! and radiation damage from the dose map. Per frame: transfer function on the guard band, detector.
use em_detector::{Acquisition, Detector};
use rayon::prelude::*;
use std::{collections::{BTreeMap, HashMap}, f64::consts::{PI, TAU}, path::Path, sync::{Arc, mpsc}};
use tem_column::{Geometry, Imager, Knobs};
use tem_optics::*;
use tem_specimen::{BAND, Rotation, Scene, Wave, Window, phase_object, projection_err, propagate, sigma_ee, sigma_in, sigma_out, vint};
use twin_core::*;

pub use {tem_column as column, tem_specimen::{presets, sample}};
pub mod controls;
pub mod frame;
pub mod ladder;
mod prism;
mod stem;
pub mod views;

/// Control defaults (SI). Unlisted controls default to 0.
pub const DEFAULTS: &[(&str, f64)] = &[
    ("ht", 200e3),
    ("gun.heat", 1.1),
    ("c1", 100.0),
    ("c2", 20.0),
    ("cond_ap.r", 50e-6),
    ("mag", 5e4),
    ("exposure", 0.1),
    ("cam.l", 0.25),
    ("view.fft", 1.0),
    ("view.eye", 1.0),
    ("screen.up", 1.0),
    ("cold_trap", 1.0),
    ("eels.offset", -20.0),
    ("eels.disp", 0.5),
];

/// What the console shows an operator (agents see these and the frames); the rest of `obs` is ground truth.
pub const CONSOLE: &[&str] = &[
    "obs.alpha", "obs.camera_frames", "obs.camera_progress", "obs.camera_time", "obs.ccd_burn", "obs.current",
    "obs.defocus", "obs.dose_here", "obs.dose_max", "obs.dose_rate", "obs.dx", "obs.emission", "obs.exchange",
    "obs.fil_wear", "obs.kv", "obs.probe", "obs.probe_alpha", "obs.radius", "obs.saturated", "obs.screen_j",
    "obs.specimen", "obs.stage_moving", "obs.stage_x", "obs.stage_y", "obs.t_lambda", "obs.vacuum", "obs.vacuum_ok",
];

/// Illustrative holder hard stop, not a calibrated instrument specification.
pub const STAGE_LIMIT:f64=70.0*PI/180.0;
pub fn stage_angle(a:f64)->f64 { a.clamp(-STAGE_LIMIT,STAGE_LIMIT) }

/// An n x n image moved so the window moved by d pixels; uncovered pixels take the image mean.
fn slide(im: &[f32], n: usize, d: [f64; 2], s: f64) -> Vec<f32> {
    if im.len() != n * n {
        return im.to_vec();
    }
    let (fill, h) = (im.iter().sum::<f32>() / (n * n) as f32, n as f64 / 2.0);
    let at = |i: usize, d: f64| (((i as f64 + 0.5 - h) * s + h + d).floor() as i64).try_into().ok().filter(|&x: &usize| x < n);
    (0..n * n).map(|i| at(i % n, d[0]).zip(at(i / n, d[1])).map_or(fill, |(x, y)| im[y * n + x])).collect()
}

pub fn ctl(b: &Bus, k: &str) -> f64 {
    let v=b.controls.get(k).copied().or_else(|| DEFAULTS.iter().find(|d| d.0 == k).map(|d| d.1)).unwrap_or(0.0);
    if matches!(k,"stage.a"|"stage.b") { stage_angle(v) } else { v }
}

#[derive(Clone, Copy, Debug)]
pub struct Scope {
    pub cs: f64,
    pub cc: f64,
    /// Cs and Cc (m) of the Lorentz lens that images with the objective off (~8 m, ~0.09 m; Cs-corrector study on a
    /// Titan Lorentz lens, Microsc. Microanal. 2009).
    pub lorentz: [f64; 2],
    /// rms gun energy spread (eV); rms HT and objective-current instabilities (relative).
    pub de_ev: f64,
    pub ht_stab: f64,
    pub lens_stab: f64,
    /// Detector pixel referred to the final image plane, m.
    pub det_px: f64,
    pub det: Detector,
    pub geo: Geometry,
    pub img: Imager,
    /// Goniometer play taken up when a stage move reverses (m), and rms random drift velocity (m/s).
    pub backlash: f64,
    pub wander: f64,
    /// Projector ellipticity of diffraction patterns: fractional stretch and its axis (rad).
    pub ellipticity: [f64; 2],
    /// Specimen exchange through the airlock (s; 10 s is a teaching shortcut, minutes on a real column) and
    /// goniometer XY speed (m/s).
    pub exchange: f64,
    pub stage_speed: f64,
    /// Stage Z travel either side of eucentric (m).
    pub z_travel: f64,
}

impl Scope {
    /// Typical teaching instrument. Replace fields with calibrated values.
    pub fn lab6_200kv() -> Self {
        Self { cs: 1.0e-3, cc: 1.4e-3, lorentz: [8.0, 0.09], de_ev: 0.64, ht_stab: 1e-6, lens_stab: 1e-6, det_px: 20e-6, det: Detector::CCD, geo: Geometry::default(), img: Imager::default(), backlash: 50e-9, wander: 0.02e-9, ellipticity: [0.01, 0.6], exchange: EXCHANGE, stage_speed: 100e-6, z_travel: 0.2e-3 }
    }
    /// Talos F200X / F200i-class: X-FEG (Schottky; 1.8e9 A/cm2/sr at 200 kV, 0.8 eV FWHM), X-TWIN objective, Ceta 16M
    /// (4k, 14 um CMOS). Datasheet targets in validation/talos.md, checked by `talos_meets_its_datasheet`; the HT
    /// and lens stabilities (0.5 ppm) are assumed, chosen to reach the 0.12 nm information limit. Replace with calibrated values.
    pub fn talos_f200x() -> Self {
        let geo = Geometry { src_r: 25e-9, gun_theta: 5e-3, i_sat: 2.8e-6, ..Geometry::default() };
        let det = Detector { dqe0: 0.5, nu0: 0.3, read: 0.3, full: 2e4, white: 0.2 };
        // CompuStage: anti-backlash approach and piezo-fine moves leave ~2 nm of play, not the 50 nm of a
        // teaching goniometer (with 50 nm, joystick moves at 500 kx were swallowed whole).
        Self { cs: 1.2e-3, cc: 1.2e-3, de_ev: 0.34, ht_stab: 0.5e-6, lens_stab: 0.5e-6, det_px: 14e-6, det, geo, wander: 0.008e-9, z_travel: 0.375e-3, backlash: 2e-9, ..Self::lab6_200kv() }
    }
    /// Preset by instrument name.
    pub fn named(name: &str) -> Result<Self, String> {
        match name {
            "jeol-2100" | "" => Ok(Self::lab6_200kv()),
            "talos-f200x" => Ok(Self::talos_f200x()),
            _ => Err(format!("unknown instrument {name}; have jeol-2100, talos-f200x")),
        }
    }
    /// Defocus (m) from a relative energy change `de` at `kv`: Cc de (1 + E/E0) / (1 + E/2E0).
    pub fn chromatic(&self, kv: f64, de: f64) -> f64 {
        let e = QE * kv / (ME * CL * CL);
        self.cc * de * (1.0 + e) / (1.0 + e / 2.0)
    }
    /// rms focal spread (m): gun energy spread and HT ripple (relativistic), objective current noise (f ~ U* / I^2:
    /// twice, and not relativistic).
    pub fn focal_spread(&self, kv: f64) -> f64 {
        self.chromatic(kv, (self.de_ev / kv).hypot(self.ht_stab)).hypot(2.0 * self.cc * self.lens_stab)
    }
}

const TILE: f64 = 1e-9;
/// Max phase error (rad) at the grid's kmax from reusing an exit wave baked at another tilt: 2 pi t dtau k.
const TILT_ERR: f64 = 0.5;
/// Acceptance with no objective aperture (pole-piece bore), rad.
const BETA_OPEN: f64 = 0.1;
/// Specimen exchange (s of instrument time, a few minutes on a side-entry column): the holder comes out and the
/// airlock is pre-pumped (the first 40 %), then the column pumps back down from the airlock's gas until the
/// interlock opens the valves. Specimen-area vacuum (Pa): base, just after insertion, interlock.
pub const EXCHANGE: f64 = 180.0;
const P_BASE: f64 = 1e-5;
const P_INSERT: f64 = 1e-2;
const P_OPEN: f64 = 3e-5;
/// Stage creep after a move: velocity per metre moved (1/s), decay time (s).
const CREEP: f64 = 1e-3;
const CREEP_TAU: f64 = 60.0;
/// Creep speed saturates (m/s): a long move settles like a short one, tens of nm over a minute, not 6 % of it.
const CREEP_MAX: f64 = 0.5e-9;
/// Correlation time of random stage drift (s).
const WANDER_TAU: f64 = 30.0;

/// Exit wave and projected densities over an m x m region (m = n + n/4: n/8 guard band per side).
#[derive(Clone)]
struct Bake {
    id: u64,
    x0: f64,
    y0: f64,
    dx: f64,
    m: usize,
    kv: f64,
    tilt: [f64; 2],
    stage: [f64; 2],
    level: usize,
    /// Oversampling it was computed with (a quick preview is refined in the background).
    over: usize,
    /// Knock-on epoch: fluence step the damage was rendered at (-1: none).
    ko: i64,
    /// Objective off (Lorentz mode): the specimen keeps its magnetization, whose phase the exit wave carries.
    lorentz: bool,
    /// Rendered with atoms (the view's pixel at most ATOMIC_DX when baked).
    atomic: bool,
    /// The dose it shows the damage of.
    exposure: Option<Arc<tem_specimen::Exposure>>,
    /// At the exit face; free space to the reference plane (`to_ref`) follows the view's absorption. The reference
    /// is the specimen's z = 0 plane, the one STAGE Z brings to eucentric height: focus is relative to it, whatever
    /// else the specimen holds.
    exit: Vec<C32>,
    to_ref: f64,
    rho: Vec<tem_specimen::Rho>,
    xid: Vec<u32>,
    xt: Vec<f32>,
}

struct Job {
    scene: Arc<Scene>,
    fft: Arc<Fft2>,
    kv: f64,
    x0: f64,
    y0: f64,
    dx: f64,
    m: usize,
    tilt: [f64; 2],
    stage: [f64; 2],
    level: usize,
    id: u64,
    /// Multislice oversampling (1 or 2): the dynamical calculation runs on a finer grid, then is cut back.
    over: usize,
    ko: i64,
    lorentz: bool,
    exposure: Option<Arc<tem_specimen::Exposure>>,
    /// The bake this one would replace when only the dose epoch moved: kept if knock-on removed nothing new.
    prev: Option<Arc<Bake>>,
}

/// Multislice oversampling. The antialias band (2/3 kmax) of the view's own grid drops beams that matter
/// dynamically in thick crystals: Si [110], 12 nm, direct-beam fraction 0.14 at 0.04 nm pixels vs 0.068 at
/// 0.02 nm (exact many-beam 0.066). Bakes run at half the pixel size (about 4x the work, slices streamed in
/// chunks so memory stays bounded); live frontends show a view-grid preview first.
const OVERSAMPLE: usize = 2;
/// ...but never finer than the specimen needs: a band of 20 /nm (Au [110] 10 nm: direct beam 0.61 against 0.58 at
/// 27 /nm; Si [110] 12 nm converged). Convergence is the specimen's, not the magnification's: past this, zooming
/// in only shrinks the field, so high-magnification bakes are smaller and every zoom-in reuses them.
const DX_FLOOR: f64 = BAND / (2.0 * 20e9);

/// Bake sampling a view wants (`bake_dx`): half its pixel for atom-resolved multislice, never finer than DX_FLOOR; else its own.
fn bake_dx(dx: f64, level: usize, over: usize) -> f64 {
    if level != 0 && dx <= tem_specimen::ATOMIC_DX { (dx / over as f64).max(DX_FLOOR) } else { dx }
}

/// Smallest even 2-3-5-smooth number at least n: fast transforms on the CPU and the GPU alike.
fn smooth235(n: usize) -> usize {
    (n.max(2)..).find(|&k| k % 2 == 0 && [2, 3, 5].iter().fold(k, |k, &p| { let mut k = k; while k % p == 0 { k /= p } k }) == 1).unwrap()
}
/// Slices rendered at a time when streaming.
const CHUNK: usize = 8;

impl Job {
    fn run(self) -> Bake {
        // A new dose epoch: the atoms are checked first (cheap), the multislice only if knock-on took any.
        if let Some(p) = self.prev.as_ref().filter(|p| p.atomic) {
            let (w, rot) = (Window { x0: p.x0, y0: p.y0, g: Grid { n: p.m, dx: p.dx } }, Rotation::new(p.stage));
            let was = self.scene.damage(&w, rot, p.exposure.as_deref());
            if was.is_some() && was == self.scene.damage(&w, rot, self.exposure.as_deref()) {
                return Bake { ko: self.ko, exposure: self.exposure.clone(), ..(**p).clone() };
            }
        }
        let win = Window { x0: self.x0, y0: self.y0, g: Grid { n: self.m, dx: self.dx } };
        let dz = slice_dz(&self.scene, self.dx);
        if self.level != 0 {
            return self.run_multislice(win, dz);
        }
        let s = self.scene.render_rotated(&win, dz, Rotation::new(self.stage), &self.fft, self.exposure.as_deref());
        let mut exit = phase_object(&s, self.kv, self.tilt, &self.fft);
        self.magnetize(&mut exit, &win);
        let to_ref = self.leave(&mut exit, win.g, &self.fft, &s.rho, s.z0 + s.thickness());
        Bake { id: self.id, x0: self.x0, y0: self.y0, dx: self.dx, m: self.m, kv: self.kv, tilt: self.tilt, stage: self.stage, level: self.level, over: self.over, ko: self.ko, lorentz: self.lorentz, atomic: self.dx <= tem_specimen::ATOMIC_DX, exposure: self.exposure.clone(), exit, to_ref, rho: s.rho, xid: s.xid, xt: s.xt }
    }

    /// The exit wave leaves the specimen: absorbed at its exit face `z` (what scatters beyond the bake's band, all
    /// elastic scattering of amorphous continuum, the thermal diffuse part of crystals as continuum, and inelastic
    /// scattering, which leaves the zero-loss image), then carried through free space to the scene's exit plane, where
    /// every bake of the scene (and every tile) ends. Returns the distance on to the reference plane z = 0.
    fn leave(&self, exit: &mut [C32], g: Grid, fft: &Fft2, rho: &[tem_specimen::Rho], z: f64) -> f64 {
        exit.par_iter_mut().zip(absorption(rho, self.kv, g.dx)).for_each(|(e, a)| *e *= a);
        let plane = self.scene.zrange().1;
        if plane != z {
            fft.forward(exit);
            replane_hat(exit, g, self.kv, self.tilt, plane - z);
            fft.inverse(exit);
        }
        -plane
    }

    /// With the objective off, the specimen's magnetization adds its phase at the exit face.
    fn magnetize(&self, exit: &mut [C32], win: &Window) {
        if let Some(phi) = self.lorentz.then(|| tem_specimen::magnet::phase(&self.scene, win, Rotation::new(self.stage))).flatten() {
            exit.iter_mut().zip(&phi).for_each(|(e, &p)| *e *= C32::from_polar(1.0, p));
        }
    }
}

impl Job {
    /// Multislice over the view's field at the sampling it wants (`bake_dx`, on a fast-transform grid), slices rendered
    /// and propagated in chunks (on the GPU when there is one). The exit wave and maps stay on that grid: views at
    /// other magnifications resample them, so a bake is reused for as long as it covers the view.
    fn run_multislice(self, win: Window, dz: f64) -> Bake {
        let field = self.m as f64 * self.dx;
        let nf = smooth235((field / bake_dx(self.dx, self.level, self.over)).round() as usize);
        let fine = Window { x0: win.x0, y0: win.y0, g: Grid { n: nf, dx: field / nf as f64 } };
        let ff = if nf == self.m { self.fft.clone() } else { Arc::new(Fft2::new(nf)) };
        let rot = Rotation::new(self.stage);
        let (_, ns) = self.scene.slice_span(&fine, dz, rot);
        let mut wave = Wave::new(nf);
        let (mut rho, mut xid, mut xt, mut z0) = (vec![], vec![], vec![], 0.0);
        for k0 in (0..ns).step_by(CHUNK) {
            let k1 = (k0 + CHUNK).min(ns);
            let s = self.scene.advance(&mut wave, &fine, dz, rot, &ff, (k0, k1), self.dx, self.exposure.as_deref(), self.kv, self.tilt);
            if k0 == 0 {
                (xid, xt, z0) = (s.xid.clone(), s.xt.clone(), s.z0);
            }
            for r in s.rho {
                match rho.iter_mut().find(|q: &&mut tem_specimen::Rho| q.z == r.z && q.atoms == r.atoms && q.crystal == r.crystal) {
                    Some(q) => q.map.iter_mut().zip(&r.map).for_each(|(a, b)| *a += b),
                    None => rho.push(r),
                }
            }
        }
        if ns > CHUNK {
            tem_specimen::smooth(&mut rho, fine.g, &ff);
        }
        let mut exit = wave.into_vec();
        self.magnetize(&mut exit, &fine);
        let to_ref = self.leave(&mut exit, fine.g, &ff, &rho, z0 + ns as f64 * dz);
        Bake { id: self.id, x0: self.x0, y0: self.y0, dx: fine.g.dx, m: nf, kv: self.kv, tilt: self.tilt, stage: self.stage, level: self.level, over: self.over, ko: self.ko, lorentz: self.lorentz, atomic: self.dx <= tem_specimen::ATOMIC_DX, exposure: self.exposure.clone(), exit, to_ref, rho, xid, xt }
    }
}

/// Amplitude the specimen leaves at its exit face (`Job::leave`), from its density maps on a grid of pixel `dx`.
fn absorption(rho: &[tem_specimen::Rho], kv: f64, dx: f64) -> Vec<f32> {
    let th_b = BAND * wavelength(kv) / (2.0 * dx);
    let xs: Vec<f64> = rho.iter().map(|r| {
        let cut = if r.atoms { th_b } else { 0.0 };
        (if r.crystal { tem_specimen::sigma_tds(r.z, cut, kv) } else { sigma_out(r.z, cut, kv) }) + sigma_in(r.z, kv)
    }).collect();
    let n = rho.first().map_or(0, |r| r.map.len());
    (0..n).into_par_iter().map(|i| (-0.5 * rho.iter().zip(&xs).map(|(r, x)| r.map[i] as f64 * x).sum::<f64>()).exp() as f32).collect()
}

/// Propagate a tilted wave envelope's spectrum from the exit face to a common lab plane: free space, so with Fresnel
/// diffraction at every level (a projection omits it only inside the specimen). The specimen's height is focus.
fn replane_hat(w: &mut [C32], g: Grid, kv: f64, tilt: [f64;2], distance: f64) {
    let l=wavelength(kv);
    w.par_iter_mut().zip(g.kmap(|x,y| C32::from_polar(1.0,
        (-PI*l*distance*(x*x+y*y)-TAU*distance*(x*tilt[0].tan()+y*tilt[1].tan())) as f32)))
        .for_each(|(w,p)|*w*=p);
}

fn slice_dz(s: &Scene, dx: f64) -> f64 {
    let (z0, z1) = s.zrange();
    if dx <= tem_specimen::ATOMIC_DX { 0.25e-9 } else { (4.0 * dx).max((z1 - z0) / 64.0) }
}

type Kernel = (f64, fn(f64) -> f64);
/// Lanczos-3, for waves: exact where the grids align, a flat pass band for sub-pixel shifts and other magnifications.
const LANCZOS: Kernel = (3.0, |x| if x.abs() < 1e-9 { 1.0 } else { let p = PI * x; 3.0 * p.sin() * (p / 3.0).sin() / (p * p) });
/// Tent, for smooth maps (densities, thickness): bilinear, never negative, keeps the mean.
const TENT: Kernel = (1.0, |x| 1.0 - x.abs());

/// A bake grid onto a window through a separable kernel, stretched to the window's pixel where that is the coarser
/// (low-passed to its own Nyquist: no aliasing); clamped at the bake's edge.
fn resample<T: Copy + Default + Send + Sync + std::ops::Mul<f32, Output = T> + std::ops::Add<Output = T>>(b: &Bake, src: &[T], w: &Window, (s, kernel): Kernel) -> Vec<T> {
    let (n, m, r) = (w.g.n, b.m, (w.g.dx / b.dx).max(1.0));
    let taps = |p0: f64, b0: f64| -> Vec<Vec<(usize, f32)>> {
        (0..n).map(|i| {
            let x = (p0 + (i as f64 + 0.5) * w.g.dx - b0) / b.dx - 0.5;
            let ks = ((x - s * r).floor() as i64 + 1)..=((x + s * r).ceil() as i64 - 1);
            let wt: Vec<(usize, f64)> = ks.map(|k| (k.clamp(0, m as i64 - 1) as usize, kernel((k as f64 - x) / r))).collect();
            let s: f64 = wt.iter().map(|t| t.1).sum();
            wt.into_iter().map(|(k, v)| (k, (v / s) as f32)).collect()
        }).collect()
    };
    let (tx, ty) = (taps(w.x0, b.x0), taps(w.y0, b.y0));
    let lo = ty.iter().flatten().map(|t| t.0).min().unwrap_or(0);
    let hi = ty.iter().flatten().map(|t| t.0).max().unwrap_or(0);
    let rows: Vec<T> = (lo..=hi).into_par_iter().flat_map_iter(|y| tx.iter().map(move |t| t.iter().fold(T::default(), |a, &(k, v)| a + src[y * m + k] * v))).collect();
    (0..n * n).into_par_iter().map(|i| ty[i / n].iter().fold(T::default(), |a, &(k, v)| a + rows[(k - lo) * n + i % n] * v)).collect()
}

/// Nearest-neighbour resample (labels).
fn nearest(b: &Bake, src: &[u32], w: &Window) -> Vec<u32> {
    let (n, m) = (w.g.n, b.m);
    let f = |p0: f64, i: usize, b0: f64| (((p0 + (i as f64 + 0.5) * w.g.dx - b0) / b.dx).floor().max(0.0) as usize).min(m - 1);
    (0..n * n).map(|i| src[f(w.y0, i / n, b.y0) * m + f(w.x0, i % n, b.x0)]).collect()
}

/// Diffraction contrast of crystals too coarse to render as atoms: the column approximation with coupled beams
/// (Howie-Whelan many-beam equations, equivalent to Bloch waves). For beams g (lab frame, after stage rotation)
///   d psi_g / dz = 2 pi i s_g psi_g + i pi lambda sum_h U_{g-h} psi_h,   s_g = -(g_z + g.tan(tau) + lambda g^2 / 2),
/// solved exactly as psi(t) = exp(A t) delta_0 by one matrix exponential stepped over a thickness grid up to `tmax`.
/// The matrix is anti-Hermitian, so sum |psi_g|^2 = 1: electrons are conserved without a cap (mean and high-angle
/// absorption are applied separately; anomalous absorption is not included). Returns per thickness the intensity
/// taken from the direct beam and the part that passes the objective aperture (centre `off`, semi-angle `beta`).
#[allow(clippy::too_many_arguments)]
fn column(g: &[[f64; 3]], u: impl Fn(usize, usize) -> C64, kv: f64, rotation: Rotation, bt: [f64; 2], off: [f64; 2], beta: f64, tmax: f64) -> Vec<(f32, f32)> {
    let (l, n) = (wavelength(kv), g.len());
    let g: Vec<[f64; 3]> = g.iter().map(|&g| rotation.apply(g)).collect();
    let s: Vec<f64> = g.iter().map(|g| -(g[2] + g[0] * bt[0].tan() + g[1] * bt[1].tan() + 0.5 * l * (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]))).collect();
    let inside: Vec<bool> = g.iter().map(|g| (l * g[0] + bt[0] - off[0]).hypot(l * g[1] + bt[1] - off[1]) <= beta).collect();
    // Rows every <= 0.5 nm (extinction distances are tens of nm), at least XT.
    let rows = ((tmax / 0.5e-9).ceil() as usize + 1).clamp(XT, 4096);
    let dt = tmax / (rows - 1) as f64;
    let a: Vec<C64> = (0..n * n).map(|k| {
        let (i, j) = (k / n, k % n);
        dt * (C64::new(0.0, PI * l) * u(i, j) + if i == j { C64::new(0.0, 2.0 * PI * s[i]) } else { C64::default() })
    }).collect();
    let e = expm(&a, n);
    let mut psi = vec![C64::default(); n];
    psi[0] = C64::new(1.0, 0.0);
    (0..rows).map(|_| {
        let row = ((1.0 - psi[0].norm_sqr()) as f32, (1..n).filter(|&i| inside[i]).map(|i| psi[i].norm_sqr()).sum::<f64>() as f32);
        psi = (0..n).map(|i| (0..n).map(|j| e[i * n + j] * psi[j]).sum()).collect();
        row
    }).collect()
}

/// exp(A) of a small dense complex matrix: scaling and squaring with a 16-term Taylor series.
fn expm(a: &[C64], n: usize) -> Vec<C64> {
    let norm = (0..n).map(|j| (0..n).map(|i| a[i * n + j].norm()).sum::<f64>()).fold(0.0, f64::max);
    let k = (norm / 0.5).log2().ceil().max(0.0) as i32;
    let b: Vec<C64> = a.iter().map(|x| x / 2f64.powi(k)).collect();
    let mul = |x: &[C64], y: &[C64]| -> Vec<C64> { (0..n * n).map(|ij| (0..n).map(|q| x[ij / n * n + q] * y[q * n + ij % n]).sum()).collect() };
    let mut e: Vec<C64> = (0..n * n).map(|ij| C64::new((ij / n == ij % n) as u8 as f64, 0.0)).collect();
    let mut term = e.clone();
    for m in 1..=16 {
        term = mul(&term, &b).into_iter().map(|x| x / m as f64).collect();
        e.iter_mut().zip(&term).for_each(|(e, t)| *e += t);
    }
    for _ in 0..k {
        e = mul(&e, &e);
    }
    e
}

/// Coupled column for a crystal part. All beams with |g| <= 20 /nm: the 40 nearest the Ewald sphere are solved
/// exactly, the rest enter as Bethe potentials (second-order perturbation),
///   U'_gh = U_{g-h} - sum_w U_{g-w} U_{w-h} / (2K s_w),
/// which converges like the full calculation at a fraction of the cost (Si [110], 12 nm: 40 strong beams plus the
/// weak ones agree with ~370 exact beams; 47 exact beams alone are far from converged). Lobato structure factors.
/// `strong` beams solved exactly, the rest folded in as Bethe potentials.
#[allow(clippy::too_many_arguments)]
fn many_beam(lat: &tem_specimen::Lattice, kv: f64, rotation: Rotation, bt: [f64; 2], off: [f64; 2], beta: f64, tmax: f64, strong: usize) -> Vec<(f32, f32)> {
    let l = wavelength(kv);
    // To 30 /nm: heavy atoms (Au) couple strongly to high orders; 20 /nm overstates Au (200) dark field 4x.
    let mut beams = tem_specimen::beam_list(lat, 30e9);
    let exc = |g: &[f64; 3]| {
        let g = rotation.apply(*g);
        -(g[2] + g[0] * bt[0].tan() + g[1] * bt[1].tan() + 0.5 * l * (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]))
    };
    let mut cache: HashMap<[i64; 3], C64> = HashMap::new();
    let mut u = |a: [i64; 3], b: [i64; 3]| {
        let d = [0, 1, 2].map(|k| a[k] - b[k]);
        *cache.entry(d).or_insert_with(|| tem_specimen::potential_coeff(lat, kv, d))
    };
    // Strongest first by Bethe strength |s_g| / |U_g| (excitation error alone keeps weak beams near the Ewald sphere).
    let w: HashMap<[i64; 3], f64> = beams.iter().map(|b| (b.0, exc(&b.1).abs() / u(b.0, [0; 3]).norm().max(1e-30))).collect();
    beams[1..].sort_by(|a, b| w[&a.0].total_cmp(&w[&b.0]));
    let ns = beams.len().min(strong);
    let k2 = 2.0 / l;
    let mut ub: Vec<C64> = (0..ns * ns).map(|k| u(beams[k / ns].0, beams[k % ns].0)).collect();
    for w in &beams[ns..] {
        let sw = k2 * exc(&w.1);
        let (to, from): (Vec<C64>, Vec<C64>) = (0..ns).map(|i| (u(beams[i].0, w.0), u(w.0, beams[i].0))).unzip();
        for i in 0..ns {
            for j in 0..ns {
                ub[i * ns + j] -= to[i] * from[j] / sw;
            }
        }
    }
    let g: Vec<[f64; 3]> = beams[..ns].iter().map(|b| b.1).collect();
    column(&g, |i, j| ub[i * ns + j], kv, rotation, bt, off, beta, tmax)
}

const XT: usize = 128;

/// Centre n x n of an m x m array.
fn crop<T: Copy>(a: &[T], m: usize, n: usize) -> Vec<T> {
    let o = (m - n) / 2;
    (0..n * n).map(|i| a[(i / n + o) * m + i % n + o]).collect()
}

/// Dose (e m^-2) everywhere the beam has been, on a tile pyramid: each step deposits on the level
/// whose tiles resolve the beam disk (<= 32 per radius), so a 70 um spread beam costs as little as a focused one.
/// Kept per accelerating voltage (1 kV bins): knock-on cross sections depend on it. Alongside, per tile, the H2
/// radiolysis has made that the specimen still holds (as 300 kV e m^-2, leaking out over the material's escape
/// time): [now, at time, most ever].
#[derive(Default, Clone)]
struct Dose(HashMap<(u32, u32, i64, i64), f64>, u64, Vec<u32>, HashMap<(u32, i64, i64), [f64; 3]>);

impl Dose {
    fn tile(l: u32) -> f64 {
        TILE * (1u64 << l) as f64
    }
    #[allow(clippy::too_many_arguments)]
    fn deposit(&mut self, c: [f64; 2], axes: [f64; 3], rectangle: bool, d: f64, rotation: Rotation, kv: f64, now: f64, escape: f64) {
        let [a, b, phi] = axes;
        if a <= 0.0 || b <= 0.0 || d <= 0.0 { return; }
        let kb = (kv / 1e3).round() as u32;
        if !self.2.contains(&kb) { self.2.push(kb); }
        let c=rotation.plane(c);
        let (cs,sn)=(phi.cos(),phi.sin());
        let u=rotation.plane([a*cs,a*sn]); let v=rotation.plane([-b*sn,b*cs]);
        let ext=[0,1].map(|i|if rectangle { u[i].abs()+v[i].abs() } else { u[i].hypot(v[i]) });
        let r=ext[0].max(ext[1]);
        let l = ((r / TILE / 32.0).log2().ceil().max(0.0) as u32).min(40);
        let t = Self::tile(l);
        let ti = |x: f64| (x / t).floor() as i64;
        let mut tiles = Vec::new();
        for ty in ti(c[1] - ext[1])..=ti(c[1] + ext[1]) {
            for tx in ti(c[0] - ext[0])..=ti(c[0] + ext[0]) {
                let weight = (0..16).filter(|i| {
                    let (x, y) = ((tx as f64 + ((i % 4) as f64 + 0.5) / 4.0) * t - c[0], (ty as f64 + ((i / 4) as f64 + 0.5) / 4.0) * t - c[1]);
                    let [x,y,_]=rotation.apply([x,y,0.0]);
                    let (u, v) = ((cs * x + sn * y) / a, (-sn * x + cs * y) / b);
                    if rectangle { u.abs() <= 1.0 && v.abs() <= 1.0 } else { u * u + v * v <= 1.0 }
                }).count() as f64 / 16.0;
                if weight > 0.0 { tiles.push((tx, ty, weight)); }
            }
        }
        // Conserve integrated incident electrons even for sub-tile probes and boundary cells.
        if tiles.is_empty() { tiles.push((ti(c[0]), ti(c[1]), 1.0)); }
        // Fluence is per beam-normal area; its material-plane footprint grows by 1/|n_z|.
        let area = (if rectangle { 4.0 * a * b } else { PI * a * b }) / rotation.0[2][2].abs();
        let scale = area / (t * t * tiles.iter().map(|x| x.2).sum::<f64>());
        let gas = if escape > 0.0 { tem_specimen::radiolysis::at_300kv(&[(kv, 1.0)]) } else { 0.0 };
        for &(tx, ty, weight) in &tiles {
            *self.0.entry((kb, l, tx, ty)).or_default() += d * weight * scale;
            if gas > 0.0 {
                let g = self.3.entry((l, tx, ty)).or_insert([0.0, now, 0.0]);
                g[0] = g[0] * (-(now - g[1]) / escape).exp() + d * weight * scale * gas;
                g[1] = now;
            }
        }
        self.1 |= 1 << l;
        // The most ever held is the peak of the gas summed over every level (a beam that changes size deposits on
        // another level), each decayed to now: it rises only at deposits, so it is updated here, per tile centre.
        if gas > 0.0 {
            for &(tx, ty, _) in &tiles {
                let (x, y) = ((tx as f64 + 0.5) * t, (ty as f64 + 0.5) * t);
                let held: f64 = (0..64).filter(|k| self.1 >> k & 1 == 1).filter_map(|k| self.3.get(&(k, (x / Self::tile(k)).floor() as i64, (y / Self::tile(k)).floor() as i64))).map(|g| g[0] * (-(now - g[1]) / escape).exp()).sum();
                let g = self.3.get_mut(&(l, tx, ty)).unwrap();
                g[2] = g[2].max(held);
            }
        }
    }
    fn projected(&self, x:f64, y:f64, rotation:Rotation)->f64 {
        let [x,y]=rotation.plane([x,y]); self.at(x,y)
    }
    fn at(&self, x: f64, y: f64) -> f64 {
        self.at_kv(x, y).iter().map(|p| p.1).sum()
    }
    /// (V, e m^-2) per voltage the beam has used.
    fn at_kv(&self, x: f64, y: f64) -> Vec<(f64, f64)> {
        self.2.iter().map(|&v| (v as f64 * 1e3, (0..64).filter(|l| self.1 >> l & 1 == 1).filter_map(|l| self.0.get(&(v, l, (x / Self::tile(l)).floor() as i64, (y / Self::tile(l)).floor() as i64))).sum())).collect()
    }
    /// The most H2 held at a point (300 kV e m^-2).
    fn trapped(&self, x: f64, y: f64) -> f64 {
        (0..64).filter(|l| self.1 >> l & 1 == 1).filter_map(|l| self.3.get(&(l, (x / Self::tile(l)).floor() as i64, (y / Self::tile(l)).floor() as i64))).map(|g| g[2]).fold(0.0, f64::max)
    }
    /// The tiles over a specimen-plane rectangle.
    fn snapshot(&self, lo: [f64; 2], hi: [f64; 2]) -> Dose {
        let mut out = Dose(HashMap::new(), self.1, self.2.clone(), HashMap::new());
        for l in (0..64).filter(|l| self.1 >> l & 1 == 1) {
            let (t, f) = (Self::tile(l), |x: f64, t: f64| (x / t).floor() as i64);
            for &v in &self.2 {
                for ty in f(lo[1], t)..=f(hi[1], t) {
                    for tx in f(lo[0], t)..=f(hi[0], t) {
                        if let Some(&d) = self.0.get(&(v, l, tx, ty)) {
                            out.0.insert((v, l, tx, ty), d);
                        }
                        if let Some(&g) = self.3.get(&(l, tx, ty)) {
                            out.3.insert((l, tx, ty), g);
                        }
                    }
                }
            }
        }
        out
    }
}

/// Convergent illumination: every beam becomes a disk of the illumination semi-angle r (px).
fn disk_conv(p: &[f32], r: f64, fft: &Fft2) -> Vec<f32> {
    let n = fft.n();
    // The disk's spectrum (normalised) depends on n and r only: built once per pair, not per frame.
    let k = tem_optics::memo(tem_optics::key(&[n as f64, r]), || {
        let mut k = Grid { n, dx: 1.0 / n as f64 }.kmap(|x, y| C32::new(smooth_disk(x.hypot(y), r, 0.5) as f32, 0.0));
        let s: f32 = k.iter().map(|c| c.re).sum();
        fft.forward(&mut k);
        k.into_iter().map(|c| c / s).collect::<Vec<C32>>()
    });
    let mut a: Vec<C32> = p.iter().map(|&x| C32::new(x, 0.0)).collect();
    fft.forward(&mut a);
    a.iter_mut().zip(k.iter()).for_each(|(a, k)| *a *= k);
    fft.inverse(&mut a);
    a.into_iter().map(|c| c.re.max(0.0)).collect()
}

fn smooth_disk(r: f64, radius: f64, edge: f64) -> f64 {
    (0.5 - (r - radius) / (2.0 * edge)).clamp(0.0, 1.0)
}

/// STEM probe semi-angle: set by the condenser aperture (10 um radius ~ 10 mrad).
fn probe_alpha(b: &Bus) -> f64 {
    ctl(b, "cond_ap.r") * 1000.0
}

/// STEM detectors: (inner, outer) collection semi-angles (rad) for HAADF, ADF, BF.
/// Frozen-phonon configurations averaged in multislice STEM.
const PHONONS: u64 = 8;
const STEM_DET: [(f64, f64); 3] = [(0.07, 0.2), (0.03, 0.07), (0.0, 0.01)];

/// Mean plasmon loss (eV): sets the chromatic blur of inelastically scattered electrons.
const E_PLASMON: f64 = 20.0;

/// Bulk plasmon energy (eV) of a material dominated by element z (free-electron and measured values, rounded):
/// ice/organics ~21-24, amorphous carbon 25, Al 15, Si 16.7, Cu 19, Au/Pt ~25, heavy stains ~30. Weighted by each
/// species' inelastic scattering in the view, it sets the chromatic blur of the energy-loss image.
fn plasmon(z: u8) -> f64 {
    match z {
        1 => 21.0,
        6 => 25.0,
        7 | 8 => 22.0,
        12 => 10.6,
        13 => 15.0,
        14 => 16.7,
        22 => 17.0,
        26 => 22.0,
        29 => 19.0,
        47 => 25.0,
        76 | 92 => 30.0,
        78 | 79 => 25.0,
        _ => E_PLASMON,
    }
}

/// Gaussian-like blur (sigma in px) of an m x m map: three running-sum box passes per axis, O(m^2) for any sigma.
fn gauss(a: &mut [f32], m: usize, sigma: f64) {
    if sigma < 0.3 {
        return;
    }
    let r = (((4.0 * sigma * sigma + 1.0).sqrt() - 1.0) / 2.0).round().max(1.0) as usize;
    let line = |v: &mut [f32], stride: usize, buf: &mut Vec<f32>| {
        for _ in 0..3 {
            buf.clear();
            buf.extend((0..m).map(|i| v[i * stride]));
            let (mut s, mut k) = (0.0f32, 0.0f32);
            for i in 0..=r.min(m - 1) {
                s += buf[i];
                k += 1.0;
            }
            for i in 0..m {
                v[i * stride] = s / k;
                if i + r + 1 < m {
                    s += buf[i + r + 1];
                    k += 1.0;
                }
                if i >= r {
                    s -= buf[i - r];
                    k -= 1.0;
                }
            }
        }
    };
    a.par_chunks_mut(m).for_each(|row| line(row, 1, &mut vec![]));
    let mut t: Vec<f32> = (0..m * m).map(|i| a[(i % m) * m + i / m]).collect();
    t.par_chunks_mut(m).for_each(|col| line(col, 1, &mut vec![]));
    a.iter_mut().enumerate().for_each(|(i, x)| *x = t[(i % m) * m + i / m]);
}

/// Separable box blur of radius r px (n x n), for the small-angle spread of inelastic electrons in a pattern.
fn box_blur(p: &[f32], n: usize, r: usize) -> Vec<f32> {
    let pass = |src: &[f32], sx: usize, sy: usize| -> Vec<f32> {
        (0..n * n).map(|i| {
            let (x, y) = ((i % n) as i64, (i / n) as i64);
            let (mut s, mut k) = (0.0, 0.0);
            for d in -(r as i64)..=r as i64 {
                let (u, v) = (x + d * sx as i64, y + d * sy as i64);
                if (0..n as i64).contains(&u) && (0..n as i64).contains(&v) {
                    s += src[v as usize * n + u as usize];
                    k += 1.0;
                }
            }
            s / k
        }).collect()
    };
    pass(&pass(p, 1, 0), 0, 1)
}

/// Area (m^2) common to two disks with centre distance d.
fn lens_area(r1: f64, r2: f64, d: f64) -> f64 {
    if d >= r1 + r2 {
        return 0.0;
    }
    if d <= (r1 - r2).abs() {
        return PI * r1.min(r2).powi(2);
    }
    let a = |r: f64, s: f64| r * r * ((d * d + r * r - s * s) / (2.0 * d * r)).clamp(-1.0,1.0).acos();
    a(r1, r2) + a(r2, r1) - 0.5 * ((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)).sqrt()
}

/// Elliptical beam intersected by a circular selected-area aperture.
fn selected_area([a,b,phi]:[f64;3], offset:[f64;2], r:f64)->f64 {
    let d=offset[0].hypot(offset[1]);
    if r<=0.0 || d+a.max(b)<=r { return PI*a*b; }
    if d>=r+a.max(b) { return 0.0; }
    if d+r<=a.min(b) { return PI*r*r; }
    if a==b { return lens_area(a,r,d); }
    let (cs,sn)=(phi.cos(),phi.sin());
    let (cx,cy)=(offset[0]*cs+offset[1]*sn,-offset[0]*sn+offset[1]*cs);
    let (lo,hi)=((-a).max(cx-r),a.min(cx+r));
    if lo>=hi { return 0.0; }
    let (mid,half)=((lo+hi)/2.0,(hi-lo)/2.0);
    // Smooth endpoint square roots with x=mid+half*sin(t).
    (0..512).map(|i| {
        let t=PI*((i as f64+0.5)/512.0-0.5); let x=mid+half*t.sin();
        let e=b*(1.0-(x/a).powi(2)).max(0.0).sqrt();
        let c=(r*r-(x-cx).powi(2)).max(0.0).sqrt();
        (e.min(cy+c)-(-e).max(cy-c)).max(0.0)*half*t.cos()*PI/512.0
    }).sum()
}

/// Low dose (0 off, 1 search, 2 focus, 3 exposure): each state remembers its own optics; leaving one stores it,
/// entering one recalls it. First visits: search = 2 kx image; focus = the exposure optics with beam and image
/// shifted together beside the target by more than a beam diameter (it burns there, not here); exposure = the
/// optics set up before entering.
fn low_dose(stored: &mut [BTreeMap<String, f64>; 3], val: impl Fn(&str) -> f64, from: usize, to: usize) -> Vec<(String, f64)> {
    const KEYS: [&str; 10] = ["mag", "c2", "beam.shift_x", "beam.shift_y", "image.shift_x", "image.shift_y", "obj.focus", "mode", "cam.l", "exposure"];
    let now: BTreeMap<String, f64> = KEYS.iter().map(|k| (k.to_string(), val(k))).collect();
    if from == 0 && stored[2].is_empty() {
        stored[2] = now.clone();
    }
    if from > 0 {
        stored[from - 1] = now.clone();
    }
    if to == 0 {
        return vec![];
    }
    if stored[to - 1].is_empty() {
        let mut m = stored[2].clone();
        match to {
            1 => m.extend([("mag".into(), 2000.0), ("mode".into(), 0.0)]),
            2 => {
                let off = (2.2 * val("obs.radius")).max(400e-9);
                for k in ["beam.shift_x", "image.shift_x"] {
                    *m.get_mut(k).unwrap() += off;
                }
            }
            _ => {}
        }
        stored[to - 1] = m;
    }
    stored[to - 1].clone().into_iter().collect()
}

/// Absorption of the two-beam Bloch waves: anomalous xi_g / xi'_g and its share of the mean absorption (typical of
/// strong low-order reflections: Si 220 at 200 kV, 0.05 of 0.07).
const ANOMALOUS: [f64; 2] = [0.05, 0.7];

/// Kikuchi lines and bands: the diffuse background `halo` (radial, per pixel, centred on the direct beam at `beam`,
/// back-focal-plane pixels) Bragg-reflected by the planes of the crystals the beam crosses (lattice, path t), so
/// they are fixed to the crystal, not to the beam. For each reflection g, two-beam, depth-averaged over a source
/// spread through t (by reciprocity), at excitation w: diffuse electrons exchange with the direction k + g (the
/// pair's excess line away from the beam, deficit line toward it), and the two Bloch waves' unequal absorption
/// modulates where they are generated (bands, also at a symmetric zone axis), as first-order two-beam theory gives
/// (-mu_g / mu_0 w / (1 + w^2) for thin crystals), with the exponentials for thick ones. Thin crystals show neither. The
/// additive term per detector pixel (pattern centre at n/2, projector shift `ds` pixels); lines of the `lines`
/// strongest reflections within the pattern, each a profile of w alone, tabulated.
#[allow(clippy::too_many_arguments)]
fn kikuchi(crystals: &[(&tem_specimen::Lattice, f64)], rotation: Rotation, kv: f64, n: usize, dk: f64, ds: [i64; 2], beam: [f64; 2], halo: &[f32], lines: usize) -> Vec<f32> {
    const W: f64 = 50.0;
    const STEPS: usize = 2048;
    let (kk, h) = (1.0 / wavelength(kv), n as f64 / 2.0);
    let d = |b: [f64; 2]| halo.get((b[0] - beam[0]).hypot(b[1] - beam[1]) as usize).copied().unwrap_or(0.0);
    let mut out = vec![0f32; n * n];
    for &(lat, t) in crystals {
        let mut gs = tem_specimen::reflections(lat, kv, 0.75 * n as f64 * dk);
        gs.sort_by(|a, b| a.1.total_cmp(&b.1));
        for (gv, xi) in gs.into_iter().take(lines) {
            let (g, mu) = (rotation.apply(gv), TAU * ANOMALOUS[0] / xi);
            let mu0 = mu / ANOMALOUS[1];
            let gg = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            // Exchange probability and generation modulation as functions of w.
            let table: Vec<[f32; 2]> = (0..=STEPS).map(|i| {
                let w = W * (2.0 * i as f64 / STEPS as f64 - 1.0);
                let (a, sg) = (1.0 / (1.0 + w * w).sqrt(), (1.0 + w * w).sqrt() / xi);
                // Two beams hold within a few rocking-curve widths of the Bragg condition; beyond, others take over.
                let depth = (1.0 - (TAU * sg * t).sin() / (TAU * sg * t)) / (1.0 + (w / 8.0).powi(2));
                let born = (-mu0 * t).exp() * (1.0 - (mu * a * t).cosh() - w * a * (mu * a * t).sinh()) / -(-mu0 * t).exp_m1();
                [(0.5 * depth * a * a) as f32, (born * depth) as f32]
            }).collect();
            out.par_chunks_mut(n).enumerate().for_each(|(y, row)| {
                for (x, o) in row.iter_mut().enumerate() {
                    let b = [x as f64 - h - ds[0] as f64, y as f64 - h - ds[1] as f64];
                    let q = [b[0] * dk, b[1] * dk];
                    let kz = (kk * kk - q[0] * q[0] - q[1] * q[1]).sqrt();
                    let w = -xi * (q[0] * g[0] + q[1] * g[1] + kz * g[2] + 0.5 * gg) / kk;
                    if w.abs() >= W {
                        continue;
                    }
                    let [p, m] = table[((w / W + 1.0) * 0.5 * STEPS as f64).round() as usize];
                    let here = d(b);
                    *o += p * (d([b[0] + g[0] / dk, b[1] + g[1] / dk]) - here) + m * here;
                }
            });
        }
    }
    out
}

/// Diffraction pattern on the detector (n x n, centred): rotated by `rot` and stretched by 1 + e along the axis at
/// `phi` (1 - e across), bilinear.
fn warp(src: &[f32], n: usize, rot: f64, [e, phi]: [f64; 2]) -> Vec<f32> {
    let (cs, sn, ce, se, h) = (rot.cos(), rot.sin(), phi.cos(), phi.sin(), n as f64 / 2.0);
    (0..n * n).into_par_iter().map(|i| {
        let (x, y) = ((i % n) as f64 + 0.5 - h, (i / n) as f64 + 0.5 - h);
        let (p, q) = (cs * x + sn * y, -sn * x + cs * y);
        let (a, b) = ((ce * p + se * q) / (1.0 + e), (-se * p + ce * q) / (1.0 - e));
        let (u, v) = (ce * a - se * b + h - 0.5, se * a + ce * b + h - 0.5);
        let (u0, v0) = (u.floor(), v.floor());
        if u0 < 0.0 || v0 < 0.0 || u0 >= (n - 1) as f64 || v0 >= (n - 1) as f64 {
            return 0.0;
        }
        let (fx, fy, k) = ((u - u0) as f32, (v - v0) as f32, v0 as usize * n + u0 as usize);
        (src[k] * (1.0 - fx) + src[k + 1] * fx) * (1.0 - fy) + (src[k + n] * (1.0 - fx) + src[k + n + 1] * fx) * fy
    }).collect()
}

pub struct Tem {
    pub scope: Scope,
    pub library: Arc<Vec<Arc<Scene>>>,
    pub scene: Arc<Scene>,
    /// Background rebakes (interactive frontends); off = deterministic.
    pub async_bake: bool,
    /// Multislice oversampling of atom-resolved bakes (default 2; 1 is fine for thin specimens and 4x faster).
    pub oversample: usize,
    /// Interactive frontends: cheaper images while the optics change, refined once they rest 0.25 s.
    pub interactive: bool,
    still: f64,
    /// Time since the operator last changed a control (and a fingerprint of the controls): a browser worker
    /// refines its bake only once they rest. Optics of the last image, to tell a moving control from drift.
    calm: f64,
    controls: u64,
    last_im: Option<Imaging>,
    cur: usize,
    /// Seconds until the column valves open after an exchange (0: in), and the samples added to this microscope.
    exchange: f64,
    rescan: f64,
    pub samples: Vec<String>,
    n: usize,
    m: usize,
    /// The padded size in use (`m` at least): the image's reach sets it.
    mv: usize,
    seed: u64,
    fft: Fft2,
    fftm: Arc<Fft2>,
    lv: [Fidelity; 2],
    level: usize,
    bake: Option<Arc<Bake>>,
    pending: Option<mpsc::Receiver<Bake>>,
    bakes: u64,
    vkey: Option<[i64; 15]>,
    /// When contamination alone last re-processed the view (s).
    contam_t: f64,
    /// Diffraction: diffuse halo per radius bin (electrons per incident electron per px), mean zero-loss
    /// fraction, and t / lambda_inelastic at the window centre.
    halo: Vec<f32>,
    zl: f64,
    tlam: f64,
    /// Mean plasmon energy (eV) of what is in view, weighted by inelastic scattering.
    ep: f64,
    /// Coupled-column tables per crystal part and optical state (they do not depend on the view: panning reuses them).
    columns: HashMap<(u32, [i64; 9]), Arc<(f64, Vec<(f32, f32)>)>>,
    /// STEM: spectrum of the detector's object function (m x m), probe PSF spectrum cache, probe rms radius (m).
    stem_hat: Vec<C32>,
    ee_hat: Vec<C32>,
    psf: Option<(Imaging, Grid, u64, Vec<C32>)>,
    probe_rms: f64,
    /// Column-approximation maps (n x n): direct-beam factor and diffracted intensity through the aperture.
    xd: Vec<f32>,
    xa: Vec<f32>,
    image: Option<(Imaging, Grid, Vec<f32>, bool)>,
    /// Live: the full focal-series image being computed off the simulation thread, for these optics and view.
    ensemble: Option<((Imaging, [i64; 15]), mpsc::Receiver<Vec<f32>>)>,
    /// The current bake's spectrum on its own grid (exact resampling of the exit wave onto a view of its field).
    bake_hat: Option<(u64, Arc<Vec<C32>>, Arc<Fft2>)>,
    /// Intensity of the bake's electrons the view cannot carry but the aperture passes: (bake, [beta, Nyquist], map).
    crop_map: Option<(u64, [u64; 2], Vec<f32>)>,
    foot: Option<([u64; 6], Vec<f64>)>,
    /// Processed view (m x m, real space and spectrum) and diffuse background (n x n).
    psi: Vec<C32>,
    psi_hat: Vec<C32>,
    bg: Vec<f32>,
    drift: [f64; 2],
    vel: [f64; 2],
    /// Where the specimen actually is (m): the commanded stage position less the goniometer's play.
    last_stage: Option<[f64; 2]>,
    wander: [f64; 2],
    /// Beam-induced specimen velocity (m/s), applied next step; where the beam was (specimen plane, m).
    bim: [f64; 2],
    beam_at: Option<[f64; 2]>,
    dose: Dose,
    stored_dose: HashMap<usize, Dose>,
    /// Peak dose in the last view (e m^-2): paces knock-on rebakes.
    dmax: f64,
    psd: Vec<f32>,
    mtf: Vec<f32>,
    frame: u64,
    camera: Acquisition,
    camera_key: Option<[u64; 6]>,
    phosphor: Vec<f32>,
    /// Window position (px) of the frame and phosphor on show: while a new view bakes, they slide with the stage.
    seen_q: [f64; 2],
    /// Pixel size of the frame on show; where the view was without drift, and for how long it has rested.
    seen_dx: f64,
    was: [f64; 3],
    rest: f64,
    /// One thread, real time (the browser): see `sim_with`.
    pub realtime: bool,
    /// The view moved this step (pan or a new bake), not just the optics.
    view_moved: bool,
    fft_key: Option<(Imaging, [i64; 15])>,
    /// Ground truth for analysis (not an operator's view): projected atom density in view (m^-2).
    truth: Arc<Image>,
    /// Detectors reading each frame's physics beyond the camera (`views`): EDS and EELS by default.
    pub views: Vec<Box<dyn views::View>>,
    /// The view's projected density per element (m^-2) and t / lambda, n x n, for the views.
    rho_n: Vec<(u8, Vec<f32>)>,
    tl_n: Vec<f32>,
    /// The dose the last bake rendered damage from; the last convergent-beam pattern and its key.
    exposure: Option<Arc<tem_specimen::Exposure>>,
    cbed: Option<([u64; 6], Imaging, Vec<f32>)>,
    prism: Option<([u64; 8], Imaging, Vec<f32>)>,
    /// Low-dose state and the optics each state keeps.
    ld: (usize, [BTreeMap<String, f64>; 3]),
}

impl Tem {
    pub fn new(scope: Scope, library: Vec<Arc<Scene>>, cur: usize, n: usize, seed: u64) -> Self {
        let m = n + n / 4;
        Self {
            scope,
            scene: library[cur].clone(),
            library: Arc::new(library),
            async_bake: false,
            oversample: OVERSAMPLE,
            interactive: false,
            still: 0.0,
            calm: 0.0,
            controls: 0,
            last_im: None,
            cur,
            exchange: 0.0,
            rescan: 0.0,
            samples: vec![],
            n,
            m,
            seed,
            fft: Fft2::new(n),
            fftm: Arc::new(Fft2::new(m)),
            mv: m,
            lv: [Fidelity { name: "projection", cost: 1.0, err: f64::MAX }, Fidelity { name: "multislice", cost: 64.0, err: 0.01 }],
            level: 0,
            bake: None,
            pending: None,
            bakes: 0,
            vkey: None,
            contam_t: f64::NEG_INFINITY,
            image: None,
            ensemble: None,
            bake_hat: None,
            crop_map: None,
            foot: None,
            psi: vec![],
            psi_hat: vec![],
            bg: vec![],
            xd: vec![],
            xa: vec![],
            halo: vec![],
            columns: HashMap::new(),
            zl: 1.0,
            tlam: 0.0,
            ep: E_PLASMON,
            stem_hat: vec![],
            ee_hat: vec![],
            psf: None,
            probe_rms: 0.0,
            drift: [0.0; 2],
            vel: [0.0; 2],
            last_stage: None,
            wander: [0.0; 2],
            bim: [0.0; 2],
            beam_at: None,
            dose: Dose::default(),
            stored_dose: HashMap::new(),
            dmax: 0.0,
            psd: vec![],
            mtf: scope.det.mtf(n),
            frame: 0,
            camera: Acquisition::default(),
            camera_key: None,
            phosphor: vec![0.0; n * n],
            fft_key: None,
            seen_q: [0.0; 2],
            seen_dx: 0.0,
            was: [0.0; 3],
            rest: 0.0,
            realtime: false,
            view_moved: false,
            truth: Arc::new(Image { w: 0, h: 0, px: vec![] }),
            views: vec![Box::new(views::Eds), Box::new(views::Eels)],
            rho_n: vec![],
            tl_n: vec![],
            exposure: None,
            cbed: None,
            prism: None,
            ld: Default::default(),
        }
    }
    /// The bake's exit wave on a view window. Same field as the bake (a fresh bake, or the view panned within it):
    /// exact, its central spectrum with the offset as a phase ramp, one transform at the view's size. Another
    /// field (zoomed): Lanczos, low-passed to the view's Nyquist.
    fn exit_on(&mut self, b: &Bake, w: &Window) -> Vec<C32> {
        let (n, field) = (w.g.n, b.m as f64 * b.dx);
        if (n as f64 * w.g.dx - field).abs() > 1e-6 * field || n > b.m {
            return resample(b, &b.exit, w, LANCZOS);
        }
        let (hat, m) = (self.hat(b).0, b.m);
        // Pixel centre to pixel centre (a transform's samples sit on the corners of its grid).
        let c = 0.5 * (w.g.dx - b.dx);
        let (ox, oy, s) = (w.x0 - b.x0 + c, w.y0 - b.y0 + c, (n * n) as f32 / (m * m) as f32);
        let idx = |p: usize| if p < n / 2 { p } else { m - (n - p) };
        let mut e: Vec<C32> = (0..n * n).into_par_iter().map(|i| {
            let (kx, ky) = (w.g.freq(i % n), w.g.freq(i / n));
            hat[idx(i / n) * m + idx(i % n)] * s * C32::from_polar(1.0, (TAU * (kx * ox + ky * oy)) as f32)
        }).collect();
        self.fftm.inverse(&mut e);
        e
    }

    fn hat(&mut self, b: &Bake) -> (Arc<Vec<C32>>, Arc<Fft2>) {
        if self.bake_hat.as_ref().is_none_or(|h| h.0 != b.id) {
            let f = Arc::new(Fft2::new(b.m));
            let mut hat = b.exit.clone();
            f.forward(&mut hat);
            self.bake_hat = Some((b.id, Arc::new(hat), f));
        }
        let h = self.bake_hat.as_ref().unwrap();
        (h.1.clone(), h.2.clone())
    }

    /// The bake's electrons beyond the view's Nyquist that the aperture `beta` passes, as intensity on the window:
    /// a diffuse background the view cannot resolve, counted from the wave itself.
    fn cropped(&mut self, b: &Bake, w: &Window, beta: f64, l: f64) -> Vec<f32> {
        let (g, kv) = (Grid { n: b.m, dx: b.dx }, w.g.kmax() * (1.0 + 1e-9));
        if beta / l <= kv || g.kmax() <= kv {
            return vec![0.0; w.g.n * w.g.n];
        }
        let key = [beta, kv].map(f64::to_bits);
        if self.crop_map.as_ref().is_none_or(|c| (c.0, c.1) != (b.id, key)) {
            let (hat, f) = self.hat(b);
            let mut hi: Vec<C32> = hat.par_iter().enumerate().map(|(i, &h)| {
                let (x, y) = (g.freq(i % b.m), g.freq(i / b.m));
                if (x.abs() > kv || y.abs() > kv) && x.hypot(y) * l <= beta { h } else { C32::default() }
            }).collect();
            f.inverse(&mut hi);
            self.crop_map = Some((b.id, key, hi.iter().map(|c| c.norm_sqr()).collect()));
        }
        resample(b, &self.crop_map.as_ref().unwrap().2, w, TENT)
    }

    fn dx(&self, b: &Bus) -> f64 {
        let (c, sc) = (|k: &str| ctl(b, k), &self.scope);
        if c("mode") != 0.0 { wavelength(c("ht")) * c("cam.l") / (self.n as f64 * sc.det_px) } else { sc.det_px / c("mag").max(1.0) }
    }
}

impl Module for Tem {
    fn levels(&self) -> &[Fidelity] {
        &self.lv
    }
    fn set_level(&mut self, l: usize) {
        self.level = l;
    }

    /// Projection error at the finest frequency being observed, for this step's controls.
    fn observe(&mut self, b: &Bus) {
        let (kv, ap, g) = (ctl(b, "ht"), ctl(b, "obj.ap"), Grid { n: self.n, dx: self.dx(b) });
        let k_info = (2.0 / (PI * wavelength(kv) * self.scope.focal_spread(kv))).sqrt();
        let k_obs = if ctl(b, "mode") != 0.0 {
            g.kmax()
        } else if ctl(b, "stem") != 0.0 {
            (2.0 * probe_alpha(b) / wavelength(kv)).min(g.kmax())
        } else if ap > 0.0 {
            (ap / wavelength(kv)).min(g.kmax())
        } else {
            g.kmax().min(k_info)
        };
        let rotation=Rotation::new([ctl(b,"stage.b"),ctl(b,"stage.a")]);
        let w=Window { x0:ctl(b,"stage.x")+self.drift[0]-g.n as f64*g.dx/2.0,
            y0:ctl(b,"stage.y")+self.drift[1]-g.n as f64*g.dx/2.0,g };
        self.lv[0].err = projection_err(self.scene.depth(&w,rotation), kv, k_obs);
    }

    fn step(&mut self, t: f64, dt: f64, b: &mut Bus) -> Option<Event> {
        let to = (ctl(b, "lowdose") as usize).min(3);
        if to != self.ld.0 {
            let val = |k: &str| b.obs.get(k).copied().unwrap_or_else(|| ctl(b, k));
            let set = low_dose(&mut self.ld.1, val, self.ld.0, to);
            b.controls.extend(set);
            self.ld.0 = to;
        }
        let c = |k: &str| ctl(b, k);
        let f = |k: &str| b.st(k);
        let c2v = |k: &str| [c(&format!("{k}x")), c(&format!("{k}y"))];
        let f2v = |k: &str| [f(&format!("fault.{k}_x")), f(&format!("fault.{k}_y"))];
        let add = |a: [f64; 2], b: [f64; 2]| [a[0] + b[0], a[1] + b[1]];
        // Lorentz mode: objective off, the Lorentz lens images (its aberrations), the specimen is field-free.
        let lorentz = c("lorentz") != 0.0;
        let sc = if lorentz { Scope { cs: self.scope.lorentz[0], cc: self.scope.lorentz[1], ..self.scope } } else { self.scope };
        let n = self.n;
        let kv = c("ht").clamp(20e3, 400e3);
        let l = wavelength(kv);

        // Specimen exchange through the airlock: valves closed, no beam until it is back in.
        if c("specimen.rescan") != self.rescan {
            self.rescan = c("specimen.rescan");
            self.library = Arc::new(library(self.seed, &self.samples).0);
        }
        let want = (c("specimen").max(0.0) as usize).min(self.library.len() - 1);
        if want != self.cur && self.exchange <= 0.0 {
            self.exchange = sc.exchange;
        }
        if self.exchange > 0.0 {
            self.exchange -= dt;
            if self.exchange <= 0.0 {
                self.stored_dose.insert(self.cur, std::mem::take(&mut self.dose));
                self.dose = self.stored_dose.remove(&want).unwrap_or_default();
                (self.cur, self.scene) = (want, self.library[want].clone());
                (self.bake, self.pending, self.vkey, self.drift, self.vel, self.wander, self.bim, self.dmax) = (None, None, None, [0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2], 0.0);
                self.beam_at = None;
            }
        }
        // Column pressure: base; after insertion, pumping down exponentially to the interlock as the exchange ends.
        let pump = 0.6 * sc.exchange;
        let vacuum = if f("fault.vacuum") != 0.0 {
            P_INSERT
        } else if self.exchange > 0.0 && self.exchange <= pump {
            P_BASE + (P_INSERT - P_BASE) * (-(pump - self.exchange) / pump * ((P_INSERT - P_BASE) / (P_OPEN - P_BASE)).ln()).exp()
        } else {
            P_BASE
        };

        // Illumination
        let knobs = Knobs {
            heat: c("gun.heat"),
            h_sat: 1.0 + f("fault.fil_sat"),
            gun_tilt: add(c2v("gun.tilt_"), f2v("gun")),
            gun_shift: add(c2v("gun.shift_"), f2v("gun_shift")),
            c1: c("c1"),
            c2: c("c2"),
            c2_stig: add(c2v("cond.stig_"), f2v("c2_stig")),
            ap_r: c("cond_ap.r"),
            ap_off: add(c2v("cond_ap."), f2v("cap")),
            shift: c2v("beam.shift_"),
            // Image wobbler (WOBBLE = 4): the beam tilt rocks +/-2 mrad at 1 Hz, so defocus shows as image doubling.
            tilt: add(c2v("beam.tilt_"), [if c("ht.wobble") as i64 == 4 { 2e-3 * (TAU * t).sin().signum() } else { 0.0 }, 0.0]),
        };
        // Constant reduced brightness: the gun's angular spread at the crossover narrows as 1/sqrt(V*), so the
        // current through a given aperture (and the brightness) scales with V* (lens settings assumed retuned).
        let vstar = |v: f64| v * (1.0 + QE * v / (2.0 * ME * CL * CL));
        let geo = Geometry { gun_theta: sc.geo.gun_theta * (vstar(200e3) / vstar(kv)).sqrt(), ..sc.geo };
        let mut il = geo.illuminate(&knobs);
        // STEM: the probe-forming aperture sits above the deflectors, so beam tilt (and an off-centre aperture) moves
        // the cone off the objective's axis, where its aberrations stay: tilt-induced coma; the Ronchigram's centre
        // stays put.
        let cone = C64::new(knobs.tilt[0] + 1000.0 * knobs.ap_off[0], knobs.tilt[1] + 1000.0 * knobs.ap_off[1]);
        let walk = {
            let d = 0.01 * knobs.c2;
            let at = |c2| geo.illuminate(&Knobs { c2, ..knobs }).center;
            let (p, q) = (at(knobs.c2 + d), at(knobs.c2 - d));
            (p[0] - q[0]).hypot(p[1] - q[1]) / (2.0 * d)
        };
        let valves = f("fault.vacuum") == 0.0 && self.exchange <= 0.0;
        if !valves || c("beam.blank") != 0.0 {
            il.current = 0.0;
        }

        // Stage: creep after every move (decays over a minute), constant thermal drift `fault.drift` (m/s),
        // eucentric height error adds defocus and walks the image under tilt.
        // Alpha turns about the holder (x) axis: tilts the specimen in y and walks an off-eucentric image in y.
        // Backlash: the specimen follows the command only once the play (half each way) is taken up, so a small
        // reversal does not move it; readouts show the command, as real stage encoders do. Random drift is an
        // Ornstein-Uhlenbeck velocity (~1 nm/min rms) on top of creep and constant thermal drift.
        let cmd = c2v("stage.");
        let h = sc.backlash / 2.0;
        // The goniometer travels at finite speed towards the (backlash-limited) target.
        let stage = self.last_stage.map_or(cmd, |p| {
            let t = [0, 1].map(|i| p[i].clamp(cmd[i] - h, cmd[i] + h));
            let (d, l) = ([t[0] - p[0], t[1] - p[1]], (t[0] - p[0]).hypot(t[1] - p[1]));
            let k = (sc.stage_speed * dt / l.max(1e-30)).min(1.0);
            [p[0] + d[0] * k, p[1] + d[1] * k]
        });
        let travel = self.last_stage.map_or(0.0, |p| (stage[0] - p[0]).hypot(stage[1] - p[1]));
        if let Some(p) = self.last_stage {
            self.vel = [0, 1].map(|i| (self.vel[i] + CREEP * (stage[i] - p[i])).clamp(-CREEP_MAX, CREEP_MAX));
        }
        self.last_stage = Some(stage);
        let (k, mut r) = ((-dt / WANDER_TAU).exp(), Rng::hash(self.seed, self.frame as i64, 23));
        self.wander = self.wander.map(|w| w * k + sc.wander * (1.0 - k * k).sqrt() * r.normal());
        let th = (self.seed % 360) as f64 * PI / 180.0;
        let v = [self.vel[0] + self.wander[0] + self.bim[0] + f("fault.drift") * th.cos(), self.vel[1] + self.wander[1] + self.bim[1] + f("fault.drift") * th.sin()];
        self.drift = [0, 1].map(|i| self.drift[i] + self.vel[i] * CREEP_TAU * (1.0 - (-dt / CREEP_TAU).exp()) + (v[i] - self.vel[i]) * dt);
        self.vel = self.vel.map(|x| x * (-dt / CREEP_TAU).exp());
        let (dz_e, a, bt) = (c("stage.z").clamp(-sc.z_travel, sc.z_travel) - f("fault.z_euc"), c("stage.a"), c("stage.b"));
        // Tilt wobbler (WOBBLE = 3): alpha rocks +/-10 deg at 0.5 Hz; only an off-eucentric specimen walks.
        let aw = if c("ht.wobble") as i64 == 3 { 0.1745 * (PI * t).sin() } else { 0.0 };
        // Real time: the rocking walks the image only; the specimen is drawn at the stage's own tilt.
        let rocked = stage_angle(a + aw);
        let angles = [bt, if self.realtime { stage_angle(a) } else { rocked }];
        let rotation=Rotation::new(angles);
        // Off eucentric height by dz_e (stage.z > 0 lifts the specimen toward the gun): displaced by -dz_e along its
        // normal (lab z runs down the column). The image walks by that under tilt; the longer way to the objective's
        // focal plane is overfocus, +dz_e n_z.
        let normal = Rotation::new([bt, rocked]).apply([0.0, 0.0, 1.0]);
        let pos=[0,1].map(|i|stage[i]+self.drift[i]+dz_e*normal[i]);
        let ishift = c2v("image.shift_");
        let diff = c("mode") != 0.0;
        // Diffraction: grid chosen so one sim pixel = one detector pixel at camera length L.
        let dx = self.dx(b);
        // The objective's aberrations (the wobblers add their swing below) and how far its image carries detail: a
        // beam at angle w lands (lambda / 2 pi) grad chi(w) = C1 w + A1 w* + ... + C3 |w|^2 w from where it left, out
        // to the largest angle the view passes (free space to the reference plane is defocus too). The image is formed
        // over the view padded by that reach, plus n/16 to pan in, and bakes cover it: what lands in view comes from
        // the specimen around it, not from the far side of a wrapped transform. The wave holds nothing beyond its
        // bake's band.
        let (a1, b2, a2) = (add(c2v("obj.stig_"), f2v("a1")), f2v("b2"), f2v("a2"));
        let ab = Aberr { c1: c("obj.focus") + dz_e * normal[2], a1: C64::new(a1[0], a1[1]), b2: C64::new(b2[0], b2[1]), a2: C64::new(a2[0], a2[1]), c3: sc.cs };
        let reach = if diff || c("stem") != 0.0 { 0.0 } else {
            let band = BAND * l / (2.0 * bake_dx(dx, self.level, self.oversample));
            let th = (l / (2.0 * dx)).min(band).min(if c("obj.ap") > 0.0 { c("obj.ap") } else { f64::INFINITY }) + il.tilt[0].hypot(il.tilt[1]);
            let c1 = (ab.c1 + self.bake.as_ref().map_or(0.0, |b| b.to_ref)).abs() + if c("ht.wobble") as i64 == 2 { 300e-9 } else { 0.0 };
            (c1 + ab.a1.norm()) * th + (ab.b2.norm() + ab.a2.norm()) * th * th + ab.c3.abs() * th.powi(3)
        };
        let r = ((reach / dx).ceil() as usize).max(n / 16);
        // Padded size: n + n/4 at least; grows in 10 % steps (to 3n), shrinks only below 2/3 of what it is, so
        // focusing does not churn it.
        let want = n + 2 * r + n / 8;
        // Real time: a quarter of the view, whatever the reach (far out of focus the view's rim wraps a little).
        let cap = if self.realtime { n + n / 4 } else { 2 * n };
        let fit = |w: usize| if w <= self.m { self.m } else { smooth235(((w as f64 * 1.1) as usize).min(cap)) };
        if self.mv < want.min(cap) || 3 * fit(want) < 2 * self.mv {
            self.mv = fit(want);
        }
        let m = self.mv;
        if self.fftm.n() != m {
            self.fftm = Arc::new(Fft2::new(m));
        }
        let (g, gm) = (Grid { n, dx }, Grid { n: m, dx });
        let tilt = il.tilt;

        // Expensive part: bake state 0 unusable, 1 usable, 2 usable and centred in its guard band.
        // STEM: beam shift (and gun shift / condenser-aperture offset, which walk the probe) offsets the scan.
        let scan = if c("stem") != 0.0 { il.center } else { [0.0; 2] };
        let q = [pos[0] + ishift[0] + scan[0], pos[1] + ishift[1] + scan[1]].map(|p| p / dx);
        let win = Window { x0: (q[0] - n as f64 / 2.0) * dx, y0: (q[1] - n as f64 / 2.0) * dx, g };
        let winm = Window { x0: (q[0] - m as f64 / 2.0) * dx, y0: (q[1] - m as f64 / 2.0) * dx, g: gm };
        if let Some(bk) = self.pending.as_ref().and_then(|rx| rx.try_recv().ok()) {
            (self.bake, self.pending) = (Some(Arc::new(bk)), None);
        }
        let level = self.level;
        let tol = TILT_ERR / (TAU * self.scene.depth(&winm,rotation).max(1e-12) * g.kmax());
        // Damage: the specimen changes as dose builds up, so it is re-rendered per 25 % of dose: atom-resolved views
        // of what can lose atoms by knock-on from 100 e/A^2 (where the first of ~1e5 atoms goes at ~10 barn), any
        // view of radiation-sensitive matter from 0.1 e/A^2.
        let atoms = !self.scene.fields.is_empty() || self.scene.parts.iter().any(|p| p.mat.tube.is_some() || p.mat.ko.is_some());
        let d0 = if self.scene.radiolysis().is_some() { 1e19 } else if atoms && dx <= tem_specimen::ATOMIC_DX { 1e22 } else { f64::INFINITY };
        let ko = if self.dmax > d0 && !self.realtime { ((self.dmax / d0).ln() / 1.25f64.ln()).floor() as i64 } else { -1 };
        // A bake serves any view whose field it covers at the sampling the view wants (to 1.5x oversampling): its
        // magnification, like its pan, only picks what is resampled. Short of that sampling, a live frontend shows it
        // while a finer bake runs; a deterministic run bakes again.
        let (atomic, want) = (dx <= tem_specimen::ATOMIC_DX, bake_dx(dx, level, self.oversample));
        // Live with threads: a blocking bake is a quick preview at the view grid, refined (oversampled) in the
        // background; one thread and deterministic runs (tests, the scenario runner) bake at full accuracy directly.
        let quick = self.async_bake;
        // `bko`: the dose epoch to judge the bake at (its own, or the current one when asking whether only the epoch
        // keeps it from serving).
        let state_at = |b: &Bake, bko: i64| {
            let end = |o: f64, w: f64, b0: f64| o >= b0 - 1e-15 && o + w <= b0 + b.m as f64 * b.dx + 1e-15;
            let inside = |w: f64| end((q[0] - w / 2.0 / dx) * dx, w, b.x0) && end((q[1] - w / 2.0 / dx) * dx, w, b.y0);
            let coarse = b.dx > want * (4.0 / 3.0) * (1.0 + 1e-9);
            // Covering the view and its image's reach (a live view shows less while the next bake runs).
            let reached = inside((n + 2 * r).min(m - n / 8) as f64 * dx);
            if b.kv != kv || b.level != level || b.atomic != atomic || b.stage != angles || (bko != ko && !self.async_bake) || b.lorentz != lorentz || (b.tilt[0] - tilt[0]).hypot(b.tilt[1] - tilt[1]) > tol || !inside(n as f64 * dx) || (coarse && !quick) || (!reached && !quick) {
                0
            } else if bko != ko || coarse || !reached {
                // Live: a view one damage level behind stays on screen while the next is baked behind it.
                1
            } else {
                2
            }
        };
        let state = |b: &Bake| state_at(b, b.ko);
        // The beam's dose so far under a bake's field (plus 100 nm for tilt and margins), for knock-on.
        let temperature = self.scene.temperature;
        let exposure_at = |x0: f64, y0: f64| (ko >= 0).then(|| {
            let span = m as f64 * dx;
            let c: Vec<[f64; 2]> = (0..4).map(|k| rotation.plane([x0 + span * (k & 1) as f64, y0 + span * (k >> 1) as f64])).collect();
            let lo = [0, 1].map(|d| c.iter().map(|p| p[d]).fold(f64::MAX, f64::min) - 100e-9);
            let hi = [0, 1].map(|d| c.iter().map(|p| p[d]).fold(f64::MIN, f64::max) + 100e-9);
            let snap = Arc::new(self.dose.snapshot(lo, hi));
            let held = snap.clone();
            static EXPOSURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
            Arc::new(tem_specimen::Exposure { id: EXPOSURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed), beam: rotation.inverse([0.0, 0.0, 1.0]), temperature, trapped: Box::new(move |x, y| held.trapped(x, y)), fluence: Box::new(move |x, y| snap.at_kv(x, y)) })
        });
        let st = self.bake.as_deref().map_or(0, state);
        let controls = b.controls.iter().fold(0u64, |h, (k, v)| (h ^ v.to_bits() ^ k.len() as u64).rotate_left(7));
        self.calm = if controls == self.controls { self.calm + dt } else { 0.0 };
        self.controls = controls;
        // Background work waits until the controls rest: a refine (4x a preview) or a re-centring bake started while
        // the stage moves holds the bake pool when the next unusable view needs it.
        // Real time: while the view moves (stage, image shift, magnification; not drift or the tilt wobbler), or a bake
        // is due and the controls have not rested, nothing is rendered: the frame on show follows the view (at the end
        // of the step).
        let now = [q[0] * dx - self.drift[0] - dz_e * normal[0], q[1] * dx - self.drift[1] - dz_e * normal[1], dx];
        let moving = (now[0] - self.was[0]).hypot(now[1] - self.was[1]) > 0.5 * dx || now[2] != self.was[2];
        (self.was, self.rest) = (now, if moving { 0.0 } else { self.rest + dt });
        let hold = self.realtime && !diff && c("stem") == 0.0 && self.vkey.is_some() && self.image.is_some() && (self.rest < 0.15 || (st == 0 && self.calm < 0.15));
        let refine = quick && st >= 1 && level != 0 && self.bake.as_ref().is_some_and(|b| b.over < self.oversample) && self.calm > 1.5;
        if self.pending.is_none() && !hold && (st == 0 || (self.async_bake && st == 1 && self.calm > 0.5) || refine) {
            let sync = !(self.async_bake && self.bake.is_some());
            let (x0, y0) = match (&self.bake, refine && st == 2) {
                (Some(b), true) => (b.x0, b.y0),
                _ => (winm.x0, winm.y0),
            };
            let exposure = exposure_at(x0, y0);
            self.exposure = exposure.clone();
            // A quick preview only when nothing usable is on screen; behind a usable view, bake refined at once.
            let over = if quick && st == 0 && dx <= tem_specimen::ATOMIC_DX { 1 } else { self.oversample };
            // Only the dose epoch moved: the job may keep this bake.
            let prev = self.bake.clone().filter(|b| b.ko != ko && b.over == over && state_at(b, ko) == 2);
            let job = Job { scene: self.scene.clone(), fft: self.fftm.clone(), kv, x0, y0, dx, m, tilt, stage: angles, level, id: self.bakes, over, ko, lorentz, exposure, prev };
            self.bakes += 1;
            if !sync {
                let (tx, rx) = mpsc::channel();
                // Background bakes get their own pool (all cores but one): in the global one each frame's view
                // processing queued behind the bake's tasks and the console stalled for seconds.
                static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
                let pool = POOL.get_or_init(|| {
                    let n = std::thread::available_parallelism().map_or(2, |n| n.get());
                    rayon::ThreadPoolBuilder::new().num_threads(n.saturating_sub(1).max(1)).thread_name(|i| format!("bake-{i}")).build().expect("bake pool")
                });
                pool.spawn(move || { let _ = tx.send(job.run()); });
                self.pending = Some(rx);
            } else {
                self.bake = Some(Arc::new(job.run()));
            }
        }
        let bk = self.bake.clone().expect("baked");
        let render_pending = hold || state(&bk) == 0;

        // Dose everywhere the beam is (and the gas radiolysis makes, if the specimen holds it).
        let chem = self.scene.radiolysis().cloned();
        let escape = chem.as_ref().filter(|r| r.gas > 0.0).map_or(0.0, |r| r.escape);
        let [ra, rb, phi] = il.ellipse;
        let jr = il.current / QE / (PI * ra.max(1e-9) * rb.max(1e-9)); // e m^-2 s^-1
        let bc = [pos[0] + il.center[0], pos[1] + il.center[1]];
        let stem = c("stem") != 0.0;
        let field = n as f64 * dx;
        if stem && !diff && il.current > 0.0 {
            // The probe rasters the field: dose rate = I / (e x field area).
            self.dose.deposit([win.x0 + field / 2.0, win.y0 + field / 2.0], [field / 2.0, field / 2.0, 0.0], true, il.current / QE / (field * field) * dt, rotation, kv, t, escape);
        } else if jr > 0.0 {
            // The beam rides along while the stage travels: everything it crosses gets the dwell the traverse
            // gives it, from beam disks r / 8 apart along the path (elongated past 1024), the rest of the step here.
            let from = self.beam_at.unwrap_or(bc);
            let (d, l) = ([bc[0] - from[0], bc[1] - from[1]], (bc[0] - from[0]).hypot(bc[1] - from[1]));
            let moving = if l > 0.0 { (travel / (sc.stage_speed * dt)).min(1.0) } else { 0.0 };
            if moving > 0.0 {
                let r = (ra * rb).sqrt().max(1e-9);
                let k = ((8.0 * l / r).ceil() as usize).clamp(1, 1024);
                let (s, phi) = (l / k as f64, d[1].atan2(d[0]));
                let a = r.max(4.0 * s);
                for i in 0..k {
                    let u = (i as f64 + 0.5) / k as f64;
                    self.dose.deposit([from[0] + u * d[0], from[1] + u * d[1]], [a, r, phi], false, jr * ra * rb * moving * dt / (k as f64 * a * r), rotation, kv, t, escape);
                }
            }
            self.dose.deposit(bc, il.ellipse, false, jr * (1.0 - moving) * dt, rotation, kv, t, escape);
        }
        self.beam_at = Some(bc);
        // Beam-induced motion of radiation-sensitive specimens: ~2 A per e/A^2 over the first few e/A^2, then
        // 0.2 (order of Brilot et al. 2012), in a direction fixed per micrometre of specimen; applied next step.
        let lit = jr > 0.0 && !stem && (pos[0] - bc[0]).hypot(pos[1] - bc[1]) < il.radius;
        let here = self.dose.projected(pos[0], pos[1], rotation) * 1e-20;
        let speed = if chem.is_some() && lit { (2.0 * (-here / 4.0).exp() + 0.2) * 1e-10 * jr * 1e-20 } else { 0.0 };
        let heading = Rng::hash(self.seed ^ self.cur as u64, (pos[0] / 1e-6).floor() as i64, (pos[1] / 1e-6).floor() as i64).f64() * TAU;
        self.bim = [speed * heading.cos(), speed * heading.sin()];
        let (span, k) = (n as f64 * dx, ((n as f64 * dx / TILE).ceil() as usize).min(64));
        let dmax = (0..(k + 1) * (k + 1)).map(|i| self.dose.projected(win.x0 + span * (i % (k + 1)) as f64 / k as f64, win.y0 + span * (i / (k + 1)) as f64 / k as f64, rotation)).fold(0.0, f64::max);
        self.dmax = dmax;

        // Per view: absorption + diffuse scattering for this aperture, contamination (damage is in the bake).
        let sg = sigma(kv);
        let sc_ = self.scene.clone();
        let contam = sc_.contam / normal[2].abs() * if c("cold_trap") != 0.0 { 0.1 } else { 1.0 };
        let effects = dmax * contam > 5e-11;
        // Re-processed per 0.1 nm of contamination, not per frame.
        let dk = if effects { (dmax * contam / 1e-10) as i64 } else { -1 };
        let ap = c("obj.ap");
        let beta = if ap > 0.0 { ap } else { BETA_OPEN };
        let ap_c = [c("obj_ap.x"), c("obj_ap.y")];
        let qa = |x: f64| (x * 1e4).round() as i64; // 0.1 mrad: diffraction contrast is tilt sensitive
        let zlf = c("filter.zl") != 0.0;
        let sub = if self.realtime { 1.0 } else { 8.0 }; // drift re-renders the view per pixel in real time, else per 1/8
        let mut vkey = [bk.id as i64, (q[0] * sub).round() as i64, (q[1] * sub).round() as i64, dx.to_bits() as i64, dk, beta.to_bits() as i64, contam.to_bits() as i64, kv as i64, qa(tilt[0]) * 100_003 + qa(tilt[1]), qa(il.tilt[0]) * 100_003 + qa(il.tilt[1]), qa(ap_c[0]) * 100_003 + qa(ap_c[1]), zlf as i64+2*diff as i64, stem as i64 * 10 + c("stem.det") as i64, if stem { probe_alpha(b).to_bits() as i64 } else { 0 }, m as i64];
        // Contamination alone re-processes at most once a second: a bright gun (X-FEG) grows it 0.1 nm per frame.
        if let Some(o) = self.vkey.filter(|o| o[4] != vkey[4] && (0..vkey.len()).all(|i| i == 4 || o[i] == vkey[i])) {
            if t - self.contam_t < 1.0 {
                vkey[4] = o[4];
            } else {
                self.contam_t = t;
            }
        }
        self.view_moved = self.vkey.is_some_and(|v| v[1..3] != vkey[1..3] || v[0] != vkey[0]);
        if self.vkey != Some(vkey) && !hold {
            let mut w = self.exit_on(&bk, &winm);
            let cropped = self.cropped(&bk, &winm, beta, l);
            let rho: Vec<(u8, bool, Vec<f32>)> = bk.rho.iter().map(|r| (r.z, r.atoms, resample(&bk, &r.map, &winm, TENT))).collect();
            // sigma(> cut) and sigma(> max(beta, cut)) per species; cut = the bake's band edge for explicit atoms (what
            // its wave lacks), else 0. (What the bake scattered beyond the view's Nyquist is `cropped`.) Crystals
            // rendered as continuum scatter elastically into Bragg beams (the column solver's job): only their thermal
            // diffuse scattering attenuates, or Bragg scattering would be counted twice.
            let th_b = BAND * l / (2.0 * bk.dx);
            // Dark field (the direct beam outside the aperture): the diffuse image is what single scattering sends into
            // the aperture, dsigma/dOmega over its disk; all of an amorphous species', the thermal diffuse part of
            // crystals and explicit atoms (their coherent scattering is in the wave or the column tables).
            let off = C64::new(ap_c[0] - il.tilt[0], ap_c[1] - il.tilt[1]);
            let df = ap > 0.0 && off.norm() > ap;
            let gam = 1.0 + QE * kv / (ME * CL * CL);
            let s_df = |z: u8, coherent: bool| -> f64 {
                let (nr, nf) = (12, 24);
                (0..nr * nf).map(|j| {
                    let (r, f) = ((j / nf) as f64 + 0.5, (j % nf) as f64 + 0.5);
                    let (r, f) = (r * ap / nr as f64, f * TAU / nf as f64);
                    let k = (off + C64::from_polar(r, f)).norm() / l;
                    let tds = if coherent { 1.0 - (-tem_specimen::DW_B * k * k / 2.0).exp() } else { 1.0 };
                    (gam * tem_specimen::fe(z, k)).powi(2) * tds * r * (ap / nr as f64) * (TAU / nf as f64)
                }).sum()
            };
            let xs: Vec<(f64, f64, f64, bool, f64, f64)> = rho.iter().zip(&bk.rho).map(|(r, q)| {
                let cut = if r.1 { th_b } else { 0.0 };
                let so = |th: f64| if q.crystal { tem_specimen::sigma_tds(r.0, th, kv) } else { sigma_out(r.0, th, kv) };
                (so(cut), so(beta.max(cut)), vint(r.0), r.0 <= 8, sigma_in(r.0, kv), if df { s_df(r.0, r.1 || q.crystal) } else { 0.0 })
            }).collect();
            let s_df_c = if df { s_df(6, false) } else { 0.0 };
            let (sc0, sca, vc, sci) = (sigma_out(6, 0.0, kv), sigma_out(6, beta, kv), 1e29 * vint(6), sigma_in(6, kv));
            let dose = &self.dose;
            // Dose is stored on material-plane tiles: look it up on a stride, not per pixel.
            let st = ((TILE / dx / 2.0).floor() as usize).clamp(1, 16);
            let d: Vec<f32> = if effects {
                let mc = m.div_ceil(st);
                let coarse: Vec<f32> = (0..mc * mc).into_par_iter().map(|i| dose.projected(winm.x0 + (((i % mc) * st) as f64 + 0.5) * dx, winm.y0 + (((i / mc) * st) as f64 + 0.5) * dx, rotation) as f32).collect();
                (0..m * m).map(|i| coarse[(i / m / st) * mc + (i % m) / st]).collect()
            } else {
                vec![0.0; m * m]
            };
            // Crystal columns: per part present, coupled many-beam tables over thickness.
            let xid = nearest(&bk, &bk.xid, &winm);
            let xt = resample(&bk, &bk.xt, &winm, TENT);
            let mut ids: Vec<u32> = xid.iter().cloned().filter(|&i| i != u32::MAX).collect();
            ids.sort_unstable();
            ids.dedup();
            // Tabulate each part over its longest chord along the beam, so tables survive panning: its box's,
            // min over axes of extent / |beam component|, which bounds any shape inside the box.
            let beam = rotation.inverse([il.tilt[0].tan(), il.tilt[1].tan(), 1.0]);
            let ok = [angles[0], angles[1], il.tilt[0], il.tilt[1], ap_c[0], ap_c[1], beta, kv / 1e3, self.cur as f64].map(qa);
            if self.columns.len() > 4096 {
                self.columns.clear();
            }
            let missing: Vec<u32> = ids.iter().cloned().filter(|&i| !self.columns.contains_key(&(i, ok))).collect();
            let fresh: Vec<(u32, Arc<(f64, Vec<(f32, f32)>)>)> = missing.par_iter().filter_map(|&i| {
                // Field parts (catalyst) come after the scene's own and have no stable index: no table.
                let p = sc_.parts.get(i as usize)?;
                let lat = p.mat.lattice.as_ref()?;
                let (lo, hi) = p.shape.bbox();
                let len = beam.iter().map(|b| b * b).sum::<f64>().sqrt();
                let tmax = 1.01 * (0..3).map(|d| (hi[d] - lo[d]) * len / beam[d].abs()).fold(f64::INFINITY, f64::min);
                Some((i, Arc::new((tmax, many_beam(lat, kv, rotation, il.tilt, ap_c, beta, tmax, if self.realtime { 12 } else { 40 })))))
            }).collect();
            for (i, t) in fresh {
                self.columns.insert((i, ok), t);
            }
            let tables: HashMap<u32, Arc<(f64, Vec<(f32, f32)>)>> = ids.iter().filter_map(|&i| self.columns.get(&(i, ok)).map(|t| (i, t.clone()))).collect();
            let mut bgm = vec![0f32; m * m];
            let (mut xd, mut xa, mut inel, mut sin) = (vec![1f32; m * m], vec![0f32; m * m], vec![0f32; m * m], vec![0f32; m * m]);
            w.par_iter_mut().zip(bgm.par_iter_mut()).zip(xd.par_iter_mut().zip(xa.par_iter_mut())).zip(inel.par_iter_mut().zip(sin.par_iter_mut())).enumerate().for_each(|(i, (((p, bg), (xd, xa)), (inel, sin)))| {
                let h = contam * d[i] as f64; // contamination thickness
                let (ph, mut s_cut, mut s_ap, mut s_in, mut s_d) = (sg * vc * h, h * 1e29 * sc0, h * 1e29 * sca, h * 1e29 * sci, h * 1e29 * s_df_c);
                for (r, x) in rho.iter().zip(&xs) {
                    let rr = r.2[i] as f64;
                    s_cut += rr * x.0;
                    s_ap += rr * x.1;
                    s_in += rr * x.4;
                    s_d += rr * x.5;
                }
                // Zero-loss electrons keep the coherent image; the rest lose ~20 eV and arrive chromatically blurred.
                // The bake absorbed the specimen's share at its exit face; the contamination film is absorbed here.
                let z0 = (-s_in).exp();
                let ac = (-0.5 * h * 1e29 * (sc0 + sci)).exp();
                *p *= if ph == 0.0 { C32::new(ac as f32, 0.0) } else { C32::from_polar(ac as f32, ph as f32) };
                *bg = (if df { s_d * z0 } else { ((-s_ap).exp() - (-s_cut).exp()).max(0.0) * z0 + cropped[i] as f64 * ac * ac }) as f32;
                *inel = if zlf { 0.0 } else { ((1.0 - z0) * (-s_ap).exp()) as f32 };
                *sin = s_in as f32;
                if let Some(tt) = tables.get(&xid[i]) {
                    let (tmax, tb) = (tt.0, &tt.1);
                    let last = tb.len() - 1;
                    let u = (xt[i] as f64 / tmax * last as f64).clamp(0.0, last as f64);
                    let (k, f) = (u as usize, (u.fract()) as f32);
                    let (a, b) = (tb[k], tb[(k + 1).min(last)]);
                    *xd = 1.0 - (a.0 + (b.0 - a.0) * f);
                    *xa = (a.1 + (b.1 - a.1) * f) * (-(s_cut + s_in)).exp() as f32;
                }
            });
            let fm = &self.fftm;
            // Inelastic image: blurred by Cc dE/E over the accepted angles plus plasmon delocalisation (~2 nm).
            let (ws, we) = rho.iter().zip(&xs).fold((0.0, 0.0), |(a, b), (r, x)| {
                let w = r.2.iter().map(|&v| v as f64).sum::<f64>() * x.4;
                (a + w, b + w * plasmon(r.0))
            });
            self.ep = if ws > 0.0 { we / ws } else { E_PLASMON };
            let blur = (sc.chromatic(kv, self.ep / kv) * beta.min(0.02) + 2e-9) / dx;
            gauss(&mut inel, m, blur);
            // The diffusely scattered electrons inside the aperture are imaged through it as well: incoherently, so their
            // image carries no detail beyond 2 beta / lambda (Airy core ~ 0.61 lambda / beta; Gaussian sigma ~ 0.21 lambda / beta).
            gauss(&mut bgm, m, 0.21 * l / beta.min(BAND * l * gm.kmax()).max(1e-6) / dx);
            // Inelastic electrons stay within a few mrad of the beam: none reach a dark-field aperture.
            if !df {
                bgm.iter_mut().zip(&inel).for_each(|(b, i)| *b += i);
            }
            self.tlam = sin[(m / 2) * m + m / 2] as f64;
            let total: Vec<f32> = (0..m * m).map(|i| rho.iter().map(|r| r.2[i]).sum()).collect();
            self.truth = Arc::new(Image { w: n, h: n, px: crop(&total, m, n) });
            let mut by_z: Vec<(u8, Vec<f32>)> = vec![];
            for r in &rho {
                let map = crop(&r.2, m, n);
                match by_z.iter_mut().find(|q| q.0 == r.0) {
                    Some(q) => q.1.iter_mut().zip(&map).for_each(|(a, b)| *a += b),
                    None => by_z.push((r.0, map)),
                }
            }
            (self.rho_n, self.tl_n) = (by_z, crop(&sin, m, n));
            self.zl = sin.iter().map(|&s| (-(s as f64)).exp()).sum::<f64>() / (m * m) as f64;
            // Diffraction halo: single elastic scattering by atoms not in the coherent pattern (amorphous continuum
            // entirely; explicit atoms, and crystals whose Bragg beams the column solver makes, by their thermal
            // diffuse part), dsigma/dOmega x (lambda dk)^2.
            if diff {
                let (gam, dkn) = (1.0 + QE * kv / (ME * CL * CL), 1.0 / (n as f64 * dx));
                let mean: Vec<(u8, bool, f64)> = rho.iter().zip(&bk.rho).map(|(r, q)| (r.0, r.1 || q.crystal, r.2.iter().map(|&x| x as f64).sum::<f64>() / (m * m) as f64)).collect();
                self.halo = (0..n).map(|b| {
                    let k = b as f64 * dkn;
                    let f = mean.iter().map(|&(z, coherent, rr)| rr * (gam * tem_specimen::fe(z, k)).powi(2) * if coherent { 1.0 - (-tem_specimen::DW_B * k * k / 2.0).exp() } else { 1.0 }).sum::<f64>();
                    (f * (l * dkn).powi(2) * self.zl) as f32
                }).collect();
            }
            if c("stem") != 0.0 {
                let det = (c("stem.det").max(0.0) as usize).min(2);
                let (ti, to) = STEM_DET[det];
                // An objective aperture left in (it sits in the back focal plane, before the detectors) cuts off
                // everything scattered beyond it: HAADF goes dark under a 20 mrad aperture.
                let to = if c("obj.ap") > 0.0 { to.min(c("obj.ap")) } else { to };
                let ti = ti.min(to);
                let species:Vec<u8>=rho.iter().map(|r|r.0).chain([6]).collect();
                let response=|s: &dyn Fn(u8, f64) -> f64| stem::Response::new(&species,s,probe_alpha(b),ti,to,cone.norm());
                let column=|j: usize, i: usize| if j==rho.len() { 1e29*contam*d[i] as f64 } else { rho[j].2[i] as f64 };
                // Elastic and inelastic (the atoms' electrons: ~1/Z of the elastic at ADF angles) scattering; the
                // inelastic part alone, thin, for multislice STEM (whose waves carry only the elastic).
                let (all, ee) = (response(&|z, q| sigma_out(z, q, kv) + sigma_ee(z, q, kv)), response(&|z, q| sigma_ee(z, q, kv)).thin());
                let (mut o, mut e): (Vec<C32>, Vec<C32>) = (0..m * m).into_par_iter().map(|i| {
                    (C32::new(all.signal(|j| column(j, i)) as f32, 0.0), C32::new(ee.iter().enumerate().map(|(j, s)| s * column(j, i)).sum::<f64>() as f32, 0.0))
                }).unzip();
                fm.forward(&mut o);
                fm.forward(&mut e);
                (self.stem_hat, self.ee_hat) = (o, e);
            }
            let mut hat = w.clone();
            fm.forward(&mut hat);
            // The specimen absorbs at its exit face; free space then takes the wave to the reference plane.
            if bk.to_ref != 0.0 {
                replane_hat(&mut hat, gm, kv, bk.tilt, bk.to_ref);
                w.copy_from_slice(&hat);
                fm.inverse(&mut w);
            }
            (self.psi, self.psi_hat, self.bg, self.xd, self.xa) = (w, hat, crop(&bgm, m, n), crop(&xd, m, n), crop(&xa, m, n));
            self.vkey = Some(vkey);
            self.image = None;
        }

        // Cheap, live part.
        let fs = sc.focal_spread(kv);
        // Wobbler 1: HT (voltage centre); 2: objective current (rotation centre). With the beam tilted off the
        // centre, the defocus swing walks the image (shift = C1 tau, from the tilted transfer function).
        let wob = match c("ht.wobble") as i64 {
            1 => sc.chromatic(kv, 5e-4 * (TAU * t).sin()),
            2 => 300e-9 * (TAU * t).sin(),
            _ => 0.0,
        };
        let im = Imaging {
            kv,
            ab: Aberr { c1: ab.c1 + wob, ..ab },
            tilt: C64::new(il.tilt[0], il.tilt[1]),
            obj_ap: ap,
            ap_off: C64::new(c("obj_ap.x"), c("obj_ap.y")),
            alpha_s: il.alpha_s,
            focal_spread: fs,
        };
        let exposure = c("exposure").clamp(1e-4, 60.0);
        let e_px = jr * dx * dx * exposure;
        let bright_field = ap == 0.0 || (il.tilt[0] - ap_c[0]).hypot(il.tilt[1] - ap_c[1]) <= ap;
        let fk = [dx, ra, rb, phi, bc[0] - win.x0, bc[1] - win.y0].map(f64::to_bits);
        if self.foot.as_ref().is_none_or(|f| f.0 != fk) {
            let (cs, sn, r) = (phi.cos(), phi.sin(), il.radius);
            let v = (0..n * n)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = (win.x0 + ((i % n) as f64 + 0.5) * dx - bc[0], win.y0 + ((i / n) as f64 + 0.5) * dx - bc[1]);
                    let e = ((x * cs + y * sn) / ra.max(1e-12)).hypot((-x * sn + y * cs) / rb.max(1e-12)) * r;
                    smooth_disk(e, r, dx.max(0.02 * r))
                })
                .collect();
            self.foot = Some((fk, v));
        }
        let foot = &self.foot.as_ref().unwrap().1;
        // Probe: aperture-limited wave with the objective's aberrations, blurred by the demagnified source,
        // whose size is set by the gun brightness: d_s = (2 / pi) sqrt(I / B) / alpha.
        let alpha = c("cond_ap.r") * 1000.0;
        let bright = il.emission / (PI * PI * geo.src_r.powi(2) * geo.gun_theta.powi(2));
        let d_src = 2.0 / PI * (il.current.max(1e-18) / bright).sqrt() / alpha.max(1e-4);
        // Its image is a disk of diameter d_s: a Gaussian of its rms, d_s / 4 per axis, applied in Fourier space.
        let src = |g: Grid| g.kmap(|u, v| (-2.0 * (PI * 0.25 * d_src).powi(2) * (u * u + v * v)).exp() as f32);
        // INTENSITY in STEM moves the condenser crossover through the objective prefield: coarse probe focus.
        // The condenser stigmator is the probe stigmator in STEM (1 nm of two-fold astigmatism per 0.02 detent).
        let cs2 = c2v("cond.stig_");
        let pab = Aberr { c1: im.ab.c1 + c("stem.c2"), a1: im.ab.a1 + C64::new(cs2[0], cs2[1]) * 50e-9, ..im.ab };
        let pim = Imaging { obj_ap: alpha, alpha_s: 0.0, focal_spread: 0.0, tilt: C64::default(), ap_off: cone, ab: pab, ..im };
        let probe = |g: Grid, f: &Fft2| -> Vec<C32> {
            let mut p = pim.transfer(&g);
            f.inverse(&mut p);
            p
        };
        // Beam stop over a selected-area pattern (radius of its tip): fixed in the detector's frame.
        let mut stop_tip = None;
        let mut mean: Vec<f32> = if stem && !diff {
            let key = (d_src / dx * 100.0) as u64;
            if self.psf.as_ref().is_none_or(|p| (p.0, p.1, p.2) != (pim, gm, key)) {
                // The probe's intensity averaged over the focal spread (a point object's image).
                let mut q = Imaging { focal_spread: fs, ..pim }.intensity(&vec![C32::new(1.0, 0.0); gm.n * gm.n], gm, &self.fftm, false);
                let tot: f32 = q.iter().sum();
                q.iter_mut().for_each(|x| *x /= tot);
                // Radial rms about the centre: the probe's, plus the source's 2 (d_s / 4)^2.
                let (cq, h) = (fftshift(&q, m), m as f64 / 2.0);
                let var = cq.iter().enumerate().map(|(i, &v)| v as f64 * (((i % m) as f64 - h).powi(2) + ((i / m) as f64 - h).powi(2))).sum::<f64>() * dx * dx;
                self.probe_rms = (var + 2.0 * (0.25 * d_src).powi(2)).sqrt();
                let mut ph: Vec<C32> = q.iter().map(|&v| C32::new(v, 0.0)).collect();
                self.fftm.forward(&mut ph);
                ph.iter_mut().zip(src(gm)).for_each(|(p, s)| *p *= s);
                self.psf = Some((pim, gm, key, ph));
            }
            // Counts per pixel: probe current x dwell (EXPOSURE is the frame time).
            let n_px = il.current / QE * exposure / (n * n) as f64;
            // STEM.MS: multislice STEM by PRISM, if a grid of at most 512 px samples the detector's outer angle
            // inside the multislice band (atomic-resolution fields); else the incoherent model.
            let (ti, to) = STEM_DET[(c("stem.det").max(0.0) as usize).min(2)];
            let to = if c("obj.ap") > 0.0 { to.min(c("obj.ap")) } else { to };
            let nc = ((2.0 * field * to / (BAND * l)).ceil() as usize).next_power_of_two().max(n);
            if c("stem.ms") != 0.0 && nc <= 512 {
                let key = [dx, win.x0, win.y0, kv, bk.id as f64, ko as f64 * 1e6 + dk as f64, ti, to].map(f64::to_bits);
                if self.prism.as_ref().is_none_or(|p| p.0 != key || p.1 != pim) {
                    let (g, fc) = (Grid { n: nc, dx: field / nc as f64 }, Fft2::new(nc));
                    // Contamination as one more slice, of amorphous carbon's mean potential.
                    let h: Vec<f32> = (0..nc * nc).map(|i| (1e29 * vint(6) * contam * self.dose.projected(win.x0 + ((i % nc) as f64 + 0.5) * g.dx, win.y0 + ((i / nc) as f64 + 0.5) * g.dx, rotation)) as f32).collect();
                    let configs: Vec<_> = (0..PHONONS).map(|k| {
                        let sc = Scene { phonon: Some(k), ..(*self.scene).clone() };
                        let mut s = sc.render_rotated(&Window { g, ..win }, slice_dz(&sc, g.dx), rotation, &fc, self.exposure.as_deref());
                        s.v.push(h.clone());
                        s
                    }).collect();
                    let scan: Vec<[f64; 2]> = (0..n * n).map(|i| [((i % n) as f64 + 0.5) * dx, ((i / n) as f64 + 0.5) * dx]).collect();
                    // Interpolation f: the probe window (field / f) must hold the probe, its aberrations' ray
                    // displacement at the cone's edge both ways plus diffraction tails (8 lambda / alpha).
                    let th = alpha + cone.norm();
                    let ray = pab.c1.abs() * th + pab.a1.norm() * th + (pab.b2.norm() + pab.a2.norm()) * th * th + pab.c3.abs() * th.powi(3);
                    let f = [4, 2].into_iter().find(|&f| nc % f == 0 && nc / f >= 64 && field / f as f64 >= 2.0 * ray + 8.0 * l / alpha).unwrap_or(1);
                    let out = prism::stem(&configs, kv, pab, fs, (alpha, cone), f, &[(ti.min(to), to)], &scan);
                    self.prism = Some((key, pim, out.iter().map(|o| o[0]).collect()));
                }
                let mut r: Vec<C32> = self.prism.as_ref().unwrap().2.iter().map(|v| C32::new((*v as f64 * n_px) as f32, 0.0)).collect();
                self.fft.forward(&mut r);
                r.iter_mut().zip(src(g)).for_each(|(p, s)| *p *= s);
                self.fft.inverse(&mut r);
                // Plus what the atoms' electrons scatter onto the detector (the multislice is elastic).
                let mut e: Vec<C32> = self.ee_hat.iter().zip(&self.psf.as_ref().unwrap().3).map(|(a, b)| a * b).collect();
                self.fftm.inverse(&mut e);
                r.iter().zip(crop(&e, m, n)).map(|(c, e)| c.re + (e.re.max(0.0) as f64 * n_px) as f32).collect()
            } else {
                let ph = &self.psf.as_ref().unwrap().3;
                let mut w: Vec<C32> = self.stem_hat.par_iter().zip(ph).map(|(a, b)| a * b).collect();
                self.fftm.inverse(&mut w);
                crop(&w, m, n).iter().map(|a| (a.re.max(0.0) as f64 * n_px) as f32).collect()
            }
        } else if stem {
            // Convergent beam: the parked probe propagated through the specimen's slices (multislice), then its far
            // field. One physics for the Ronchigram (wide convergence: shadow image), CBED (small, focused: disks with
            // dynamical contrast) and LACBED (wide, defocused: a large disk crossed by Bragg lines).
            // On a grid twice as fine, so the multislice band (2/3 of it) covers the whole camera; the camera keeps the
            // central frequencies. Hydrocarbon contamination is crossed too (its phase and scattering loss).
            let key = [dx, win.x0, win.y0, kv, bk.id as f64, ko as f64 * 1e6 + dk as f64].map(f64::to_bits);
            if self.cbed.as_ref().is_none_or(|c| c.0 != key || c.1 != pim) {
                let (n2, fine) = (2 * n, Grid { n: 2 * n, dx: dx / 2.0 });
                let f2 = Fft2::new(n2);
                let p0 = probe(fine, &f2);
                let mut p: Vec<C32> = (0..n2 * n2).map(|i| p0[((i / n2 + n) % n2) * n2 + (i % n2 + n) % n2]).collect();
                let p2: f32 = p.iter().map(|c| c.norm_sqr()).sum();
                let slices = self.scene.render_rotated(&Window { g: fine, ..win }, slice_dz(&self.scene, dx / 2.0), rotation, &f2, self.exposure.as_deref());
                propagate(&mut p, &slices, kv, [0.0; 2], &f2, true);
                if contam > 0.0 {
                    let (vc, sl) = (sg * 1e29 * vint(6), 1e29 * (sigma_out(6, 0.0, kv) + sigma_in(6, kv)));
                    let h: Vec<f64> = (0..n * n).map(|i| contam * self.dose.projected(win.x0 + ((i % n) as f64 + 0.5) * dx, win.y0 + ((i / n) as f64 + 0.5) * dx, rotation)).collect();
                    p.iter_mut().enumerate().for_each(|(i, v)| { let h = h[(i / n2 / 2) * n + (i % n2) / 2]; *v *= C32::from_polar((-0.5 * sl * h).exp() as f32, (vc * h) as f32) });
                }
                f2.forward(&mut p);
                let at = |u: usize| (u + n2 - n / 2) % n2;
                let norm = (n2 * n2) as f32 * p2;
                self.cbed = Some((key, pim, (0..n * n).map(|i| p[at(i / n) * n2 + at(i % n)].norm_sqr() / norm).collect()));
            }
            let k = (il.current / QE * exposure) as f32;
            let mut r: Vec<f32> = self.cbed.as_ref().unwrap().2.iter().map(|v| v * k).collect();
            // An objective aperture crops the Ronchigram to its angle.
            if c("obj.ap") > 0.0 {
                let (dka, ap) = (l * g.dk(), c("obj.ap"));
                r.iter_mut().enumerate().for_each(|(i, v)| {
                    if (((i % n) as f64 - (n / 2) as f64) * dka - im.ap_off.re).hypot(((i / n) as f64 - (n / 2) as f64) * dka - im.ap_off.im) > ap {
                        *v = 0.0;
                    }
                });
            }
            // The beam stop works here too: a rod from the edge with a disk over the centre.
            if c("beam_stop") != 0.0 {
                let rs = 4.0f64;
                r.iter_mut().enumerate().for_each(|(i, v)| {
                    let (x, y) = ((i % n) as f64 - (n / 2) as f64, (i / n) as f64 - (n / 2) as f64);
                    if x.hypot(y) < rs || (x > 0.0 && y.abs() < rs / 2.0) {
                        *v = 0.0;
                    }
                });
            }
            r
        } else if !diff {
            // A moving control or a moving view (panning, tilting) gets the preview image; the full focal series
            // follows once both rest a quarter second. Drift alone does not count.
            let moved = self.last_im.is_some_and(|l| l != im) || self.view_moved;
            self.still = if moved { 0.0 } else { self.still + dt };
            let preview = self.image.as_ref().is_some_and(|t| t.3);
            // Live: the full image is made off this thread (the preview stays up until it is in), and taken only if
            // the optics and view are still the ones it was made for.
            let key = (im, vkey);
            if let Some(img) = self.ensemble.as_ref().filter(|e| e.0 == key).and_then(|e| e.1.try_recv().ok()) {
                (self.image, self.ensemble) = (Some((im, gm, img, false)), None);
            }
            if !hold && (self.image.as_ref().is_none_or(|t| (t.0, t.1) != (im, gm)) || (preview && self.still > 0.25)) {
                let preview = self.interactive && (moved || self.async_bake);
                if self.async_bake && !moved && self.ensemble.as_ref().is_none_or(|e| e.0 != key) {
                    let (tx, rx) = mpsc::channel();
                    let (hat, fm) = (self.psi_hat.clone(), self.fftm.clone());
                    rayon::spawn(move || { let _ = tx.send(crop(&im.intensity(&hat, gm, &fm, false), m, n)); });
                    self.ensemble = Some((key, rx));
                }
                if self.image.as_ref().is_none_or(|t| (t.0, t.1) != (im, gm)) || !self.async_bake {
                    self.image = Some((im, gm, crop(&im.intensity(&self.psi_hat, gm, &self.fftm, preview), m, n), preview));
                }
                self.last_im = Some(im);
            }
            let intensity = &self.image.as_ref().unwrap().2;
            let (xd, xa) = (&self.xd, &self.xa);
            // Physical objects in the beam path shadow the image too: an SA aperture left in (its edge, referred to the
            // specimen, centred on the optical axis: how it is placed over an area before diffraction) and the
            // beam stop (a rod from the right edge with a disk over the centre, above the screen).
            let (sa, stop) = (c("saed.r") / dx, c("beam_stop") != 0.0);
            let h = n as f64 / 2.0;
            intensity
                .par_iter()
                .zip(foot)
                .zip(&self.bg)
                .enumerate()
                .map(|(i, ((a, f), bg))| {
                    let (u, v) = ((i % n) as f64 + 0.5 - h, (i / n) as f64 + 0.5 - h);
                    let shade = if sa > 0.0 { smooth_disk(u.hypot(v), sa, 1.0) } else { 1.0 } * if stop && (u.hypot(v) <= 4.0 || (u > 0.0 && v.abs() <= 2.0)) { 0.0 } else { 1.0 };
                    ((a * xd[i] + xa[i] + bg) as f64 * e_px * f * shade) as f32
                })
                .collect()
        } else {
            // Pattern shape from the window, electron count from the real selected area (beam disk x SA aperture).
            let sr = c("saed.r");
            let mut w = crop(&self.psi, m, n);
            let mut sel = foot.clone();
            let h = n as f64 / 2.0;
            // Soft disk no wider than the window: a hard window edge would streak every spot.
            let r = if sr > 0.0 { sr.min(0.45 * n as f64 * dx) } else { 0.45 * n as f64 * dx };
            for (i, s) in sel.iter_mut().enumerate() {
                let k = smooth_disk(((i % n) as f64 + 0.5 - h).hypot((i / n) as f64 + 0.5 - h) * dx, r, 4.0 * dx);
                *s *= k;
            }
            w.iter_mut().zip(&sel).for_each(|(w, s)| *w *= (*s as f32).sqrt());
            self.fft.forward(&mut w);
            let area = selected_area(il.ellipse,[pos[0]-bc[0],pos[1]-bc[1]],sr);
            let scale = jr * exposure * area / ((n * n) as f64 * sel.iter().sum::<f64>().max(1e-30));
            let mut p = fftshift(&w.iter().map(|c| c.norm_sqr()).collect::<Vec<f32>>(), n);
            // Particles inside the beam and the selected area but outside the simulated window: kinematic spots,
            // two-beam bounded, (pi t / xi)^2 sinc^2(pi s_eff t) over each projected area (t = 4R/3), for each
            // particle's own zone and the stage and beam tilts, broadened by its size (1 / D); then convergence,
            // diffraction focus and masks as for the window's own pattern.
            if scale > 0.0 {
                for part in &self.scene.parts {
                    let (Some(lat), Some((c0, rad))) = (&part.mat.lattice, part.shape.ball()) else { continue };
                    let cl = rotation.apply(c0);
                    let (dp, db) = ((cl[0] - pos[0]).hypot(cl[1] - pos[1]), (cl[0] - bc[0]).hypot(cl[1] - bc[1]));
                    if dp < 0.625 * n as f64 * dx + rad || db > il.radius || (sr > 0.0 && dp > sr) {
                        continue;
                    }
                    let (t, sw) = (4.0 * rad / 3.0, (1.0 / (2.355 * 2.0 * rad) / g.dk()).max(0.5));
                    for (gv, xi) in tem_specimen::reflections(lat, kv, 0.5 / dx) {
                        let gr = rotation.apply(gv);
                        let sg = -(gr[2] + gr[0] * il.tilt[0].tan() + gr[1] * il.tilt[1].tan() + 0.5 * l * (gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2]));
                        let x = PI * (sg * sg + 1.0 / (xi * xi)).sqrt() * t;
                        let e = jr * exposure * PI * rad * rad * (PI * t / xi * x.sin() / x).powi(2) / scale;
                        let (cx, cy) = (h + gr[0] / g.dk(), h + gr[1] / g.dk());
                        let reach = (3.0 * sw).ceil() as i64;
                        let (wsum, taps): (f64, Vec<(usize, f64)>) = {
                            let taps: Vec<(usize, f64)> = (-reach..=reach).flat_map(|v| (-reach..=reach).map(move |u| (u, v))).filter_map(|(u, v)| {
                                let (ix, iy) = (cx.round() as i64 + u, cy.round() as i64 + v);
                                ((0..n as i64).contains(&ix) && (0..n as i64).contains(&iy)).then(|| (iy as usize * n + ix as usize, (-((ix as f64 - cx).powi(2) + (iy as f64 - cy).powi(2)) / (2.0 * sw * sw)).exp()))
                            }).collect();
                            (taps.iter().map(|t| t.1).sum(), taps)
                        };
                        taps.into_iter().for_each(|(i, wt)| p[i] += (e * wt / wsum.max(1e-30)) as f32);
                    }
                }
            }
            let r = il.alpha / l / g.dk();
            // Diffraction (intermediate-lens) focus: a plane delta from the back focal plane is imaged, so each spot
            // spreads into a disk of radius L delta rho / f^2 on the detector (rho: radius of the selected area),
            // becoming an image of the selected area when far out of focus.
            let rho_a = if c("saed.r") > 0.0 { c("saed.r").min(il.radius) } else { il.radius };
            let rd = (c("diff.focus").abs() * c("cam.l") * rho_a / sc.img.f_obj.powi(2) / sc.det_px).min(n as f64 / 3.0);
            let r = r + rd;
            let p = if r > 0.5 { disk_conv(&p, r, &self.fft) } else { p };
            // Inelastic electrons scatter through ~theta_E = dE / 2E: spots and rings get a soft skirt (unless filtered).
            let p = if zlf || self.zl > 0.999 {
                p
            } else {
                let rb = ((3.0 * self.ep / (2.0 * kv)) / (l * g.dk())).round().max(1.0) as usize;
                let q = box_blur(&p, n, rb);
                let k = (1.0 / self.zl - 1.0) as f32;
                p.iter().zip(&q).map(|(a, b)| a + k * b).collect()
            };
            // Beam tilt walks the pattern in the back focal plane (aperture fixed); the projector (diffraction) shift
            // moves the whole back-focal-plane image, aperture shadow included, across the detector and beam stop.
            let ds = c2v("diff.shift_").map(|t| (t / l / g.dk()).round() as i64);
            let s = [0, 1].map(|k| (il.tilt[k] / l / g.dk()).round() as i64 + ds[k]);
            // An objective aperture left in shadows the pattern (classic SAED mistake); blocked electrons are lost.
            // Beam stop: a rod from the right edge with a round tip on the pattern centre.
            stop_tip = (c("beam_stop") != 0.0).then_some(4.0 + r.max(0.0));
            // Kikuchi lines and bands of the crystals under the selected area (paths to the nearest nm, so drift
            // does not recompute them every frame).
            let crystals: Vec<_> = self.scene.crystals_at(pos[0], pos[1], rotation).into_iter().map(|(lat, t)| (lat, (t * 1e9).round() * 1e-9)).collect();
            let beam = [(s[0] - ds[0]) as f64, (s[1] - ds[1]) as f64];
            let hk: f64 = self.halo.iter().enumerate().map(|(i, &v)| v as f64 * (1.0 + i as f64)).sum();
            let ts: Vec<f64> = crystals.iter().map(|c| c.1).collect();
            let kik = memo(key(&[&[77.0, kv, n as f64, g.dk(), ds[0] as f64, ds[1] as f64, beam[0], beam[1], c("stage.a"), c("stage.b"), hk][..], &ts].concat()), || kikuchi(&crystals, rotation, kv, n, g.dk(), ds, beam, &self.halo, 30));
            (0..n * n)
                .map(|i| {
                    let (u, v) = ((i % n) as f64 - h, (i / n) as f64 - h);
                    let (x, y) = ((i % n) as i64 - s[0], (i / n) as i64 - s[1]);
                    let (ub, vb) = (u - ds[0] as f64, v - ds[1] as f64); // back focal plane
                    let open = ap == 0.0 || (ub * g.dk() * l - ap_c[0]).hypot(vb * g.dk() * l - ap_c[1]) <= ap;
                    let halo = self.halo.get(((x - n as i64 / 2) as f64).hypot((y - n as i64 / 2) as f64) as usize).copied().unwrap_or(0.0) as f64;
                    if open && (0..n as i64).contains(&x) && (0..n as i64).contains(&y) { (p[y as usize * n + x as usize] as f64 * scale + (halo + kik[i] as f64) * jr * exposure * area) as f32 } else { 0.0 }
                })
                .collect()
        };
        // Magnetic lenses rotate the pattern relative to the image (Larmor), by an amount that changes with
        // CAM L: the rotation-calibration lesson. Projector ellipticity stretches rings by ~1 % along one axis, which
        // ring measurements must calibrate out. (Rotating the image itself would expose the corners of the
        // simulated field.)
        let rot = if diff && !stem { 0.3 + 0.35 * (c("cam.l") / 0.25).log10() } else { 0.0 };
        if diff && !stem {
            mean = warp(&mean, n, rot, sc.ellipticity);
        }
        // The stop sits above the screen, below the projector: it does not turn with the pattern.
        if let Some(rs) = stop_tip {
            let h = n as f64 / 2.0;
            mean.iter_mut().enumerate().for_each(|(i, m)| {
                let (u, v) = ((i % n) as f64 - h, (i / n) as f64 - h);
                if u.hypot(v) <= rs || (u > 0.0 && v.abs() <= rs / 2.0) {
                    *m = 0.0;
                }
            });
        }
        let j_det = mean.iter().map(|&x| x as f64).sum::<f64>() / (n * n) as f64 / exposure / (sc.det_px * sc.det_px);
        let up = c("screen.up") != 0.0;
        // Phosphor signal in electrons per pixel per second; absolute display response, no autocontrast.
        // Effective eye/screen persistence is illustrative (80 ms), not a calibrated phosphor lifetime.
        let decay = (-dt / 0.08).exp() as f32;
        let mut rng = Rng::hash(self.seed, self.frame as i64, 3);
        // While a new view bakes the phosphor holds what it last showed (an unbaked view is unknown, not dark).
        if !render_pending {
            self.phosphor.iter_mut().zip(&mean).for_each(|(p, &x)| {
                let rate = if up { 0.0 } else { rng.poisson(x as f64 * dt / exposure) / dt.max(1e-9) };
                *p = *p * decay + rate as f32 * (1.0 - decay);
            });
        }
        if !up && !(stem && !diff) {
            mean.fill(0.0);
        }
        // Saturation does not imply permanent scintillator damage. A calibrated damage law is absent.
        let (a1r, live_fft) = (a1[0].hypot(a1[1]), !diff && c("view.fft") != 0.0 && up);
        let key = [dx.to_bits(), diff as u64, stem as u64, self.cur as u64, exposure.to_bits(), up as u64];
        if self.camera_key != Some(key) {
            // Live, a change of magnification alone keeps the frame on show: it zooms until the next is in.
            if !(self.interactive && self.camera_key.is_some_and(|k| k[1..4] == key[1..4] && k[5] == key[5])) {
                b.screens.remove("screen");
            }
            self.camera = Acquisition::default();
            self.camera_key = Some(key);
            self.fft_key = None;
        }
        self.frame += 1;
        // While a new view bakes the camera keeps its last frame on screen and starts afresh once it is ready.
        let shown = up || (stem && !diff);
        if render_pending {
            self.camera = Acquisition::default();
        } else if self.interactive && self.calm == 0.0 {
            // Live, a turned control keeps the last 0.15 s of the exposure: the monitor follows the hand.
            self.camera.keep(0.15);
        }
        let active = shown && !render_pending;
        let rate: Vec<f32> = mean.iter().map(|&x| x / exposure as f32).collect();
        // What the detector is expected to count in one exposure, before its noise and blur: for quantitative work.
        b.screens.insert("ideal".into(), Arc::new(Image { w: n, h: n, px: mean.clone() }));
        let acquired = if active { self.camera.integrate(&rate, dt, exposure) } else { None };
        let new_frame = acquired.is_some();
        let img = if let Some(counts) = acquired {
            let seed = self.seed ^ self.camera.frames.wrapping_mul(0x9E37_79B9);
            let px = if stem && !diff {
                let mut r = Rng::hash(seed, 0, 17);
                counts.iter().map(|&x| (r.poisson(0.9 * x.max(0.0) as f64) / 0.9) as f32).collect()
            } else {
                // The accumulator integrates inter-frame motion; blur only the unresolved interval.
                let smear = if diff { [0.0; 2] } else { v.map(|v| v * dt.min(exposure) / dx) };
                sc.det.expose(&counts, &self.mtf, smear, seed, &self.fft)
            };
            b.obs.insert("obs.camera_dx".into(), dx);
            b.obs.insert("obs.camera_time".into(), t + dt - self.camera.elapsed);
            px
        } else if self.interactive && active && self.camera.frames == 0 && self.camera.elapsed > 0.0 && !(stem && !diff) {
            // Live, until the first whole frame: the exposure so far, scaled to the whole, so the monitor follows at
            // once and clears as it fills.
            let seed = self.seed ^ (self.frame as u64).wrapping_mul(0x9E37_79B9);
            let k = (exposure / self.camera.elapsed) as f32;
            sc.det.expose(&self.camera.sum, &self.mtf, [0.0; 2], seed, &self.fft).iter().map(|x| x * k).collect()
        } else if shown {
            b.screens.get("screen").map_or_else(|| vec![0.0; n * n], |im| im.px.clone())
        } else {
            vec![0.0; n * n]
        };

        for (k, v) in [
            ("obs.kv", kv),
            ("obs.emission", il.emission),
            ("obs.current", il.current),
            ("obs.dose_rate", if stem && !diff { il.current / QE / (field * field) } else { jr }),
            ("obs.camera_progress", self.camera.elapsed / exposure),
            ("obs.camera_frames", self.camera.frames as f64),
            ("obs.render_pending", render_pending as u8 as f64),
            // A bake in flight, or a preview its full image will replace (a live view's refinement included): what to
            // wait for before trusting the view.
            ("obs.baking", (self.pending.is_some() || self.image.as_ref().is_some_and(|t| t.3)) as u8 as f64),
            ("obs.saturated", mean.iter().filter(|&&x| x >= sc.det.full as f32).count() as f64 / (n * n) as f64),
            ("obs.dose_max", dmax),
            // Accumulated dose at the area being viewed (the target in low-dose work).
            ("obs.dose_here", self.dose.at(win.x0 + n as f64 * dx / 2.0, win.y0 + n as f64 * dx / 2.0)),
            ("obs.screen_j", j_det),
            ("obs.radius", il.radius),
            ("obs.alpha", il.alpha),
            ("obs.alpha_s", il.alpha_s),
            ("obs.walk", walk),
            ("obs.dx", dx),
            ("obs.level", self.level as f64),
            ("obs.err0", self.lv[0].err),
            ("obs.vacuum_ok", valves as u8 as f64),
            ("obs.vacuum", vacuum),
            ("obs.stage_moving", (travel > 1e-12) as u8 as f64),
            ("obs.exchange", self.exchange.max(0.0)),
            // Ground truth: where the frame's centre lies on the specimen (drift and image shift included).
            ("obs.view_x", win.x0 + n as f64 * dx / 2.0),
            ("obs.view_y", win.y0 + n as f64 * dx / 2.0),
            ("obs.stage_x", self.last_stage.unwrap_or_default()[0]),
            ("obs.stage_y", self.last_stage.unwrap_or_default()[1]),
            ("obs.specimen", self.cur as f64),
            ("obs.fil_wear", tem_column::wear(knobs.heat, knobs.h_sat)),
            ("obs.ccd_burn", 0.0),
            ("obs.defocus", im.ab.c1),
            ("obs.euc", dz_e),
            ("obs.alpha_wobble", rocked - a),
            ("obs.t_lambda", self.tlam),
            ("obs.plasmon_ev", self.ep),
            ("obs.rotation", rot),
            ("obs.probe", if stem { self.probe_rms } else { 0.0 }),
            ("obs.probe_alpha", if stem { alpha } else { 0.0 }),
            ("obs.zero_loss", self.zl),
            ("obs.df", (!diff && ap > 0.0 && !bright_field) as u8 as f64),
            ("obs.a1", a1r),
            ("obs.coma", b2[0].hypot(b2[1])),
            ("obs.a2", a2[0].hypot(a2[1])),
            ("obs.c2_stig", knobs.c2_stig[0].hypot(knobs.c2_stig[1])),
            ("obs.drift", v[0].hypot(v[1])),
        ] {
            b.obs.insert(k.into(), v);
        }
        // Live FFT: Hann-windowed power spectrum, averaged over frames until the view changes.
        if live_fft && new_frame {
            let mu = img.iter().sum::<f32>() / (n * n) as f32;
            let hann: Vec<f32> = (0..n).map(|i| (PI * (i as f64 + 0.5) / n as f64).sin().powi(2) as f32).collect();
            let mut w: Vec<C32> = img.iter().enumerate().map(|(i, &x)| C32::new((x - mu) * hann[i % n] * hann[i / n], 0.0)).collect();
            self.fft.forward(&mut w);
            let p = fftshift(&w.iter().map(|c| c.norm_sqr()).collect::<Vec<f32>>(), n);
            let fresh = self.fft_key != Some((im, vkey));
            self.fft_key = Some((im, vkey));
            self.psd = if fresh { p } else { self.psd.iter().zip(&p).map(|(a, b)| 0.6 * a + 0.4 * b).collect() };
            b.screens.insert("fft".into(), Arc::new(Image { w: n, h: n, px: self.psd.clone() }));
        } else if !live_fft || self.fft_key.is_none() {
            b.screens.remove("fft");
        }
        b.screens.insert("phosphor".into(), Arc::new(Image { w: n, h: n, px: self.phosphor.clone() }));
        b.screens.insert("truth".into(), self.truth.clone());
        // Views: the electrons through each pixel this exposure (beam footprint; the STEM raster; a parked probe).
        let electrons: Vec<f32> = if stem {
            let all = (il.current / QE * exposure) as f32;
            if diff { (0..n * n).map(|i| if i == (n / 2) * n + n / 2 { all } else { 0.0 }).collect() } else { vec![all / (n * n) as f32; n * n] }
        } else {
            foot.iter().map(|&f| (jr * f * exposure * dx * dx) as f32).collect()
        };
        let frame = views::Frame { kv, n, electrons: &electrons, beam: il.current / QE * exposure, rho: &self.rho_n, tl: &self.tl_n, ep: self.ep, de: sc.de_ev, beta: if ap > 0.0 { ap } else { 0.02 }, seed: self.seed ^ self.frame };
        for v in &mut self.views {
            if let Some((name, img)) = v.render(&frame, &|k| ctl(b, k)) {
                b.screens.insert(name.into(), Arc::new(img));
            }
        }
        for name in ["eds", "eels"] {
            if ctl(b, name) == 0.0 {
                b.screens.remove(name);
            }
        }
        // A view not rendered yet: what is on show follows the stage, the image shift and the magnification, so the
        // specimen visibly answers the controls at once; the new view replaces it when ready.
        let mut img = img;
        if render_pending && !diff && self.seen_dx > 0.0 {
            let z = dx / self.seen_dx;
            let d = [q[0] * z - self.seen_q[0], q[1] * z - self.seen_q[1]].map(|d| if z == 1.0 { d.round() } else { d });
            if d != [0.0; 2] || z != 1.0 {
                img = slide(&img, n, d, z);
                self.phosphor = slide(&self.phosphor, n, d, z);
                b.screens.insert("phosphor".into(), Arc::new(Image { w: n, h: n, px: self.phosphor.clone() }));
                (self.seen_q, self.seen_dx) = ([(self.seen_q[0] + d[0]) / z, (self.seen_q[1] + d[1]) / z], dx);
            }
        } else if !render_pending {
            (self.seen_q, self.seen_dx) = (q, dx);
        }
        b.screens.insert("screen".into(), Arc::new(Image { w: n, h: n, px: img }));
        None
    }
}

/// 8-bit display mapping: log + robust (0.5..99.9 %) range for diffraction and spectra, mean +/- 3 sigma otherwise.
pub fn to_u8(img: &Image, log: bool) -> Vec<u8> {
    let v: Vec<f32> = if log { img.px.iter().map(|&x| x.max(0.0).ln_1p()).collect() } else { img.px.clone() };
    if v.is_empty() || v.iter().all(|&x| x == 0.0) { return vec![0; v.len()]; }
    let m = v.len() as f32;
    let (lo, hi) = if log {
        let mut s: Vec<f32> = v.iter().step_by((v.len() / 8192).max(1)).cloned().collect();
        s.sort_by(f32::total_cmp);
        let q = |p: f64| s[((s.len() - 1) as f64 * p) as usize];
        (q(0.005), q(0.999))
    } else {
        let mu = v.iter().sum::<f32>() / m;
        let sd = (v.iter().map(|x| (x - mu).powi(2)).sum::<f32>() / m).sqrt().max(1e-12);
        ((mu - 3.0 * sd).max(0.0), (mu + 3.0 * sd).max(8.0))
    };
    v.iter().map(|&x| (255.0 * (x - lo) / (hi - lo).max(1e-12)).clamp(0.0, 255.0) as u8).collect()
}

/// Illustrative eye response to phosphor electron flux, separate from camera autocontrast. `eye`: sensitivity
/// relative to a light-adapted eye (dark adaptation raises it).
pub fn phosphor_u8(img: &Image, pixel: f64, eye: f64) -> Vec<u8> {
    let half = (3e12 * pixel * pixel / eye) as f32;
    img.px.iter().map(|&x| (255.0 * (x.max(0.0) / (x.max(0.0) + half)).powf(1.0 / 2.2)) as u8).collect()
}

pub fn write_pgm(path: &Path, img: &Image, log: bool) -> std::io::Result<()> {
    let mut out = format!("P5\n{} {}\n255\n", img.w, img.h).into_bytes();
    out.extend(to_u8(img, log));
    std::fs::write(path, out)
}

/// Where sample files live: `$TEM_SAMPLES`, else `./samples`, else the repo's `samples/`.
pub fn sample_dir() -> std::path::PathBuf {
    std::env::var("TEM_SAMPLES").map(Into::into).unwrap_or_else(|_| {
        let p = Path::new("samples");
        if p.is_dir() { p.into() } else { Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples") }
    })
}

/// Samples added at run time (dropped on the console; the only way in the browser) and a version counter.
static ADDED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(vec![]);
static ADDED_V: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Validate and register a sample file's text; returns its name. Frontends rescan when `added_version` moves.
pub fn add_sample(src: &str) -> Result<String, String> {
    let name = sample::parse(src)?.name;
    ADDED.lock().map_err(|e| e.to_string())?.push(src.into());
    ADDED_V.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(name)
}

pub fn added_version() -> u64 {
    ADDED_V.load(std::sync::atomic::Ordering::Relaxed)
}

/// Presets, the sample directory's TOML files, samples added at run time, then this microscope's own `samples`
/// (sample-file TOML); errors are reported, not fatal.
pub fn library(seed: u64, samples: &[String]) -> (Vec<Arc<Scene>>, Vec<String>) {
    let (mut lib, mut errs) = sample::library(seed, &sample_dir());
    lib.extend(ADDED.lock().map(|v| v.iter().filter_map(|t| sample::parse_seeded(t, seed).ok()).collect::<Vec<_>>()).unwrap_or_default());
    for t in samples {
        sample::parse_seeded(t, seed).map_or_else(|e| errs.push(e), |s| lib.push(s));
    }
    // No file system in the browser: ship the repo's samples inside the binary.
    #[cfg(target_arch = "wasm32")]
    lib.extend([include_str!("../../../samples/cnt-mix.toml"), include_str!("../../../samples/graphite-flake.toml"), include_str!("../../../samples/mgo-cubes.toml"), include_str!("../../../samples/pt-on-carbon.toml")].map(|t| sample::parse_seeded(t, seed).expect("shipped sample")));
    (lib.into_iter().map(Arc::new).collect(), errs)
}

/// Build a simulation from a scenario (`scene`, `n`, `budget` keys) with the TEM twin attached.
pub fn sim_from(s: &Scenario) -> Result<Sim, String> {
    sim_with(s, false)
}

/// As [`sim_from`] with background rebakes: never stalls, frames stay within the fidelity budget.
pub fn sim_live(s: &Scenario) -> Result<Sim, String> {
    sim_with(s, true)
}

/// Real time: advance by the wall-clock seconds spent, so dose and drift stay per real second; an airlock cycle
/// (minutes, no beam) runs 30x faster, its instrument time unchanged.
pub fn step_live(sim: &mut Sim, wall: f64) {
    let ff = if sim.bus.obs.get("obs.exchange").is_some_and(|&x| x > 0.0) { 30.0 } else { 1.0 };
    // At most a quarter second per step: a step that waited on a bake must not jump the specimen's dose and drift
    // by the whole wait (it pushed knock-on damage a level and invalidated the fresh bake).
    sim.step((ff * wall).clamp(1e-6, 0.25 * ff));
}

fn sim_with(s: &Scenario, async_bake: bool) -> Result<Sim, String> {
    let samples: Vec<String> = s.get("samples", vec![]);
    let (lib, errs) = library(s.seed, &samples);
    errs.iter().for_each(|e| eprintln!("sample: {e}"));
    let name: String = s.get("scene", "au-np".to_string());
    let cur = lib.iter().position(|x| x.name == name).ok_or(format!("unknown scene {name}; have {:?}", lib.iter().map(|x| &x.name).collect::<Vec<_>>()))?;
    let mut scope = Scope::named(&s.get("instrument", String::new()))?;
    (scope.exchange, scope.stage_speed) = (s.get("exchange", scope.exchange), s.get("stage_speed", scope.stage_speed));
    // Real time on one thread (the browser, or `realtime = true`): the projection model at the view's own sampling,
    // atoms where the view holds few enough of them, no damage re-rendering, and a blocking bake waits until the
    // controls rest.
    let realtime = !async_bake && s.get("realtime", cfg!(target_arch = "wasm32"));
    // A console answers the hand: the play in the stage drive is there for a scenario that asks for it.
    (scope.wander, scope.backlash) = (s.get("wander", scope.wander), s.get("backlash", if async_bake || realtime { 0.0 } else { scope.backlash }));
    (scope.cs, scope.cc, scope.de_ev) = (s.get("cs", scope.cs), s.get("cc", scope.cc), s.get("de_ev", scope.de_ev));
    let lib = if realtime { lib.into_iter().map(|s| Arc::new(Scene { atoms_max: 1e5, ..(*s).clone() })).collect() } else { lib };
    let mut tem = Tem::new(scope, lib, cur, s.get("n", 512), s.seed);
    tem.samples = samples;
    tem.async_bake = async_bake;
    tem.oversample = s.get("oversample", OVERSAMPLE as i64).max(1) as usize;
    (tem.realtime, tem.interactive) = (realtime, async_bake || realtime);
    if realtime {
        tem.oversample = 1;
    }
    let mut sim = Sim::new(if realtime { f64::INFINITY } else { s.get("budget", 0.5) }).add(tem);
    sim.bus.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
    sim.bus.controls.insert("specimen".into(), cur as f64);
    s.apply(&mut sim);
    Ok(sim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tem_specimen::multislice;

    fn tem(scene: Scene, n: usize) -> Tem {
        Tem::new(Scope::lab6_200kv(), vec![Arc::new(scene)], 0, n, 7)
    }
    fn run(events: &[(f64, &str, f64)], steps: usize) -> Sim {
        let mut s = Sim::new(0.5).add(tem(presets::carbon_film(10e-9), 64));
        s.schedule(events.iter().map(|&(t, k, v)| Event { t, key: k.into(), value: v }));
        (0..steps).for_each(|_| s.step(0.1));
        s
    }
    fn contrast(s: &Sim) -> f64 {
        let p = &s.bus.screens["screen"].px;
        let m = p.iter().map(|&x| x as f64).sum::<f64>() / p.len() as f64;
        (p.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / p.len() as f64).sqrt() / m
    }

    #[test]
    fn real_time_frames_follow_the_stage_and_the_magnification_at_once() {
        // One thread: a pan or a zoom is on the monitor the step it is made, as the frame on show moved and scaled,
        // and the view itself is rendered once the controls rest.
        let s: Scenario = toml::from_str("scene = \"au-np\"\nn = 64\nrealtime = true\nwander = 0\n[controls]\nmag = 2e5\n\"screen.up\" = 1\nexposure = 0.05").unwrap();
        let mut sim = sim_from(&s).unwrap();
        let shot = |sim: &mut Sim, key: &str, v: f64| {
            (0..20).for_each(|_| sim.step(0.05));
            let (a, dx) = (sim.bus.screens["screen"].px.clone(), sim.bus.obs["obs.camera_dx"]);
            sim.input(key, if key == "mag" { v } else { ctl(&sim.bus, key) + v * dx });
            sim.step(0.05);
            assert_eq!(sim.bus.obs["obs.render_pending"], 1.0, "{key}");
            (a, sim.bus.screens["screen"].px.clone())
        };
        let (a, b) = shot(&mut sim, "stage.x", 10.0);
        assert!((0..64 * 64).filter(|i| i % 64 < 54).all(|i| b[i] == a[i + 10]), "ten pixels of stage are ten pixels of image");
        let (a, b) = shot(&mut sim, "mag", 4e5);
        assert!((0..64 * 64).all(|i| b[i] == a[(16 + i / 64 / 2) * 64 + 16 + i % 64 / 2]), "twice the magnification is the middle, twice the size");
        (0..10).for_each(|_| sim.step(0.05));
        assert_eq!((sim.bus.obs["obs.render_pending"], sim.bus.obs["obs.camera_dx"]), (0.0, 20e-6 / 4e5));
    }

    /// validation/talos.md: what the twin's optics can check of the Talos datasheet.
    #[test]
    fn talos_meets_its_datasheet() {
        let t = Scope::named("talos-f200x").unwrap();
        let lam = wavelength(2e5);
        let info = (PI * lam * t.focal_spread(2e5) / 2.0).sqrt();
        assert!(info <= 0.12e-9, "TEM information limit {:.3} nm > 0.12 nm", info * 1e9);
        let probe = 0.43 * t.cs.powf(0.25) * lam.powf(0.75);
        assert!(probe <= 0.16e-9, "STEM resolution {:.3} nm > 0.16 nm", probe * 1e9);
        assert!(t.wander * 60.0 <= 0.5e-9, "drift {:.2} nm/min > 0.5", t.wander * 60e9);
        assert_eq!((t.det_px, t.z_travel), (14e-6, 0.375e-3));
    }

    #[test]
    fn talos_x_feg_is_brighter_and_more_coherent_than_lab6() {
        let (l, t) = (Scope::named("jeol-2100").unwrap(), Scope::named("talos-f200x").unwrap());
        let b = |g: &Geometry| g.i_sat / (PI * g.src_r * g.gun_theta).powi(2);
        assert!(b(&t.geo) > 1e3 * b(&l.geo) && t.focal_spread(2e5) < l.focal_spread(2e5));
        assert!(Scope::named("nope").is_err());
    }

    #[test]
    fn beam_current_follows_constant_reduced_brightness() {
        let current = |kv: f64| {
            let mut t = tem(presets::carbon_film(10e-9), 32);
            let mut b = Bus::default();
            b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
            b.controls.insert("ht".into(), kv);
            t.step(0.0, 0.0, &mut b);
            b.obs["obs.current"]
        };
        let vstar = |v: f64| v * (1.0 + QE * v / (2.0 * ME * CL * CL));
        assert!((current(100e3) / current(200e3) / (vstar(100e3) / vstar(200e3)) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn projector_ellipticity_stretches_rings_along_its_axis() {
        // A ring of radius 40 px becomes an ellipse with semi-axes 40 (1 +/- e) along phi and across it.
        let n = 128;
        let ring: Vec<f32> = (0..n * n).map(|i| { let r = ((i % n) as f64 + 0.5 - 64.0).hypot((i / n) as f64 + 0.5 - 64.0); (-(r - 40.0).powi(2) / 2.0).exp() as f32 }).collect();
        let w = warp(&ring, n, 0.0, [0.05, 0.0]);
        let peak = |dx: i64, dy: i64| (0..60).max_by(|&a, &b| w[(64 + dy * a) as usize * n + (64 + dx * a) as usize].total_cmp(&w[(64 + dy * b) as usize * n + (64 + dx * b) as usize])).unwrap();
        // Pixel a along an axis lies a + 0.5 px from the centre.
        assert!((peak(1, 0) as f64 + 0.5 - 42.0).abs() <= 0.5 && (peak(0, 1) as f64 + 0.5 - 38.0).abs() <= 0.5);
    }

    #[test]
    fn beam_moves_radiation_sensitive_specimens() {
        // ~1.5 nm over the first ~40 e/A^2 for a beam-sensitive film; nothing for a radiation-hard one.
        let moved = |sensitive: bool| {
            let mut scene = presets::carbon_film(10e-9);
            scene.parts[0].mat.radiolysis = sensitive.then(|| Arc::new(tem_specimen::radiolysis::Params::resin()));
            let mut t = tem(scene, 32);
            t.scope.wander = 0.0;
            let mut b = Bus::default();
            b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
            (0..=40).for_each(|i| { t.step(i as f64 * 5e-3, 5e-3, &mut b); });
            (t.drift[0].hypot(t.drift[1]), t.dose.projected(0.0, 0.0, Rotation::default()) * 1e-20)
        };
        let ((sensitive, dose), (hard, _)) = (moved(true), moved(false));
        let expected = (8.0 * (1.0 - (-dose / 4.0).exp()) + 0.2 * dose) * 1e-10;
        assert!(hard < 1e-13 && (sensitive / expected - 1.0).abs() < 0.2, "moved {sensitive:.3e} m after {dose:.1} e/A^2, expected {expected:.3e}");
    }

    #[test]
    fn stage_backlash_swallows_small_reversals() {
        let mut t = tem(presets::carbon_film(10e-9), 32);
        t.scope.wander = 0.0;
        let mut b = Bus::default();
        b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
        let mut at = |x: f64| { b.controls.insert("stage.x".into(), x); t.step(0.0, 1.0, &mut b); t.last_stage.unwrap()[0] };
        assert_eq!(at(0.0), 0.0);
        assert!((at(200e-9) - 175e-9).abs() < 1e-15, "the first move takes up half the play");
        assert!((at(170e-9) - 175e-9).abs() < 1e-15, "a 30 nm reversal stays inside the 50 nm play");
        assert!((at(100e-9) - 125e-9).abs() < 1e-15, "past the play it follows, 25 nm behind");
    }

    #[test]
    fn the_stage_travels_at_its_speed() {
        // 1 mm at 100 um/s: 10 s on the way, then there (less the play).
        let mut t = tem(presets::carbon_film(10e-9), 32);
        t.scope.wander = 0.0;
        let mut b = Bus::default();
        b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
        t.step(0.0, 0.1, &mut b);
        b.controls.insert("stage.x".into(), 1e-3);
        let x: Vec<f64> = (0..12).map(|i| { t.step(i as f64, 1.0, &mut b); b.obs["obs.stage_x"] }).collect();
        assert!((x[4] - 5e-4).abs() < 1e-9 && (x[11] - (1e-3 - 25e-9)).abs() < 1e-12, "{x:?}");
    }

    #[test]
    fn random_drift_has_its_rms_speed() {
        let mut t = tem(presets::carbon_film(10e-9), 32);
        let mut b = Bus::default();
        b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
        let speeds: Vec<f64> = (0..400).map(|i| { t.frame = i; t.step(i as f64 * 5.0, 5.0, &mut b); t.wander[0] }).collect();
        let rms = (speeds.iter().map(|v| v * v).sum::<f64>() / speeds.len() as f64).sqrt();
        assert!((rms / t.scope.wander - 1.0).abs() < 0.25, "{rms}");
    }

    #[test]
    fn exit_wave_resamples_exactly_onto_a_panned_view_of_its_field() {
        // A bake twice as fine as the view, its exit wave a sum of plane waves inside the view's band; the view panned
        // by a fraction of a pixel. Its samples must be the waves' own values (phase ramp, scale, crop).
        let (n, dx) = (64, 0.05e-9);
        let mut t = tem(presets::carbon_film(1e-9), n);
        let (m, f) = (t.m, 2);
        let (mb, db) = (m * f, dx / f as f64);
        let field = m as f64 * dx;
        let waves = [(3.0, -5.0, 0.7), (-11.0, 2.0, 0.4), (17.0, 9.0, 0.25)];
        let psi = |x: f64, y: f64| waves.iter().map(|&(a, b, w)| C32::from_polar(w, (TAU * (a * x + b * y) / field) as f32)).sum::<C32>() + C32::new(1.0, 0.0);
        let exit: Vec<C32> = (0..mb * mb).map(|i| psi(((i % mb) as f64 + 0.5) * db, ((i / mb) as f64 + 0.5) * db)).collect();
        let bake = Bake { id: 1, x0: 0.0, y0: 0.0, dx: db, m: mb, kv: 200e3, tilt: [0.0; 2], stage: [0.0; 2], level: 1, over: 2, ko: -1, lorentz: false, atomic: true, exposure: None, exit, to_ref: 0.0, rho: vec![], xid: vec![], xt: vec![] };
        let (ox, oy) = (0.37 * dx, -1.81 * dx);
        let w = Window { x0: ox, y0: oy, g: Grid { n: m, dx } };
        let got = t.exit_on(&bake, &w);
        let err = (0..m * m).map(|i| (got[i] - psi(ox + ((i % m) as f64 + 0.5) * dx, oy + ((i / m) as f64 + 0.5) * dx)).norm()).fold(0f32, f32::max);
        assert!(err < 1e-4, "max error {err:e}");
        // Maps onto the coarser view: detail beyond its Nyquist (2.5 bake pixels per period) is averaged, not aliased.
        let map: Vec<f32> = (0..mb * mb).map(|i| 1.0 + (TAU * 0.4 * (i % mb) as f64).cos() as f32).collect();
        let got = resample(&bake, &map, &Window { x0: 0.0, y0: 0.0, g: Grid { n: m, dx } }, TENT);
        let inner = got.iter().enumerate().filter(|(i, _)| (1..m - 1).contains(&(i % m))); // edges clamp
        assert!(inner.map(|(_, &v)| (v - 1.0).abs()).fold(0.0, f32::max) < 0.05, "aliased: {:?}", &got[..8]);
    }

    #[test]
    fn moving_optics_preview_then_refine_to_the_full_image() {
        let image = |interactive: bool| {
            let mut t = tem(presets::carbon_film(10e-9), 64);
            t.interactive = interactive;
            let mut b = Bus::default();
            b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
            b.controls.insert("mag".into(), 4e5);
            t.step(0.0, 0.1, &mut b);
            b.controls.insert("obj.focus".into(), -120e-9);
            t.step(0.1, 0.1, &mut b);
            let moving = t.image.as_ref().unwrap().3;
            t.step(0.5, 0.4, &mut b);
            (moving, t.image.clone().unwrap())
        };
        let ((moving, rested), (_, exact)) = (image(true), image(false));
        assert!(moving && !rested.3, "preview while moving, full image at rest");
        assert_eq!(rested.2, exact.2);
    }

    #[test]
    fn sphere_keeps_tem_attenuation_and_stem_signal_under_stage_rotation() {
        let mut scene=presets::carbon_film(1e-9);
        scene.parts=vec![tem_specimen::Part { shape:tem_specimen::Shape::Ball([0.0;3],8e-9),
            mat:tem_specimen::Material::continuum(&[(6,1e29)]) }];
        scene.contam=0.0;
        let mut t=tem(scene,64); let mut b=Bus::default();
        b.controls.extend([("stem",1.0),("cond_ap.r",10e-6)].map(|(k,v)|(k.into(),v)));
        t.step(0.0,0.0,&mut b); let initial=(t.tlam,t.stem_hat[0].re);
        b.controls.insert("stage.a".into(),PI/3.0); b.controls.insert("stage.b".into(),0.4);
        t.step(1.0,0.0,&mut b);
        assert!((t.tlam/initial.0-1.0).abs()<1e-6);
        assert!((t.stem_hat[0].re/initial.1-1.0).abs()<1e-6);
    }

    #[test]
    fn dose_follows_material_under_tilt_and_preserves_projected_budget() {
        let r=Rotation::new([0.4,0.7]); let point=[180e-9,-90e-9,0.0]; let lab=r.apply(point);
        for rectangle in [false,true] {
            let mut dose=Dose::default(); let axes=[30e-9,12e-9,0.6];
            dose.deposit([lab[0],lab[1]],axes,rectangle,3e20,r,200e3,0.0,0.0);
            let electrons=dose.0.iter().map(|(&(_,l,_,_),d)|d*Dose::tile(l).powi(2)).sum::<f64>()*r.0[2][2].abs();
            let expected=3e20*axes[0]*axes[1]*if rectangle { 4.0 } else { PI };
            assert!((electrons/expected-1.0).abs()<1e-12);
            let r2=Rotation::new([-0.5,-0.3]); let p2=r2.apply(point);
            let before=dose.projected(lab[0],lab[1],r);
            assert!(before>2.9e20 && before<3.1e20);
            assert_eq!(dose.projected(p2[0],p2[1],r2),before);
        }
    }

    #[test]
    fn exit_reference_is_independent_of_vacuum_padding() {
        let g=Grid { n:32,dx:0.1e-9 }; let fft=Fft2::new(g.n); let tilt=[0.01,-0.005];
        let mut s=tem_specimen::Slices { g,dz:0.25e-9,z0:0.0,
            v:vec![(0..g.n*g.n).map(|i|1e-10*(TAU*(i%g.n) as f64/g.n as f64).cos() as f32).collect()],
            rho:vec![],xid:vec![],xt:vec![] };
        let reference=s.thickness();
        let expected=multislice(&s,200e3,tilt,&fft);
        s.v.insert(0,vec![0.0;g.n*g.n]); s.z0-=s.dz;
        s.v.extend(vec![vec![0.0;g.n*g.n];5]);
        let mut got=multislice(&s,200e3,tilt,&fft);
        fft.forward(&mut got);
        replane_hat(&mut got,g,200e3,tilt,reference-s.z0-s.thickness());
        fft.inverse(&mut got);
        let err=got.iter().zip(&expected).map(|(a,b)|(a-b).norm_sqr() as f64).sum::<f64>()/(g.n*g.n) as f64;
        assert!(err.sqrt()<2e-6,"{err}");
    }

    #[test]
    fn column_reduces_to_pendelloesung_and_follows_rotated_bragg_conditions() {
        // Two beams at the Bragg condition: |psi_g|^2 = sin^2(pi t / xi); off Bragg the beam is weak.
        let kv = 200e3;
        let (gx, xi, r) = (5e9, 80e-9, Rotation::new([0.3, 0.2]));
        let gz = (-1.0 + (1.0 - (wavelength(kv) * gx).powi(2)).sqrt()) / wavelength(kv);
        let g = [[0.0; 3], r.inverse([gx, 0.0, gz])];
        let u = |i: usize, j: usize| if i == j { C64::default() } else { C64::new(1.0 / (wavelength(kv) * xi), 0.0) };
        let at = column(&g, u, kv, r, [0.0; 2], [wavelength(kv) * gx, 0.0], 1e-3, xi);
        for (k, row) in at.iter().enumerate() {
            let t = xi * k as f64 / (at.len() - 1) as f64;
            assert!((row.1 as f64 - (PI * t / xi).sin().powi(2)).abs() < 1e-4, "t {t}: {} vs analytic", row.1);
        }
        let off = column(&g, u, kv, r, [0.01, 0.0], [wavelength(kv) * gx + 0.01, 0.0], 1e-3, xi);
        assert!(off.iter().all(|x| x.0 < 0.1));
        assert!(stage_angle(10.0) == STAGE_LIMIT && stage_angle(-10.0) == -STAGE_LIMIT);
    }

    #[test]
    fn crystal_columns_are_tabulated_finely_over_the_beam_path() {
        // A 33 nm Si [110] slab, 10 um wide, seen as continuum: the direct beam at its centre is the many-beam
        // solution at 33 nm (tables span the beam's chord through the slab, not its 10 um diagonal).
        let (t, si) = (33e-9, tem_specimen::zincblende(14, 14, 0.5431e-9).zone([1.0, 1.0, 0.0]));
        let scene = Scene { parts: vec![tem_specimen::Part { shape: tem_specimen::Shape::Box([-5e-6, -5e-6, 0.0], [5e-6, 5e-6, t]), mat: si.clone() }], ..Default::default() };
        let mut tem = tem(scene, 64);
        let mut b = Bus::default();
        b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
        b.controls.insert("mag".into(), 2e4);
        tem.step(0.0, 0.1, &mut b);
        let got = tem.xd[32 * 64 + 32] as f64;
        let want = 1.0 - many_beam(si.lattice.as_ref().unwrap(), 200e3, Rotation::default(), [0.0; 2], [0.0; 2], 1.0, t, 40).last().unwrap().0 as f64;
        assert!((got - want).abs() < 0.01, "direct beam {got} vs {want}");
    }

    #[test]
    fn a_crystal_rendered_as_continuum_halos_only_its_thermal_diffuse_scattering() {
        // 33 nm Si [110] at 1.5 m: its Bragg beams are the column solver's; the halo is thermal diffuse, ~1e-4 of
        // the beam (the whole elastic scattering would be ~4e-2).
        let si = tem_specimen::zincblende(14, 14, 0.5431e-9).zone([1.0, 1.0, 0.0]);
        let scene = Scene { parts: vec![tem_specimen::Part { shape: tem_specimen::Shape::Box([-5e-6, -5e-6, 0.0], [5e-6, 5e-6, 33e-9]), mat: si }], ..Default::default() };
        let mut t = tem(scene, 128);
        let mut b = Bus::default();
        b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
        b.controls.extend([("mode", 1.0), ("cam.l", 1.5)].map(|(k, v)| (k.into(), v)));
        t.step(0.0, 0.1, &mut b);
        let at = |i: usize| t.halo.get(((i % 128) as f64 - 64.0).hypot((i / 128) as f64 - 64.0).round() as usize).copied().unwrap_or(0.0) as f64;
        let halo: f64 = (0..128 * 128).map(at).sum();
        assert!(halo > 0.0 && halo < 1e-3, "halo {halo:e}");
    }

    #[test]
    fn a_region_images_alike_from_any_bake() {
        // Au particles at 500 kx, -60 nm (plus the particles' depth): high-angle detail lands up to ~4 nm from where
        // it left. Two views 50 px apart, each baked for itself, must agree where they overlap; with an n/8 guard
        // (32 px) they agreed to 0.92-0.95.
        let n = 256;
        let image = |x: f64, level: usize| {
            let mut scope = Scope::talos_f200x();
            (scope.wander, scope.backlash) = (0.0, 0.0);
            let mut t = Tem::new(scope, vec![Arc::new(presets::au_np(1))], 0, n, 7);
            t.level = level;
            let mut b = Bus::default();
            b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
            b.controls.extend([("mag", 5e5), ("obj.focus", -60e-9), ("stage.x", x)].map(|(k, v)| (k.into(), v)));
            t.step(0.0, 0.01, &mut b);
            t.step(0.01, 0.01, &mut b);
            (t.image.clone().unwrap().2, t.dx(&b), t.mv)
        };
        for level in [0, 1] {
            let ((a, dx, m), (b, _, _)) = (image(0.0, level), image(50.0 * 0.028e-9, level));
            let s = (50.0 * 0.028e-9 / dx).round() as usize;
            let pairs: Vec<(f64, f64)> = (0..n).flat_map(|y| (0..n - s).map(move |x| (y, x))).map(|(y, x)| (a[y * n + x + s] as f64, b[y * n + x] as f64)).collect();
            let mean = |f: fn(&(f64, f64)) -> f64| pairs.iter().map(f).sum::<f64>() / pairs.len() as f64;
            let (ma, mb) = (mean(|p| p.0), mean(|p| p.1));
            let cov = pairs.iter().map(|p| (p.0 - ma) * (p.1 - mb)).sum::<f64>();
            let corr = cov / (pairs.iter().map(|p| (p.0 - ma).powi(2)).sum::<f64>() * pairs.iter().map(|p| (p.1 - mb).powi(2)).sum::<f64>()).sqrt();
            assert!(corr > 0.99, "level {level}: overlap agrees to {corr:.4} (padded to {m})");
        }
    }

    #[test]
    fn amorphous_carbon_shows_in_dark_field() {
        // A 3 mrad aperture 12.3 mrad off the beam: 10 nm of a-C sends ~8e-4 of the beam into it (single elastic
        // scattering); vacuum sends nothing.
        let df = |scene: Scene| {
            let mut t = tem(scene, 64);
            let mut b = Bus::default();
            b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
            b.controls.extend([("mag", 5e4), ("obj.ap", 3e-3), ("obj_ap.x", 12.3e-3)].map(|(k, v)| (k.into(), v)));
            t.step(0.0, 0.1, &mut b);
            assert_eq!(b.obs["obs.df"], 1.0);
            t.bg.iter().map(|&v| v as f64).sum::<f64>() / t.bg.len() as f64
        };
        let mut vacuum = presets::carbon_film(10e-9);
        vacuum.parts[0].mat = tem_specimen::Material::continuum(&[]);
        let (film, none) = (df(presets::carbon_film(10e-9)), df(vacuum));
        assert!((4e-4..1.6e-3).contains(&film) && none == 0.0, "film {film:e}, vacuum {none:e}");
    }

    #[test]
    fn trapped_gas_peaks_over_every_tile_level() {
        // Three equal exposures 10 min apart, the middle one by a slightly wider beam (another tile level): the most
        // held is right after the last, F (1 + e^(-600 / tau) + e^(-1200 / tau)), not each level's peak summed.
        let (mut d, f, tau) = (Dose::default(), 2.5e21, 1279.0);
        for (t, r) in [(0.0, 0.9e-6), (600.0, 1.1e-6), (1200.0, 0.9e-6)] {
            d.deposit([0.0; 2], [r, r, 0.0], false, f, Rotation::default(), 300e3, t, tau);
        }
        let want = f * (1.0 + (-600.0 / tau).exp() + (-1200.0 / tau).exp());
        assert!((d.trapped(10e-9, 10e-9) / want - 1.0).abs() < 0.03, "{:e} vs {want:e}", d.trapped(10e-9, 10e-9));
    }

    #[test]
    fn oversampled_bakes_count_every_electron_once() {
        // 50 nm a-C at 250 kx (multislice), aperture out: the finer the bake, the further out it scatters, past what
        // the view keeps. Coherent plus diffuse (with the inelastic) must not depend on it: what the bake lacks is
        // absorbed, what the view crops is diffuse, neither twice.
        let seen = |over: usize| {
            let mut t = tem(presets::carbon_film(50e-9), 64);
            (t.oversample, t.level) = (over, 1);
            let mut b = Bus::default();
            b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
            b.controls.extend([("mag", 2.5e5), ("obj.ap", 0.0)].map(|(k, v)| (k.into(), v)));
            t.step(0.0, 0.1, &mut b);
            let mean = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
            mean(&t.image.as_ref().unwrap().2) + mean(&t.bg)
        };
        let (one, four) = (seen(1), seen(4));
        assert!((four / one - 1.0).abs() < 0.005, "{one:.4} at 1x, {four:.4} at 4x");
    }

    #[test]
    fn many_beam_converges_conserves_electrons_and_matches_fine_multislice() {
        // Si [110] slab at the zone axis, 12 nm thick (strongly dynamical: the direct beam keeps only ~7 %).
        let (kv, t) = (200e3, 12e-9);
        let si = tem_specimen::zincblende(14, 14, 0.5431e-9).zone([1.0, 1.0, 0.0]);
        let lat = si.lattice.clone().unwrap();
        let direct = |r: &[(f32, f32)]| 1.0 - r.last().unwrap().0 as f64;
        // Reference: every zero-layer beam to 24 /nm solved exactly.
        let full: Vec<_> = tem_specimen::beam_list(&lat, 24e9).into_iter().filter(|b| b.1[2].abs() < 1e7).collect();
        let nb = full.len();
        let uij: Vec<C64> = (0..nb * nb).map(|k| tem_specimen::potential_coeff(&lat, kv, [0, 1, 2].map(|d| full[k / nb].0[d] - full[k % nb].0[d]))).collect();
        let g: Vec<[f64; 3]> = full.iter().map(|b| b.1).collect();
        let exact = column(&g, |i, j| uij[i * nb + j], kv, Rotation::default(), [0.0; 2], [0.0; 2], 1.0, t);
        assert!(exact.iter().all(|r| (r.1 - r.0).abs() < 1e-4), "electrons not conserved");
        // 40 strong beams + Bethe potentials reproduce it.
        let bethe = many_beam(&lat, kv, Rotation::default(), [0.0; 2], [0.0; 2], 1e-4, t, 40);
        assert!((direct(&bethe) - direct(&exact)).abs() < 0.015, "Bethe {:.3} vs exact {:.3}", direct(&bethe), direct(&exact));
        // Fine multislice of the same potential (0.0135 nm pixels, 0.25 nm slices) agrees.
        let n = 512;
        let fft = Fft2::new(n);
        let sc = Scene { name: "si".into(), parts: vec![tem_specimen::Part { shape: tem_specimen::Shape::Box([-1e-6, -1e-6, 0.0], [1e-6, 1e-6, t]), mat: si }], ..Default::default() };
        let w = Window { x0: 0.0, y0: 0.0, g: Grid { n, dx: 0.0135e-9 } };
        let s = sc.render(&w, 0.25e-9, &fft);
        let mut ex = multislice(&s, kv, [0.0; 2], &fft);
        fft.forward(&mut ex);
        let tot: f64 = ex.iter().map(|c| c.norm_sqr() as f64).sum();
        let ms = ex.iter().enumerate().filter(|(i, _)| w.g.freq(i % n).hypot(w.g.freq(i / n)) < 2.5 * w.g.dk()).map(|(_, c)| c.norm_sqr() as f64).sum::<f64>() / tot;
        assert!((direct(&exact) - ms).abs() < 0.03, "many-beam {:.3} vs multislice {ms:.3}", direct(&exact));
    }

    #[test]
    fn oversampled_bake_converges_thick_crystals() {
        // Si [110], 12 nm, viewed at 0.04 nm pixels (500 kx): direct-beam fraction of the exit wave. The view's
        // own grid misses the dynamical coupling to high-order beams; the oversampled, chunk-streamed bake
        // recovers it (exact many-beam: 0.066). Both stay unitary.
        let (kv, t) = (200e3, 12e-9);
        let si = tem_specimen::zincblende(14, 14, 0.5431e-9).zone([1.0, 1.0, 0.0]);
        let sc = Arc::new(Scene { name: "si".into(), parts: vec![tem_specimen::Part { shape: tem_specimen::Shape::Box([-1e-6, -1e-6, 0.0], [1e-6, 1e-6, t]), mat: si }], ..Default::default() });
        let n = 512;
        let direct = |over: usize| {
            let job = Job { scene: sc.clone(), fft: Arc::new(Fft2::new(n)), kv, x0: 0.0, y0: 0.0, dx: 0.04e-9, m: n, tilt: [0.0; 2], stage: [0.0; 2], level: 1, id: 0, over, ko: -1, lorentz: false, exposure: None, prev: None };
            let b = job.run();
            // The multislice alone: the slab's exit face is the scene's exit plane, so only the absorption is undone.
            let (mut e, g): (Vec<C32>, _) = (b.exit.iter().zip(absorption(&b.rho, kv, b.dx)).map(|(e, a)| e / a).collect(), Grid { n: b.m, dx: b.dx });
            let norm = e.iter().map(|c| c.norm_sqr() as f64).sum::<f64>() / (b.m * b.m) as f64;
            Fft2::new(b.m).forward(&mut e);
            let tot: f64 = e.iter().map(|c| c.norm_sqr() as f64).sum();
            (e.iter().enumerate().filter(|(i, _)| g.freq(i % b.m).hypot(g.freq(i / b.m)) < 2.5 * g.dk()).map(|(_, c)| c.norm_sqr() as f64).sum::<f64>() / tot, norm, b.rho.len())
        };
        let ((d1, n1, r1), (d2, n2, r2)) = (direct(1), direct(2));
        assert!((n1 - 1.0).abs() < 0.01 && (n2 - 1.0).abs() < 0.01, "norms {n1} {n2}");
        assert!(r1 == r2 && r2 > 0, "number-density maps survive streaming");
        assert!(d1 > 0.12 && (d2 - 0.066).abs() < 0.01, "direct beam: view grid {d1:.3}, oversampled {d2:.3}");
    }

    #[test]
    fn crystals_attenuate_by_thermal_diffuse_scattering_only() {
        // A 40 nm Au slab seen at coarse sampling (column path), tilted well off any zone, 10 mrad aperture. As a
        // crystal its elastic scattering is coherent: only TDS attenuates and the weak Bragg beams leave the direct
        // beam, so far more passes than through amorphous Au of the same density, and never more than vacuum.
        let mean = |mat: Option<tem_specimen::Material>| {
            let mut sc = presets::carbon_film(1e-9);
            // Keep the 1 nm carbon support (the "vacuum" reference); the slab sits on it.
            sc.parts.extend(mat.into_iter().map(|mat| tem_specimen::Part { shape: tem_specimen::Shape::Box([-5e-6, -5e-6, 1e-9], [5e-6, 5e-6, 41e-9]), mat }));
            sc.contam = 0.0;
            let mut s = Sim::new(0.5).add(tem(sc, 64));
            s.bus.controls.extend([("mag", 2e4), ("obj.ap", 10e-3), ("stage.a", 0.21), ("stage.b", 0.13), ("exposure", 1.0), ("screen.up", 1.0)].map(|(k, v)| (k.to_string(), v)));
            s.step(1.0); // one full exposure
            let p = &s.bus.screens["screen"].px;
            p.iter().map(|&x| x as f64).sum::<f64>() / p.len() as f64
        };
        let au = tem_specimen::fcc(79, 0.4078e-9).zone([0.0, 0.0, 1.0]);
        let amorphous = tem_specimen::Material { lattice: None, ..au.clone() };
        let (vac, cr, am) = (mean(None), mean(Some(au)), mean(Some(amorphous)));
        // Amorphous: exp(-sigma(>10 mrad) n t) ~ 0.03. Crystal: TDS is ~37 % of that cross-section beyond 10 mrad,
        // so exp(-0.37 x 3.4) ~ 0.29 before the (weak, off-zone) Bragg losses.
        assert!(cr <= vac * 1.02 && cr > 3.0 * am && (0.2..0.32).contains(&(cr / vac)), "vacuum {vac:.1}, crystal {cr:.1}, amorphous {am:.1}");
    }

    #[test]
    fn thick_crystals_keep_column_contrast_in_oversampled_views() {
        // A 60 nm Au [001] sphere at 40 kx is thick enough for multislice (level 1). Oversampling must not turn it
        // into atoms on the finer grid: it stays a continuum crystal with coupled-beam dark-field contrast.
        let mut sc = presets::carbon_film(10e-9);
        sc.parts.push(tem_specimen::Part { shape: tem_specimen::Shape::Ball([0.0, 0.0, 40e-9], 30e-9), mat: tem_specimen::fcc(79, 0.4078e-9).zone([0.0, 0.0, 1.0]) });
        let mut s = Sim::new(0.5).add(tem(sc, 128));
        s.bus.controls.extend([("mag", 4e4), ("obj.ap", 3e-3), ("obj_ap.x", 12.3e-3), ("exposure", 20.0), ("screen.up", 1.0)].map(|(k, v)| (k.to_string(), v)));
        s.step(20.0);
        let p = &s.bus.screens["screen"].px;
        let ring = |r0: f64, r1: f64| {
            let v: Vec<f64> = (0..128 * 128).filter(|i| (r0..r1).contains(&((i % 128) as f64 - 64.0).hypot((i / 128) as f64 - 64.0))).map(|i| p[i] as f64).collect();
            v.iter().sum::<f64>() / v.len() as f64
        };
        let (inside, corner) = (ring(0.0, 40.0), ring(62.0, 90.0));
        // Absolute level from the ladder-checked coupled-beam solver (Au (200) dark field within 2x of exact; the
        // 20 /nm beam set this once met overstated it ~4x). The support film is grey, not black: ~1/5 of that (its
        // single elastic scattering into the aperture, 7e-4 of the beam).
        assert!(inside > 0.2 && inside > 3.0 * corner && corner > 0.03, "dark field: particle {inside:.2}, background {corner:.3}");
    }

    #[test]
    fn deterministic_replay() {
        let ev = [(0.0, "mag", 4e5), (0.1, "fault.drift", 1e-9), (0.2, "obj.focus", -1e-7)];
        let (a, b) = (run(&ev, 4), run(&ev, 4));
        assert_eq!(a.bus.screens["screen"].px, b.bus.screens["screen"].px);
    }

    #[test]
    fn dose_conserves_electrons_and_covers_scan_corners() {
        for (axes, rectangle) in [([80e-9, 12e-9, 0.7], false), ([40e-9, 40e-9, 0.0], true), ([0.1e-9, 0.1e-9, 0.0], false)] {
            let mut dose = Dose::default();
            dose.deposit([0.0; 2], axes, rectangle, 3e20, Rotation::default(), 200e3, 0.0, 0.0);
            let integrated: f64 = dose.0.iter().map(|(&(_, l, _, _), d)| d * Dose::tile(l).powi(2)).sum();
            let area = axes[0] * axes[1] * if rectangle { 4.0 } else { PI };
            assert!((integrated / (3e20 * area) - 1.0).abs() < 1e-12);
            if rectangle { assert!(dose.at(35e-9, 35e-9) > 0.0); }
        }
    }

    #[test]
    fn camera_waits_for_exposure_and_phosphor_fades_after_blanking() {
        let mut s = run(&[(0.0, "exposure", 0.3)], 1);
        assert_eq!(s.bus.obs["obs.camera_frames"], 0.0);
        assert!(s.bus.screens["screen"].px.iter().all(|&v| v == 0.0));
        s.step(0.1);
        s.step(0.1);
        assert_eq!(s.bus.obs["obs.camera_frames"], 1.0);
        let frame = s.bus.screens["screen"].px.clone();
        s.step(0.1);
        assert_eq!(s.bus.screens["screen"].px, frame);
        s.input("screen.up", 0.0);
        s.step(0.1);
        let light: f32 = s.bus.screens["phosphor"].px.iter().sum();
        s.input("beam.blank", 1.0);
        s.step(0.1);
        let dark: f32 = s.bus.screens["phosphor"].px.iter().sum();
        assert!((dark / light - (-0.1_f32 / 0.08).exp()).abs() < 1e-5);
        assert_eq!(to_u8(&Image { w: 2, h: 2, px: vec![0.0; 4] }, false), vec![0; 4]);
    }

    #[test]
    fn vacuum_diffraction_accounts_for_selected_electrons() {
        let mut scene = presets::carbon_film(1e-9);
        scene.parts[0].mat = tem_specimen::Material::continuum(&[]);
        let mut scope = Scope::lab6_200kv();
        scope.det = Detector::DIRECT;
        let mut s = Sim::new(0.5).add(Tem::new(scope, vec![Arc::new(scene)], 0, 128, 7));
        s.bus.controls.extend([("mode", 1.0), ("saed.r", 20e-9), ("exposure", 1.0)].map(|(k, v)| (k.into(), v)));
        s.step(1.0);
        let expected = s.bus.obs["obs.dose_rate"] * PI * (20e-9_f64).powi(2);
        let actual: f64 = s.bus.screens["screen"].px.iter().map(|&v| v as f64).sum();
        assert!((actual / expected - 1.0).abs() < 0.03, "{actual} vs {expected}");
    }

    #[test]
    fn nanotubes_lose_atoms_under_a_300_kv_beam_but_not_at_80() {
        // A single-walled tube from the sample's ground truth, viewed atom by atom at its top, then given 1e6 e/A^2.
        // The next bake renders the knocked-out atoms as gone: fewer carbon atoms in the view at 300 kV, none
        // missing at 80 kV (below the knock-on threshold). The support film is not damaged in this model.
        let scene = Arc::new(sample::parse_seeded(include_str!("../../../samples/cnt-mix.toml"), 5).unwrap());
        let tubes = scene.tubes_in([-4e-6; 2], [4e-6; 2]);
        let tube = tubes.iter().find(|t| t.walls.len() == 1 && t.bundle == 0 && (t.b[0] - t.a[0]).hypot(t.b[1] - t.a[1]) > 100e-9).expect("an isolated SWCNT segment");
        let mid = [0, 1].map(|d| (tube.a[d] + tube.b[d]) / 2.0);
        let carbon = |kv: f64| {
            let mut scope = Scope::lab6_200kv();
            (scope.wander, scope.backlash) = (0.0, 0.0);
            let mut t = Tem::new(scope, vec![scene.clone()], 0, 128, 7);
            let mut b = Bus::default();
            b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
            b.controls.extend([("ht", kv), ("mag", 1e6), ("stage.x", mid[0]), ("stage.y", mid[1]), ("exposure", 0.01)].map(|(k, v)| (k.into(), v)));
            let atoms = |t: &Tem| t.bake.as_ref().unwrap().rho.iter().filter(|r| r.z == 6 && r.atoms).map(|r| r.map.iter().map(|&v| v as f64).sum::<f64>()).sum::<f64>();
            t.step(0.0, 0.01, &mut b);
            let before = atoms(&t);
            let jr = b.obs["obs.dose_rate"];
            t.step(0.01, 1e26 / jr, &mut b);
            t.step(1e26 / jr, 0.01, &mut b);
            assert!(t.bake.as_ref().unwrap().ko >= 0, "a knock-on rebake");
            atoms(&t) / before
        };
        let (low, high) = (carbon(80e3), carbon(300e3));
        eprintln!("carbon left in view: {low:.4} at 80 kV, {high:.4} at 300 kV");
        assert!((low - 1.0).abs() < 1e-6 && high < 0.995);
    }

    #[test]
    fn mos2_loses_sulfur_in_view_at_300_kv_and_hardly_at_80() {
        // Suspended MoS2 (samples/mos2.toml) atom by atom, then 1e5 e/A^2: the next bake has lost exit-face sulfur
        // at ~160 b (300 kV) but only ~5 b at 80 kV; molybdenum stays.
        let scene = Arc::new(sample::parse(include_str!("../../../samples/mos2.toml")).unwrap());
        let left = |kv: f64| {
            let mut scope = Scope::lab6_200kv();
            (scope.wander, scope.backlash) = (0.0, 0.0);
            let mut t = Tem::new(scope, vec![scene.clone()], 0, 128, 7);
            let mut b = Bus::default();
            b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
            b.controls.extend([("ht", kv), ("mag", 5e5), ("stage.x", 100e-9), ("stage.y", 50e-9), ("exposure", 0.01)].map(|(k, v)| (k.into(), v)));
            let count = |t: &Tem, z: u8| t.bake.as_ref().unwrap().rho.iter().filter(|r| r.z == z && r.atoms).map(|r| r.map.iter().map(|&v| v as f64).sum::<f64>()).sum::<f64>();
            t.step(0.0, 0.01, &mut b);
            let (s0, m0) = (count(&t, 16), count(&t, 42));
            let jr = b.obs["obs.dose_rate"];
            t.step(0.01, 1e25 / jr, &mut b);
            t.step(1e25 / jr, 0.01, &mut b);
            assert!(t.bake.as_ref().unwrap().ko >= 0, "a damage rebake");
            assert!((count(&t, 42) / m0 - 1.0).abs() < 1e-6);
            count(&t, 16) / s0
        };
        let (low, high) = (left(80e3), left(300e3));
        eprintln!("sulfur left in view: {low:.4} at 80 kV, {high:.4} at 300 kV");
        assert!(low > 0.99 && high < 0.95, "{low} {high}");
    }

    #[test]
    fn convergent_beam_disks_carry_dynamical_contrast_in_a_thick_crystal() {
        // A 3 mrad probe parked on 33 nm of Si [110] (si-device), CBED at 0.06 m (the (111) disks at 8 mrad within the
        // camera's +-21 mrad): the transmitted disk is not uniform (rocking curve of the coupled beams) and the
        // diffracted disks take electrons; through vacuum the same disk is uniform and alone.
        let disk = |x: f64| {
            let mut s = Sim::new(0.5).add(tem(presets::si_device(), 128));
            s.bus.controls.extend([("mode", 1.0), ("stem", 1.0), ("cond_ap.r", 3e-6), ("stage.x", x), ("exposure", 1e-2), ("screen.up", 1.0), ("cam.l", 0.06)].map(|(k, v)| (k.to_string(), v)));
            s.step(0.01);
            s.step(0.01);
            let p = &s.bus.screens["screen"].px;
            let (n, r) = (128i64, 3e-3 * 0.06 / 20e-6);
            let at = |i: i64| ((i % n - n / 2) as f64).hypot((i / n - n / 2) as f64);
            let v: Vec<f64> = (0..n * n).filter(|&i| at(i) < 0.6 * r).map(|i| p[i as usize] as f64).collect();
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            let out = (0..n * n).filter(|&i| at(i) > 1.2 * r).map(|i| p[i as usize] as f64).sum::<f64>() / p.iter().map(|&v| v as f64).sum::<f64>();
            ((v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt() / mean, out)
        };
        let (crystal, vacuum) = (disk(-2e-6), disk(-20e-6));
        eprintln!("transmitted-disk contrast, share outside it: Si {crystal:.3?}, vacuum {vacuum:.3?}");
        assert!(crystal.0 > 3.0 * vacuum.0 && crystal.1 > 0.1 && vacuum.1 < 0.01, "{crystal:?} {vacuum:?}");
    }

    #[test]
    fn beam_tilt_moves_the_probe_cone_and_brings_coma() {
        // Through vacuum, 2 mrad of beam tilt moves the Ronchigram disk as it moves the SAED spot: by t / (det_px / L)
        // = 6 px at 0.06 m. The cone leaves the objective's axis: Cs turns that into coma, B2 = 3 C3 t, and a
        // field-emission probe (not hidden by its source) spreads.
        let shot = |stem: f64, t: f64| {
            let mut s = Sim::new(0.5).add(tem(presets::si_device(), 128));
            s.bus.controls.extend([("mode", 1.0), ("stem", stem), ("cond_ap.r", 3e-6), ("stage.x", -20e-6), ("exposure", 1e-2), ("screen.up", 1.0), ("cam.l", 0.06), ("saed.r", 0.0), ("beam.tilt_x", t)].map(|(k, v)| (k.to_string(), v)));
            s.step(0.01);
            s.step(0.01);
            let p = &s.bus.screens["screen"].px;
            p.iter().enumerate().map(|(i, &v)| v as f64 * (i % 128) as f64).sum::<f64>() / p.iter().map(|&v| v as f64).sum::<f64>()
        };
        for stem in [1.0, 0.0] {
            let dx = shot(stem, 2e-3) - shot(stem, 0.0);
            assert!((dx - 6.0).abs() < 0.6, "stem {stem}: the pattern moved {dx:.2} px");
        }
        // Concentration of the probe at its best focus, sum PSF^2 (Parseval on its spectrum).
        let probe = |t: f64| {
            let mut tem = Tem::new(Scope::talos_f200x(), vec![Arc::new(presets::carbon_film(1e-9))], 0, 128, 7);
            let mut b = Bus::default();
            b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
            b.controls.extend([("stem", 1.0), ("mag", 5e5), ("cond_ap.r", 7e-6), ("obj.focus", -20e-9), ("beam.tilt_x", t)].map(|(k, v)| (k.into(), v)));
            tem.step(0.0, 0.1, &mut b);
            tem.psf.as_ref().unwrap().3.iter().map(|c| c.norm_sqr() as f64).sum::<f64>()
        };
        let (on, off) = (probe(0.0), probe(2e-3));
        assert!(off < 0.85 * on, "probe concentration {on:e} on axis, {off:e} tilted");
    }

    #[test]
    fn lens_current_noise_is_not_relativistic() {
        let sc = Scope { de_ev: 0.0, ht_stab: 0.0, ..Scope::lab6_200kv() };
        assert!((sc.focal_spread(200e3) / (2.0 * sc.cc * sc.lens_stab) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn domain_walls_show_in_lorentz_mode_and_not_with_the_objective_on() {
        // Permalloy stripes (samples/permalloy.toml), 5 kx, 3 mm underfocus, near-parallel beam (~2 urad): with the
        // objective off the walls image as bright and dark lines (Fresnel contrast); with it on, its field saturates
        // the film and they vanish.
        let scene = Arc::new(sample::parse(include_str!("../../../samples/permalloy.toml")).unwrap());
        let walls = |lorentz: f64| {
            let mut scope = Scope::lab6_200kv();
            (scope.wander, scope.backlash) = (0.0, 0.0);
            let mut s = Sim::new(0.5).add(Tem::new(scope, vec![scene.clone()], 0, 128, 3));
            s.bus.controls.extend([("lorentz", lorentz), ("mag", 5e3), ("obj.focus", -3e-3), ("stage.x", -3e-6), ("exposure", 10.0), ("screen.up", 1.0), ("c2", 28.0)].map(|(k, v)| (k.to_string(), v)));
            s.step(10.0);
            s.step(10.0);
            let p = &s.bus.screens["screen"].px;
            let cols: Vec<f64> = (0..128).map(|x| (0..128).map(|y| p[y * 128 + x] as f64).sum::<f64>()).collect();
            let mean = cols.iter().sum::<f64>() / 128.0;
            (cols.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / 128.0).sqrt() / mean
        };
        let (off, on) = (walls(1.0), walls(0.0));
        eprintln!("wall contrast across the stripes: Lorentz {off:.3}, objective on {on:.3}");
        assert!(off > 4.0 * on && off > 0.03, "{off} {on}");
    }

    #[test]
    fn particles_in_the_selected_area_diffract_outside_the_window() {
        // An Au [110] particle 120 nm from the axis, outside the simulated window: its {111} spots appear at
        // their radius when the 250 nm SA aperture includes it, and not when a 50 nm aperture excludes it.
        let ring = |sa: f64, particle: bool| {
            let mut scene = presets::carbon_film(10e-9);
            if particle {
                let au = tem_specimen::fcc(79, 0.4078e-9).zone([1.0, 1.0, 0.0]);
                scene.parts.push(tem_specimen::Part { shape: tem_specimen::Shape::Ball([120e-9, 0.0, 15e-9], 5e-9), mat: au });
            }
            let mut scope = Scope::lab6_200kv();
            (scope.det, scope.wander, scope.ellipticity) = (Detector::DIRECT, 0.0, [0.0, 0.0]);
            let mut t = Tem::new(scope, vec![Arc::new(scene)], 0, 128, 7);
            let mut b = Bus::default();
            b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
            let set = [("mode", 1.0), ("cam.l", 0.08), ("saed.r", sa), ("exposure", 1.0), ("c2", 18.0)];
            b.controls.extend(set.map(|(k, v)| (k.into(), v)));
            t.step(0.0, 1.0, &mut b);
            assert!(b.obs["obs.radius"] > 200e-9, "beam covers the particle");
            let r111 = 3f64.sqrt() / 0.4078e-9 * 128.0 * b.obs["obs.dx"];
            let px = &b.screens["screen"].px;
            let on = |i: usize| (((i % 128) as f64 - 64.0).hypot((i / 128) as f64 - 64.0) / r111 - 1.0).abs() < 0.06;
            (0..128 * 128).filter(|&i| on(i)).map(|i| px[i] as f64).sum::<f64>()
        };
        let (with, without) = (ring(250e-9, true), ring(250e-9, false));
        assert!(with > 1.25 * without, "{with:.3e} vs {without:.3e}");
        assert!((ring(50e-9, true) / ring(50e-9, false) - 1.0).abs() < 1e-3);
    }

    #[test]
    fn selected_area_resolves_ellipse_orientation_and_partial_overlap() {
        // Independent adaptive-quadrature references; inputs scaled to micrometres.
        for (axes,offset,r,expected) in [([4.0,1.0,0.0],[0.0,0.0],2.0,7.418361744012332),
            ([4.0,1.0,0.7],[1.2,0.3],2.0,6.773922913817369),
            ([1.0,3.0,1.1],[2.0,-0.7],1.5,3.2447593610405)] {
            let got=selected_area([axes[0]*1e-6,axes[1]*1e-6,axes[2]],offset.map(|x|x*1e-6),r*1e-6);
            assert!((got/(expected*1e-12)-1.0).abs()<1e-4,"{got}");
        }
        assert_eq!(selected_area([4.0,1.0,0.7],[9.0,0.0],2.0),0.0);
        assert!((selected_area([4.0,1.0,0.7],[0.0,0.0],5.0)-4.0*PI).abs()<1e-12);
    }

    #[test]
    fn stem_responds_to_mass_loss_and_deposited_carbon() {
        for mass_loss in [true,false] {
            let mut scene=presets::carbon_film(10e-9);
            let chem=tem_specimen::radiolysis::Params { volatile: vec![(6,0.8,1.0)], ..tem_specimen::radiolysis::Params::resin() };
            scene.parts[0].mat=tem_specimen::Material { radiolysis: mass_loss.then(|| Arc::new(chem)), ..tem_specimen::Material::continuum(&[(6,1e29)]) };
            scene.contam=if mass_loss { 0.0 } else { 1e-29 };
            let mut t=tem(scene,64); let mut b=Bus::default();
            b.controls.extend([("stem",1.0),("cond_ap.r",10e-6),("cold_trap",0.0),("beam.blank",1.0)].map(|(k,v)|(k.into(),v)));
            t.step(0.0,0.0,&mut b); let before=t.stem_hat[0].re;
            t.dose.deposit([0.0,0.0],[1e-6,1e-6,0.0],false,1e21,Rotation::default(),200e3,0.0,0.0);
            (1..3).for_each(|i| { t.step(i as f64,0.0,&mut b); });
            let ratio=t.stem_hat[0].re/before;
            assert!(if mass_loss { ratio<0.4 } else { ratio>1.6 },"mass_loss={mass_loss}, ratio={ratio}");
        }
    }

    #[test]
    fn scheduler_switches_to_multislice_at_high_mag_on_the_first_step() {
        assert_eq!(run(&[], 1).bus.obs["obs.level"], 0.0);
        assert_eq!(run(&[(0.0, "mag", 5e5)], 1).bus.obs["obs.level"], 1.0);
    }

    #[test]
    fn vacuum_trip_and_blanker_darken_screen() {
        for k in ["fault.vacuum", "beam.blank"] {
            let s = run(&[(0.0, k, 1.0)], 2);
            assert!(s.bus.screens["screen"].px.iter().all(|&x| x.abs() < 3.0), "{k}");
        }
    }

    #[test]
    fn dose_lands_where_the_beam_is_not_where_you_look() {
        // Low-dose lesson: focusing next door irradiates this area too.
        let mut s = run(&[(0.0, "mag", 4e5), (0.0, "c2", 20.8)], 5);
        let d = s.bus.obs["obs.dose_max"];
        s.input("stage.x", 0.5 * s.bus.obs["obs.radius"]);
        s.step(0.1);
        assert!(s.bus.obs["obs.dose_max"] > d);
    }

    #[test]
    fn screen_current_follows_filament() {
        let j = |h| run(&[(0.0, "gun.heat", h)], 1).bus.obs["obs.screen_j"];
        assert!(j(0.7) < 1e-3 * j(1.1));
    }

    #[test]
    fn objective_aperture_sets_mass_thickness_contrast() {
        // Stained section at low mag: no aperture < 10 mrad < 3 mrad.
        let k = |ap| {
            let mut s = Sim::new(0.5).add(tem(presets::neuron(1), 128));
            s.bus.controls.extend([("mag", 3000.0), ("obj.ap", ap), ("exposure", 1.0)].map(|(k, v)| (k.to_string(), v)));
            s.step(ctl(&s.bus, "exposure"));
            contrast(&s)
        };
        let (a, b, c) = (k(0.0), k(10e-3), k(3e-3));
        assert!(a < b && b < c, "{a} {b} {c}");
    }

    #[test]
    fn bubbling_needs_more_dose_when_the_gas_has_time_to_leak() {
        // Cheng et al. 2014 (120 kV, ~-180 C, 17 e/A^2 per 1 s exposure): bubbling from the third exposure when they
        // are 10 s apart, ~3x the total dose when 10 min apart (H2 diffuses out between exposures). The calibrated
        // twin gives ~1.7x: the fit trades that ratio against Wu et al.'s ~50 e/A^2 in a single exposure.
        let p = tem_specimen::radiolysis::Params::protein();
        let exposures = |gap: f64| {
            let mut d = Dose::default();
            (1..40).find(|&k| {
                d.deposit([0.0, 0.0], [1e-6, 1e-6, 0.0], false, 17e20, Rotation::default(), 120e3, k as f64 * gap, p.escape);
                p.bubble(d.trapped(0.0, 0.0), 1e29, 90.0) > 0.0
            }).unwrap_or(99)
        };
        let (fast, slow) = (exposures(11.0), exposures(601.0));
        assert!(fast == 3 && (1.5..4.5).contains(&(slow as f64 / fast as f64)), "{fast} vs {slow} exposures");
    }

    #[test]
    fn dark_field_lights_up_crystals_on_a_dark_background() {
        // Au [001] particle on carbon at 50 kx (continuum level): aperture on 200 (12.3 mrad at 200 kV) blocks the
        // direct beam and passes the particle's diffracted beam.
        let mut sc = presets::carbon_film(10e-9);
        sc.parts.push(tem_specimen::Part { shape: tem_specimen::Shape::Ball([0.0, 0.0, 20e-9], 10e-9), mat: tem_specimen::fcc(79, 0.4078e-9).zone([0.0, 0.0, 1.0]) });
        let shot = |off: f64| {
            let mut s = Sim::new(0.5).add(tem(sc.clone(), 128));
            s.bus.controls.extend([("mag", 5e4), ("obj.ap", 3e-3), ("obj_ap.x", off), ("exposure", 10.0)].map(|(k, v)| (k.to_string(), v)));
            s.step(ctl(&s.bus, "exposure"));
            let p = &s.bus.screens["screen"].px;
            let m = p.iter().map(|&x| x as f64).sum::<f64>() / p.len() as f64;
            (m, s.bus.obs["obs.df"], contrast(&s))
        };
        let ((bf, d0, _), (df, d1, cdf)) = (shot(0.0), shot(12.3e-3));
        assert!(d0 == 0.0 && d1 == 1.0);
        assert!(df < 0.2 * bf && cdf > 0.5, "bf {bf} df {df} contrast {cdf}");
    }

    #[test]
    fn inelastic_scattering_and_the_zero_loss_filter() {
        // 10 nm a-C: t / lambda_in ~ 10 / 161 (Malis). Thick stained section: filtering out the
        // chromatically blurred inelastic electrons raises contrast.
        let s = run(&[], 1);
        assert!((s.bus.obs["obs.t_lambda"] / (10.0 / 161.0) - 1.0).abs() < 0.15, "{}", s.bus.obs["obs.t_lambda"]);
        assert!((s.bus.obs["obs.plasmon_ev"] - 25.0).abs() < 0.5, "carbon plasmon {}", s.bus.obs["obs.plasmon_ev"]);
        let k = |zl: f64| {
            let mut s = Sim::new(0.5).add(tem(presets::neuron(1), 128));
            s.bus.controls.extend([("mag", 2e4), ("filter.zl", zl), ("exposure", 5.0)].map(|(k, v)| (k.to_string(), v)));
            s.step(ctl(&s.bus, "exposure"));
            contrast(&s)
        };
        let (off, on) = (k(0.0), k(1.0));
        assert!(on > off, "filtered {on} vs unfiltered {off}");
    }

    #[test]
    fn kikuchi_bands_are_fixed_to_the_crystal_and_need_thickness() {
        // Si [110] under a flat diffuse background: tilting the crystal by 5 mrad slides its band pattern rigidly by
        // K delta on the detector; the beam does not enter. A 2 nm crystal shows almost nothing of what 150 nm does.
        let lat = match presets::by_name("si-device", 0).unwrap().parts.into_iter().find_map(|p| p.mat.lattice) { Some(l) => l, None => panic!("no crystal") };
        let (n, dk, kv) = (128, 2e8, 200e3);
        let map = |a: f64, t: f64| kikuchi(&[(&lat, t)], Rotation::new([0.0, a]), kv, n, dk, [0, 0], [0.0, 0.0], &vec![1.0; 2 * n], 30);
        let (k0, k1) = (map(0.0, 150e-9), map(5e-3, 150e-9));
        let shift = 5e-3 / wavelength(kv) / dk;
        let corr = |dx: i64, dy: i64| (16..n as i64 - 16).flat_map(|y| (16..n as i64 - 16).map(move |x| (x, y))).map(|(x, y)| (k0[(y * n as i64 + x) as usize] * k1[((y + dy) * n as i64 + x + dx) as usize]) as f64).sum::<f64>();
        let best = (-16..=16).flat_map(|dy| (-16..=16).map(move |dx| (dx, dy))).max_by(|a, b| corr(a.0, a.1).total_cmp(&corr(b.0, b.1))).unwrap();
        let moved = (best.0 as f64).hypot(best.1 as f64);
        assert!((moved - shift).abs() <= 1.5, "bands moved {best:?}, expected {shift:.1} px");
        let peak = |k: &[f32]| k.iter().fold(0f32, |m, v| m.max(v.abs()));
        let (thick, thin) = (peak(&k0), peak(&map(0.0, 2e-9)));
        assert!(thick > 0.05 && thin < 0.05 * thick, "thick {thick}, thin {thin}");
    }

    #[test]
    fn diffraction_pattern_has_a_diffuse_halo() {
        // Amorphous carbon: intensity between the centre and the edge is not zero (diffuse rings + halo).
        let mut s = Sim::new(0.5).add(tem(presets::carbon_film(20e-9), 128));
        s.bus.controls.extend([("mode", 1.0), ("exposure", 1.0), ("saed.r", 250e-9), ("beam_stop", 1.0)].map(|(k, v)| (k.to_string(), v)));
        s.step(ctl(&s.bus, "exposure"));
        let p = &s.bus.screens["screen"].px;
        let ring: f64 = (0..128).map(|i| p[(40 + i % 10) * 128 + 64] as f64).sum::<f64>() / 128.0; // above centre: no stop rod
        assert!(ring > 1.0, "{ring}");
        // The stop is fixed in the detector's frame: at 1 m the projector turns the pattern by 0.5 rad, not the rod
        // (from the right edge along the centre row).
        s.input("cam.l", 1.0);
        s.step(ctl(&s.bus, "exposure"));
        s.step(ctl(&s.bus, "exposure"));
        let p = &s.bus.screens["screen"].px;
        let line = |slope: f64| (80..128).map(|x| p[(64.0 + (x as f64 - 64.0) * slope) as usize * 128 + x] as f64).sum::<f64>() / 48.0;
        assert!(line(0.0) < 0.1 * line(0.55), "rod {:.3} vs where the pattern turned it {:.3}", line(0.0), line(0.55));
    }

    #[test]
    fn multislice_stem_agrees_with_the_incoherent_model_on_gold() {
        // HAADF over 1 nm of a gold particle [110] on carbon: PRISM (STEM.MS) and the incoherent model differ in
        // detail (zone-axis channelling, ~2x here; the coherent probe) but not in kind.
        let shot = |ms: f64| {
            let mut s = Sim::new(0.5).add(tem(presets::au_np(1), 32));
            s.bus.controls.extend([("stem", 1.0), ("stem.ms", ms), ("mag", 6.4e5), ("cond_ap.r", 10e-6), ("exposure", 5.0)].map(|(k, v)| (k.to_string(), v)));
            s.step(5.0);
            s.bus.screens["screen"].px.iter().map(|&v| v as f64).sum::<f64>()
        };
        let (ms, inc) = (shot(1.0), shot(0.0));
        eprintln!("HAADF counts: multislice {ms:.3e}, incoherent {inc:.3e}");
        assert!(ms != inc && (ms / inc).ln().abs() < 3f64.ln(), "{ms} {inc}");
    }

    #[test]
    fn stem_haadf_is_z_contrast_and_probe_size_trades_with_current() {
        // Au particle on carbon: HAADF brighter on Au; a LaB6 probe shrinks as SPOT (C1) cuts the current.
        let shot = |c1: f64| {
            let mut s = Sim::new(0.5).add(tem(presets::au_np(1), 128));
            s.bus.controls.extend([("stem", 1.0), ("mag", 1e5), ("c1", c1), ("cond_ap.r", 10e-6), ("exposure", 5.0)].map(|(k, v)| (k.to_string(), v)));
            s.step(ctl(&s.bus, "exposure"));
            let p = s.bus.screens["screen"].px.clone();
            (p, s.bus.obs["obs.probe"], s.bus.obs["obs.current"])
        };
        let ((p, r1, i1), (_, r2, i2)) = (shot(100.0), shot(400.0));
        let (mx, mean) = (p.iter().cloned().fold(0f32, f32::max), p.iter().sum::<f32>() / p.len() as f32);
        assert!(mx > 3.0 * mean, "Au not brighter: max {mx} mean {mean}");
        assert!(i2 < i1 && r2 < r1, "probe {r1} -> {r2} m at {i1} -> {i2} A");
    }

    #[test]
    fn specimen_exchange_goes_through_the_airlock() {
        // Valves shut for the whole cycle; once the holder is back in, the column pumps down monotonically and
        // the valves open only below the interlock, minutes later.
        let lib = vec![Arc::new(presets::carbon_film(10e-9)), Arc::new(presets::cryo(1))];
        let mut s = Sim::new(0.5).add(Tem::new(Scope::lab6_200kv(), lib, 0, 32, 7));
        s.input("specimen", 1.0);
        let p: Vec<(f64, f64)> = (0..200).map(|_| { s.step(1.0); (s.bus.obs["obs.vacuum"], s.bus.obs["obs.vacuum_ok"]) }).collect();
        let open = p.iter().position(|x| x.1 == 1.0).expect("valves open");
        let peak = (0..open).max_by(|&i, &j| p[i].0.total_cmp(&p[j].0)).unwrap();
        assert!(open as f64 >= 0.98 * EXCHANGE && p[..open].iter().all(|x| x.1 == 0.0), "{open}");
        assert!(p[peak].0 > 100.0 * P_OPEN && p[peak..open].windows(2).all(|w| w[1].0 < w[0].0) && p[open].0 <= P_OPEN);
        assert_eq!(s.bus.obs["obs.specimen"], 1.0);
    }

    #[test]
    fn a_moving_stage_exposes_the_track_the_beam_crosses() {
        // The beam rides along while the stage travels: a point on the track gets j 2r / v (a uniform disk
        // crossing it), a point beside it nothing, whether the move is one long step or many short ones.
        let run = |steps: usize| {
            let mut t = tem(presets::carbon_film(10e-9), 32);
            let mut b = Bus::default();
            b.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
            t.step(0.0, 0.1, &mut b);
            let (r, v) = (b.obs["obs.radius"], t.scope.stage_speed);
            let j = b.obs["obs.current"] / QE / (PI * r * r);
            let from = t.beam_at.unwrap();
            b.controls.insert("stage.x".into(), 40.0 * r);
            let dt = 80.0 * r / v / steps as f64;
            (0..steps).for_each(|i| { t.step(0.1 + i as f64 * dt, dt, &mut b); });
            let to = t.beam_at.unwrap();
            let mid = [(from[0] + to[0]) / 2.0, (from[1] + to[1]) / 2.0];
            (t.dose.at(mid[0], mid[1]) / (j * 2.0 * r / v), t.dose.at(mid[0], mid[1] + 3.0 * r))
        };
        for steps in [1, 8] {
            let (on, off) = run(steps);
            eprintln!("track dose / (j 2r / v): {on:.3} in {steps} step(s); beside the track {off}");
            assert!((on - 1.0).abs() < 0.15 && off == 0.0, "{steps} steps: {on} {off}");
        }
    }

    #[test]
    fn returning_to_a_specimen_preserves_its_dose() {
        let lib = vec![Arc::new(presets::carbon_film(10e-9)), Arc::new(presets::carbon_film(15e-9))];
        let mut s = Sim::new(0.5).add(Tem::new(Scope::lab6_200kv(), lib, 0, 32, 7));
        for &(k, v) in DEFAULTS { s.input(k, v); }
        s.step(0.2);
        let dose = s.bus.obs["obs.dose_max"];
        assert!(dose > 0.0);
        s.input("beam.blank", 1.0);
        s.input("specimen", 1.0);
        s.step(EXCHANGE + 0.1);
        assert_eq!(s.bus.obs["obs.dose_max"], 0.0);
        s.input("specimen", 0.0);
        s.step(EXCHANGE + 0.1);
        assert!((s.bus.obs["obs.dose_max"] / dose - 1.0).abs() < 1e-12);
    }

    #[test]
    fn thon_ring_matches_analytic_zero() {
        // Noise-free phase-contrast image of a-C; first PSD minimum vs 1/sqrt(lambda |C1|) (Cs=0).
        let (n, v, c1) = (512usize, 200e3, -300e-9);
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
        let mut rad = vec![(0.0, 0); n / 2];
        for (j, p) in i.iter().enumerate() {
            let r = (g.freq(j % n).hypot(g.freq(j / n)) / g.dk()).round() as usize;
            if r < n / 2 {
                rad[r].0 += p.norm_sqr() as f64;
                rad[r].1 += 1;
            }
        }
        let k1 = 1.0 / (wavelength(v) * c1.abs()).sqrt() / g.dk();
        let (a, b) = ((0.7 * k1) as usize, (1.3 * k1) as usize);
        let rmin = (a..b).min_by(|&x, &y| (rad[x].0 / rad[x].1 as f64).total_cmp(&(rad[y].0 / rad[y].1 as f64))).unwrap();
        assert!((rmin as f64 / k1 - 1.0).abs() < 0.03, "{rmin} vs {k1}");
    }
}
