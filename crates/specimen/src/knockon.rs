//! Knock-on displacement by beam electrons. Physics in, consequences out: Mott scattering (McKinley-Feshbach)
//! off a nucleus that is itself moving (zero-point and thermal vibration; Meyer et al. 2012, Susi et al. 2016),
//! the recoil's final kinetic energy against a threshold that depends on where the recoil points (`Barrier`).
//!
//! Carbon in sp2 sheets (graphene, nanotube walls) has a DFT/MD threshold map:
//! - out of a free face: 21.14 eV along the normal (fit to 12C/13C graphene data, Susi et al. 2016), rising by
//!   0.6 eV at 30 deg (DFT/MD map, Chirita et al. 2022),
//! - towards the sheet's own plane it climbs steeply, to ~43 eV between bonds and ~780 eV into a bond (DFT/MD
//!   map quoted by Skowron et al., Chem. Soc. Rev. 2015),
//! - into a neighbouring sheet 0.34 nm away (inner MWCNT walls, interlayer side) +19 eV (classical MD of
//!   few-layer graphene, 45 vs 24 eV; Wang et al. 2020),
//! - lowered by curvature, 7 eV (0.41 nm / d)^2 (DFTB, Krasheninnikov et al. 2005), and by 7.6 eV next to a
//!   vacancy (13.5 eV for an atom with two bonds left; same work).
//!
//! Any other atom leaves when its recoil has more than its surface barrier Es and heads out of the exit face:
//! Es = 6.9 eV for S in MoS2 (DFT; Komsa et al. 2012) gives ~10^2 b at 200 kV as measured (Parkin et al. 2016),
//! the sublimation energy of carbon (7.4 eV) the 80 b of amorphous carbon at 200 kV (Egerton et al. 2010); a
//! planar barrier (only the normal energy counts) would give 3x less. Knock-on recoils go forward, so an atom with
//! another just ahead of it is shielded until that one has gone: a film is eaten from its exit face.
//! Electronic excitation: if the same electron leaves the sample excited, the bond is weaker (MoS2: 1.5 eV instead of
//! 6.9; Kretschmer et al. 2020), a channel with probability proportional to the inelastic cross section. It keeps
//! sulfur sputtering at several barns below 80 kV, where the ground state alone gives almost none.
//! Thermal motion: a Debye solid at the specimen temperature (graphene: DFT phonons, Susi et al. 2016).
//! Beyond this, nothing is assumed: which atoms go, and at which voltage, follows from the collisions.
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    f64::consts::PI,
    sync::{Arc, Mutex, OnceLock},
};
use rayon::prelude::*;
use twin_core::Rng;

const MC2: f64 = 510_998.95;
/// Atomic mass unit (eV), Boltzmann constant (eV/K), speed of light.
const U: f64 = 931.494_102e6;
const KB: f64 = 8.617_333e-5;
const C: f64 = 299_792_458.0;
/// Collision radius (m) of a recoil's path through its neighbours.
const BLOCK: f64 = 1.2e-10;
/// Free-face threshold along the normal (eV).
pub const ED_NORMAL: f64 = 21.14;
/// Threshold drop next to a vacancy (eV).
pub const ED_VACANCY: f64 = 21.14 - 13.5;
/// Extra threshold towards a neighbouring sheet (eV).
const ED_BLOCKED: f64 = 19.0;
/// Mean-square velocities (m^2/s^2): out of plane (Susi et al. 2016, room temperature, zero point included);
/// in plane, the stiffer in-plane phonons give about twice that (estimate from the graphene phonon DOS).
const V2_Z: f64 = 3.17e5;
const V2_XY: f64 = 6.2e5;

/// Standard atomic weights (u) by Z.
pub const MASS: [f64; 93] = [0.0, 1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180, 22.990,
    24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.948, 39.098, 40.078, 44.956, 47.867, 50.942, 51.996, 54.938, 55.845,
    58.933, 58.693, 63.546, 65.38, 69.723, 72.630, 74.922, 78.971, 79.904, 83.798, 85.468, 87.62, 88.906, 91.224, 92.906,
    95.95, 98.0, 101.07, 102.91, 106.42, 107.87, 112.41, 114.82, 118.71, 121.76, 127.60, 126.90, 131.29, 132.91, 137.33,
    138.91, 140.12, 140.91, 144.24, 145.0, 150.36, 151.96, 157.25, 158.93, 162.50, 164.93, 167.26, 168.93, 173.05,
    174.97, 178.49, 180.95, 183.84, 186.21, 190.23, 192.22, 195.08, 196.97, 200.59, 204.38, 207.2, 208.98, 209.0, 210.0,
    222.0, 223.0, 226.0, 227.0, 232.04, 231.04, 238.03];

/// How a recoil escapes its site.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Barrier {
    /// Carbon in an sp2 sheet: the threshold map above.
    Sp2,
    /// Surface barrier Es (eV) for any recoil heading out of the free face.
    Surface(f64),
}

/// A knock-on target: element, mass (u), mean-square velocity per axis (m^2/s^2; sheet frame, z out of the
/// free face), barrier, and the excited channel [barrier eV, probability at 80 kV].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Species {
    pub z: u8,
    pub mass: f64,
    pub v2: [f64; 3],
    pub barrier: Barrier,
    pub excited: Option<[f64; 2]>,
}

impl Species {
    /// 12C in graphene or a nanotube wall at room temperature.
    pub const SP2: Species = Species { z: 6, mass: 12.0, v2: [V2_XY, V2_XY, V2_Z], barrier: Barrier::Sp2, excited: None };

    /// Element `z` behind a surface barrier `es` (eV), vibrating as a Debye solid (`debye` K) at `t` K.
    pub fn surface(z: u8, es: f64, debye: f64, t: f64) -> Self {
        // Half the vibrational energy kinetic, a third of that per axis.
        let mass = MASS[z as usize];
        Species { z, mass, v2: [vibration(debye, t) / (3.0 * mass * U) * C * C; 3], barrier: Barrier::Surface(es), excited: None }
    }

    /// sp2 carbon at temperature `t`: the room-temperature velocities scaled as a Debye solid (1000 K, which gives
    /// V2_Z at 293 K with zero point).
    pub fn sp2(t: f64) -> Self {
        let k = vibration(1000.0, t) / vibration(1000.0, 293.0);
        Species { v2: Self::SP2.v2.map(|v| v * k), ..Self::SP2 }
    }

    fn mc2(&self) -> f64 {
        self.mass * U
    }

    /// Maximum energy (eV) a beam electron of `kv` volts gives this nucleus at rest.
    pub fn tmax(&self, kv: f64) -> f64 {
        2.0 * kv * (kv + 2.0 * MC2) / self.mc2()
    }

    /// Threshold (eV) for a recoil with unit direction `r` in the sheet frame.
    fn threshold(&self, r: [f64; 3], out_free: bool, in_free: bool) -> f64 {
        match self.barrier {
            Barrier::Sp2 => threshold(r, out_free, in_free),
            Barrier::Surface(es) => if r[2] > 0.0 && out_free { es } else { f64::INFINITY },
        }
    }
}

/// Threshold (eV) for a recoil with unit direction `r` in the sheet frame (z: outward normal, bonds at 0, 120,
/// 240 deg in xy), before curvature and vacancy shifts.
pub fn threshold(r: [f64; 3], out_free: bool, in_free: bool) -> f64 {
    let psi = r[2].abs().clamp(0.0, 1.0).acos().to_degrees();
    let az = r[1].atan2(r[0]).to_degrees().rem_euclid(120.0);
    let delta = az.min(120.0 - az).to_radians();
    let e = if psi <= 30.0 {
        ED_NORMAL + 0.6 * (psi / 30.0).powi(2)
    } else {
        let e60 = ED_NORMAL + 0.6;
        let plane = (43.0 / (1.5 * delta).sin().powi(2).max(1e-9)).min(780.0);
        e60 + (plane - e60) * ((psi - 30.0) / 60.0).powi(3)
    };
    e + if (r[2] >= 0.0 && !out_free) || (r[2] < 0.0 && !in_free) { ED_BLOCKED } else { 0.0 }
}

/// Maximum energy (eV) a beam electron of `kv` volts gives a resting 12C nucleus.
pub fn tmax(kv: f64) -> f64 {
    Species::SP2.tmax(kv)
}

/// One site class's cross sections (m^2) at shifts 0..=SHIFTS eV below the threshold map: [all, outward].
const SHIFTS: usize = 16;
const COS: usize = 33;
const DELTA: usize = 7;

/// Displacement cross sections of one species at one voltage for every site class: beam . outward normal
/// (-1..1), the beam's in-plane azimuth from the nearest bond (0..60 deg; sp2 only), which faces are free, and
/// the threshold shift.
pub struct Table {
    s: Vec<[[f32; SHIFTS + 1]; 2]>,
    nd: usize,
}

/// An atom as the beam sees it.
#[derive(Clone, Copy, Debug)]
pub struct Site {
    /// Beam direction . outward normal.
    pub cos: f64,
    /// Azimuth of the beam's in-plane component from the atom's nearest bond, 0..pi/3.
    pub delta: f64,
    pub out_free: bool,
    pub in_free: bool,
    /// Threshold drop (eV): curvature, vacancy neighbours.
    pub shift: f64,
}

impl Site {
    /// A planar-barrier atom facing the beam (its free direction is the beam's).
    pub const FREE: Site = Site { cos: 1.0, delta: 0.0, out_free: true, in_free: true, shift: 0.0 };
}

impl Table {
    fn idx(&self, c: usize, d: usize, f: usize) -> usize {
        (f * self.nd + d) * COS + c
    }
    /// Cross sections (m^2): displacement, and the outward (sputtering) part of it.
    pub fn sigma(&self, s: Site) -> (f64, f64) {
        let fc = (s.cos.clamp(-1.0, 1.0) + 1.0) / 2.0 * (COS - 1) as f64;
        let fs = s.shift.clamp(0.0, SHIFTS as f64);
        let f = s.out_free as usize + if self.nd > 1 { 2 * s.in_free as usize } else { 0 };
        let (c0, s0) = ((fc as usize).min(COS - 2), (fs as usize).min(SHIFTS - 1));
        let (wc, ws) = (fc - c0 as f64, fs - s0 as f64);
        let fd = s.delta.clamp(0.0, PI / 3.0) / (PI / 3.0) * (self.nd - 1) as f64;
        let d0 = (fd as usize).min(self.nd.saturating_sub(2));
        let wd = fd - d0 as f64;
        let mut out = [0.0; 2];
        for (dc, a) in [(0, 1.0 - wc), (1, wc)] {
            for (dd, b) in [(0, 1.0 - wd), (1, wd)] {
                if b == 0.0 {
                    continue;
                }
                let e = &self.s[self.idx(c0 + dc, d0 + dd, f)];
                for k in 0..2 {
                    out[k] += a * b * ((1.0 - ws) * e[k][s0] as f64 + ws * e[k][s0 + 1] as f64);
                }
            }
        }
        (out[0], out[1])
    }

    /// Monte Carlo over electron scattering (importance-sampled Rutherford, Mott-corrected) and the atom's
    /// velocity; one set of collisions serves every site class (common random numbers keep the table smooth).
    pub fn new(kv: f64, sp: Species, n: usize) -> Self {
        let e = kv;
        let (gamma, pe, m) = (1.0 + e / MC2, (e * (e + 2.0 * MC2)).sqrt(), sp.mc2());
        let b2 = 1.0 - 1.0 / (gamma * gamma);
        let (z, a0, er) = (sp.z as f64, 0.529_177_21e-10, 13.605_693);
        let k = 4.0 * PI * a0 * a0 * z * z * (er / MC2).powi(2) * (1.0 - b2) / (b2 * b2);
        let alpha = z / 137.036;
        // Collisions too soft to reach any tabulated threshold are not sampled.
        let floor = match sp.barrier { Barrier::Sp2 => 3.0, Barrier::Surface(es) => 0.5 * (0.2 * es).max(es - SHIFTS as f64) }.min(sp.excited.map_or(f64::MAX, |x| 0.5 * x[0]));
        let u0 = (floor / sp.tmax(kv)).min(0.5);
        let mut r = Rng::hash(0x6b6e_6f63 ^ sp.z as u64, kv as i64, 1);
        // (u, cos phi, sin phi, v) per collision, weight K f(u) / u^2 / q / n. Near threshold only near-head-on
        // collisions displace, and only with the atom already moving along the recoil; Rutherford's 1/u^2 and the
        // thermal Gaussian alone draw those rarely. So half the draws are uniform over the hardest (u >= um) with the
        // velocity along the normal shifted by one sigma, q the mixture's density.
        let um = u0.max(0.8);
        let sz = sp.v2[2].sqrt() / C;
        let q = |u: f64, vz: f64| 0.5 * u0 / ((1.0 - u0) * u * u) + if u >= um { 0.5 / (1.0 - um) * (vz / sz - 0.5).exp() } else { 0.0 };
        let col: Vec<(f64, f64, f64, [f64; 3], f64)> = (0..n)
            .map(|i| {
                let (x, hard) = (r.f64(), i % 2 == 1);
                let u = if hard { um + x * (1.0 - um) } else { u0 / (1.0 - x * (1.0 - u0)) };
                let phi = 2.0 * PI * r.f64();
                let mut v = sp.v2.map(|s| s.sqrt() * r.normal() / C);
                v[2] += if hard { sz } else { 0.0 };
                let f = 1.0 - b2 * u + PI * alpha * b2.sqrt() * (u.sqrt() - u);
                (u, phi.cos(), phi.sin(), v, k * f / (u * u) / q(u, v[2]) / n as f64)
            })
            .collect();
        let (nd, nf) = if sp.barrier == Barrier::Sp2 { (DELTA, 4) } else { (1, 2) };
        // Excited channel: its probability follows the inelastic cross section (any element's: only the ratio counts).
        let chi = sp.excited.map_or(0.0, |x| x[1] * crate::sigma_in(6, kv) / crate::sigma_in(6, 80e3));
        let exc = Species { barrier: Barrier::Surface(sp.excited.map_or(0.0, |x| x[0])), ..sp };
        let s = (0..nf * nd * COS)
            .into_par_iter()
            .map(|i| {
                let (c, d, f) = (i % COS, i / COS % nd, i / (COS * nd));
                let (out_free, in_free) = (f & 1 == 1, f & 2 == 2);
                let ct = -1.0 + 2.0 * c as f64 / (COS - 1) as f64;
                let st = (1.0 - ct * ct).max(0.0).sqrt();
                let dl = d as f64 * PI / 3.0 / (DELTA - 1) as f64;
                let b = [st * dl.cos(), st * dl.sin(), ct];
                let e1 = norm(cross(if b[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] }, b));
                let e2 = cross(b, e1);
                let mut acc = [[0f64; SHIFTS + 2]; 2];
                for &(u, cp, sp_, v, w) in &col {
                    let (sh, ch) = ((u * (1.0 - u)).sqrt() * 2.0, 1.0 - 2.0 * u);
                    // q = pe (b - e'), e' = cos(th) b + sin(th) (cos phi e1 + sin phi e2); nucleus momentum M v (eV/c).
                    let p: [f64; 3] = std::array::from_fn(|j| pe * (b[j] * (1.0 - ch) - sh * (cp * e1[j] + sp_ * e2[j])) + m * v[j]);
                    let pp = dot(p, p);
                    let t = pp / (2.0 * m);
                    let rd = p.map(|x| x / pp.sqrt());
                    if chi > 0.0 && exc.threshold(rd, out_free, in_free) < t {
                        acc[0][0] += chi * w;
                        acc[1][0] += chi * w;
                    }
                    let margin = sp.threshold(rd, out_free, in_free) - t;
                    if margin > SHIFTS as f64 {
                        continue;
                    }
                    let bin = margin.max(0.0).ceil() as usize;
                    acc[0][bin] += w;
                    if rd[2] >= 0.0 && out_free {
                        acc[1][bin] += w;
                    }
                }
                let mut e = [[0f32; SHIFTS + 1]; 2];
                for k in 0..2 {
                    let mut sum = 0.0;
                    for j in 0..=SHIFTS {
                        sum += acc[k][j];
                        e[k][j] = sum as f32;
                    }
                }
                e
            })
            .collect();
        Self { s, nd }
    }
}

/// An atom the beam may knock out (`sp` None: it stays), with a stable random key.
#[derive(Clone, Copy)]
pub struct Target {
    pub p: [f64; 3],
    pub sp: Option<Species>,
    pub site: Site,
    pub key: u64,
}

/// Which targets an exposure has knocked out. Each atom's loss is an exponential draw against its accumulated
/// hazard (cross section x fluence, summed over voltages), the exposure taken as one sweep in fluence fraction.
/// Bonded atoms are neighbours: losing one lowers the threshold by `vacancy` eV. A surface-barrier atom leaves only
/// with a clear path: no atom within `BLOCK` of its forward ray along `beam` (knock-on recoils go forward), all the
/// way out, so atoms leave from the exit face, layer by layer (in amorphous carbon the clear-path depth is ~2.6 A).
/// In MoS2 the entrance-side S has its exit-side partner straight ahead and three Mo 1.8 A off its path.
pub fn removed(t: &[Target], vacancy: f64, beam: [f64; 3], fluence: &dyn Fn(f64, f64) -> Vec<(f64, f64)>) -> Vec<bool> {
    // An atom can go only if its draw is below its hazard with a vacancy beside it (the larger: a lower threshold).
    // Usually no atom's is: then nothing else (neighbours, shielding) needs working out.
    let cell = |p: [f64; 3]| [(p[0] / 1e-9).floor() as i64, (p[1] / 1e-9).floor() as i64];
    let (c0, c1) = t.iter().fold(([i64::MAX; 2], [i64::MIN; 2]), |(l, h), a| { let c = cell(a.p); ([l[0].min(c[0]), l[1].min(c[1])], [h[0].max(c[0]), h[1].max(c[1])]) });
    let (w, h) = ((c1[0] - c0[0] + 1).max(0) as usize, (c1[1] - c0[1] + 1).max(0) as usize);
    let at = |p: [f64; 3]| { let c = cell(p); (c[1] - c0[1]) as usize * w + (c[0] - c0[0]) as usize };
    let flu: Vec<Vec<(f64, f64)>> = (0..w * h).map(|k| fluence((c0[0] + (k % w) as i64) as f64 * 1e-9 + 0.5e-9, (c0[1] + (k / w) as i64) as f64 * 1e-9 + 0.5e-9).into_iter().filter(|q| q.1 > 0.0).collect()).collect();
    let mut sps: Vec<Species> = vec![];
    t.iter().filter_map(|a| a.sp).for_each(|sp| if !sps.contains(&sp) { sps.push(sp) });
    let mut kvs: Vec<f64> = flu.iter().flatten().map(|q| (q.0 / 1e3).round() * 1e3).collect();
    kvs.sort_by(f64::total_cmp);
    kvs.dedup();
    let tabs: Vec<((u32, u8), Arc<Table>)> = sps.iter().flat_map(|&sp| kvs.iter().map(move |&kv| (((kv / 1e3) as u32, sp.z), table(kv, sp)))).collect();
    let worst = |a: &Target| a.sp.map_or(0.0, |sp| {
        let site = Site { shift: a.site.shift + vacancy, ..a.site };
        flu[at(a.p)].iter().map(|&(kv, phi)| phi * tabs.iter().find(|x| x.0 == ((kv / 1e3).round() as u32, sp.z)).map_or(0.0, |x| x.1.sigma(site).0)).sum::<f64>()
    });
    let cand: Vec<usize> = (0..t.len()).into_par_iter().filter(|&i| -Rng::hash(t[i].key, 7, 11).f64().max(1e-300).ln() < worst(&t[i])).collect();
    let mut gone = vec![false; t.len()];
    if cand.is_empty() {
        return gone;
    }
    // Only atoms within a bond's reach of a candidate and ahead of it (towards the exit, where it must get out)
    // take part: a 0.2 nm grid holds, per column, the depth from which atoms count. A tilted beam keeps them all.
    const R: f64 = 0.6e-9;
    let g = |x: f64| (x / 0.2e-9).floor() as i64;
    let (g0, gw, gh) = ([g(c0[0] as f64 * 1e-9), g(c0[1] as f64 * 1e-9)], 5 * w + 1, 5 * h + 1);
    let mut from = vec![f64::INFINITY; gw * gh];
    for &i in &cand {
        let p = t[i].p;
        for dy in -3..=3 {
            for dx in -3..=3 {
                let (x, y) = (g(p[0]) + dx - g0[0], g(p[1]) + dy - g0[1]);
                if (0..gw as i64).contains(&x) && (0..gh as i64).contains(&y) {
                    let f = &mut from[y as usize * gw + x as usize];
                    *f = f.min(p[2] - R);
                }
            }
        }
    }
    let local: Vec<usize> = if beam[0].hypot(beam[1]) > 1e-3 || beam[2] < 0.0 { (0..t.len()).collect() } else {
        (0..t.len()).filter(|&i| { let p = t[i].p; p[2] >= from[(g(p[1]) - g0[1]) as usize * gw + (g(p[0]) - g0[0]) as usize] }).collect()
    };
    let sub: Vec<Target> = local.iter().map(|&i| t[i]).collect();
    for (k, g) in sweep(&sub, vacancy, beam, fluence).into_iter().enumerate() {
        gone[local[k]] = g;
    }
    gone
}

/// The exact event-driven sweep of `removed` over a set of targets.
fn sweep(t: &[Target], vacancy: f64, beam: [f64; 3], fluence: &dyn Fn(f64, f64) -> Vec<(f64, f64)>) -> Vec<bool> {
    let mut gone = vec![false; t.len()];
    let mut cells: HashMap<(i64, i64), Vec<(f64, f64)>> = HashMap::new();
    let mut tabs: HashMap<(u32, u8), Arc<Table>> = HashMap::new();
    // Hazard per unit sweep, as found and next to a vacancy.
    let haz: Vec<[f64; 2]> = t.iter().map(|a| {
        let Some(sp) = a.sp else { return [0.0; 2] };
        let f = cells.entry(((a.p[0] / 1e-9).floor() as i64, (a.p[1] / 1e-9).floor() as i64)).or_insert_with(|| fluence(a.p[0], a.p[1]));
        let mut h = [0.0; 2];
        for &(kv, phi) in f.iter().filter(|q| q.1 > 0.0) {
            let tb = tabs.entry(((kv / 1e3).round() as u32, sp.z)).or_insert_with(|| table(kv, sp));
            h[0] += tb.sigma(a.site).0 * phi;
            h[1] += tb.sigma(Site { shift: a.site.shift + vacancy, ..a.site }).0 * phi;
        }
        h
    }).collect();
    if haz.iter().all(|h| h[1] <= 0.0) {
        return gone;
    }
    // Only an atom whose draw is below its largest hazard can go this sweep; nothing else needs neighbours.
    let draw: Vec<f64> = t.iter().map(|a| -Rng::hash(a.key, 7, 11).f64().max(1e-300).ln()).collect();
    let cand: Vec<bool> = (0..t.len()).map(|i| draw[i] < haz[i][0].max(haz[i][1])).collect();
    if !cand.contains(&true) {
        return gone;
    }
    // Neighbours within a bond (1.2 x the median nearest-neighbour distance), and who shields whom.
    let bond = 1.2 * nearest(t);
    let reach = 3.0 * bond;
    let cell = |p: [f64; 3]| p.map(|x| (x / reach).floor() as i64);
    let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
    for (i, a) in t.iter().enumerate() {
        grid.entry(cell(a.p)).or_default().push(i as u32);
    }
    let mut nb = vec![vec![]; t.len()];
    for (i, a) in t.iter().enumerate().filter(|(i, _)| cand[*i]) {
        let c = cell(a.p);
        for d in 0..27 {
            for &j in grid.get(&[c[0] + d % 3 - 1, c[1] + d / 3 % 3 - 1, c[2] + d / 9 - 1]).into_iter().flatten() {
                let r = [0, 1, 2].map(|q| t[j as usize].p[q] - a.p[q]);
                if j as usize != i && dot(r, r) < bond * bond && cand[j as usize] {
                    nb[i].push(j);
                }
            }
        }
    }
    // A surface-barrier atom leaves only along a clear path: no atom left within a collision radius of its
    // forward ray, all the way out (marching the cells the ray crosses).
    let (lo, hi) = t.iter().fold((f64::MAX, f64::MIN), |(l, h), a| (l.min(dot(a.p, beam)), h.max(dot(a.p, beam))));
    let ahead = |i: usize, j: usize| {
        let r = [0, 1, 2].map(|q| t[j].p[q] - t[i].p[q]);
        let along = dot(r, beam);
        along > 0.0 && dot(r, r) - along * along < BLOCK * BLOCK
    };
    // Atoms in the cells along the ray from atom i, forwards (+1) or backwards (-1), through the whole set.
    let ray = |i: usize, way: f64| {
        let (mut seen, mut out, mut s) = (std::collections::HashSet::new(), vec![], 0.0);
        while (lo - reach..=hi + reach).contains(&(dot(t[i].p, beam) + way * s)) {
            let c = cell(std::array::from_fn(|q| t[i].p[q] + way * beam[q] * s));
            for d in 0..27 {
                let k = [c[0] + d % 3 - 1, c[1] + d / 3 % 3 - 1, c[2] + d / 9 - 1];
                if seen.insert(k) {
                    out.extend(grid.get(&k).into_iter().flatten().map(|&j| j as usize));
                }
            }
            s += reach;
        }
        out
    };
    let clear = |i: usize, gone: &[bool]| !ray(i, 1.0).into_iter().any(|j| !gone[j] && ahead(i, j));
    let surface = |i: usize| matches!(t[i].sp.map(|s| s.barrier), Some(Barrier::Surface(_)));
    let mut blocked: Vec<bool> = (0..t.len()).map(|i| cand[i] && surface(i) && !clear(i, &gone)).collect();
    // Event-driven sweep: each atom accumulates hazard at its current rate; a neighbour's loss changes the rate.
    let (mut acc, mut at, mut vac) = (vec![0.0; t.len()], vec![0.0; t.len()], vec![false; t.len()]);
    let now = |i: usize, vac: &[bool], blocked: &[bool]| if blocked[i] { 0.0 } else { haz[i][vac[i] as usize] };
    let mut due: Vec<f64> = (0..t.len()).map(|i| draw[i] / now(i, &vac, &blocked)).collect();
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = due.iter().enumerate().filter(|(_, v)| **v <= 1.0).map(|(i, v)| Reverse((v.to_bits(), i))).collect();
    while let Some(Reverse((bits, i))) = heap.pop() {
        let s = f64::from_bits(bits);
        if gone[i] || s != due[i] {
            continue;
        }
        gone[i] = true;
        // Neighbours lose a bond; atoms whose path it blocked may now see a way out.
        let behind: Vec<usize> = ray(i, -1.0).into_iter().filter(|&j| blocked[j] && !gone[j] && ahead(j, i)).collect();
        for j in nb[i].iter().map(|&j| j as usize).chain(behind) {
            if gone[j] {
                continue;
            }
            acc[j] += now(j, &vac, &blocked) * (s - at[j]);
            at[j] = s;
            if nb[i].contains(&(j as u32)) {
                vac[j] = true;
            }
            if blocked[j] {
                blocked[j] = !clear(j, &gone);
            }
            let r = now(j, &vac, &blocked);
            due[j] = if r > 0.0 { s + (draw[j] - acc[j]) / r } else { f64::INFINITY };
            if due[j] <= 1.0 {
                heap.push(Reverse((due[j].to_bits(), j)));
            }
        }
    }
    gone
}

/// Median nearest-neighbour distance (m) of up to 2000 of the atoms.
fn nearest(t: &[Target]) -> f64 {
    let (lo, hi) = t.iter().fold(([f64::MAX; 3], [f64::MIN; 3]), |(l, h), a| ([0, 1, 2].map(|d| l[d].min(a.p[d])), [0, 1, 2].map(|d| h[d].max(a.p[d]))));
    let c = 1.5 * ([0, 1, 2].map(|d| (hi[d] - lo[d]).max(3e-10)).iter().product::<f64>() / t.len() as f64).cbrt();
    let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    for (i, a) in t.iter().enumerate() {
        grid.entry(a.p.map(|x| (x / c).floor() as i64)).or_default().push(i);
    }
    let mut d: Vec<f64> = (0..t.len()).step_by(t.len().div_ceil(2000).max(1)).filter_map(|i| {
        let k = t[i].p.map(|x| (x / c).floor() as i64);
        (0..27).flat_map(|q| grid.get(&[k[0] + q % 3 - 1, k[1] + q / 3 % 3 - 1, k[2] + q / 9 - 1]).into_iter().flatten())
            .filter(|&&j| j != i).map(|&j| dot([0, 1, 2].map(|d| t[j].p[d] - t[i].p[d]), [0, 1, 2].map(|d| t[j].p[d] - t[i].p[d]))).reduce(f64::min)
    }).collect();
    d.sort_by(f64::total_cmp);
    d.get(d.len() / 2).map_or(1.5e-10, |v| v.sqrt())
}

/// What a material says about knock-on, e.g. `knock_on = { barrier = [[16, 6.9]], debye = 600 }`; `excited`:
/// [Z, barrier eV, probability at 80 kV] of the excited channel.
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// Surface barrier Es (eV) by element; unlisted elements stay.
    #[serde(default)]
    pub barrier: Vec<(u8, f64)>,
    /// Debye temperature (K) of the atoms' vibrations.
    #[serde(default = "debye")]
    pub debye: f64,
    /// Threshold drop next to a vacancy (eV).
    #[serde(default)]
    pub vacancy: f64,
    /// Carbon in sp2 sheets (graphene): the threshold map above, with its vacancy drop.
    #[serde(default)]
    pub sp2: bool,
    #[serde(default)]
    pub excited: Vec<(u8, f64, f64)>,
}

fn debye() -> f64 {
    400.0
}

/// Vibrational energy per atom (eV) of a Debye solid: 9 kT (T/D)^3 int_0^{D/T} x^3 / (e^x - 1) dx + 9/8 k D.
fn vibration(debye: f64, t: f64) -> f64 {
    let x = debye / t.max(1.0);
    let int = (0..256).map(|i| (i as f64 + 0.5) * x / 256.0).map(|u| u.powi(3) / u.exp_m1()).sum::<f64>() * x / 256.0;
    9.0 * KB * t * int / x.powi(3) + 9.0 / 8.0 * KB * debye
}

impl Params {
    /// Calibrated materials: "graphene", "mos2" (S, and Mo at 20 eV, DFT; Komsa et al. 2012), "a-c".
    pub fn preset(name: &str) -> Option<Self> {
        let c = crate::calibrated;
        let p = Params { barrier: vec![], debye: 600.0, vacancy: 0.0, sp2: false, excited: vec![] };
        Some(match name {
            "graphene" => Params { sp2: true, ..p },
            "mos2" => Params { barrier: vec![(16, c("mos2", "td")), (42, 20.0)], excited: vec![(16, c("mos2", "td_exc"), c("mos2", "chi"))], ..p },
            "a-c" => Params { barrier: vec![(6, c("a-c", "es"))], ..p },
            _ => return None,
        })
    }

    pub fn species(&self, z: u8, t: f64) -> Option<Species> {
        if self.sp2 && z == 6 {
            return Some(Species::sp2(t));
        }
        let excited = self.excited.iter().find(|x| x.0 == z).map(|x| [x.1, x.2]);
        self.barrier.iter().find(|b| b.0 == z).map(|&(z, es)| Species { excited, ..Species::surface(z, es, self.debye, t) })
    }
    pub fn vacancy(&self) -> f64 {
        if self.sp2 { ED_VACANCY } else { self.vacancy }
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: [f64; 3]) -> [f64; 3] {
    let l = dot(a, a).sqrt();
    a.map(|x| x / l)
}

/// Table for a species at a voltage (1 kV bins), computed once.
pub fn table(kv: f64, sp: Species) -> Arc<Table> {
    type Key = (u32, u8, [u64; 4]);
    static T: OnceLock<Mutex<HashMap<Key, Arc<Table>>>> = OnceLock::new();
    let es = match sp.barrier { Barrier::Sp2 => -1.0, Barrier::Surface(e) => e };
    let x = sp.excited.unwrap_or_default();
    let key: Key = ((kv / 1e3).round().max(1.0) as u32, sp.z, [sp.v2[0], sp.v2[2], es, x[0] + 1e3 * x[1]].map(f64::to_bits));
    if let Some(t) = T.get_or_init(Default::default).lock().unwrap().get(&key) {
        return t.clone();
    }
    let t = Arc::new(Table::new(key.0 as f64 * 1e3, sp, 60_000));
    T.get().unwrap().lock().unwrap().insert(key, t.clone());
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    const BARN: f64 = 1e-28;
    fn graphene(kv: f64, n: usize) -> f64 {
        Table::new(kv, Species::SP2, n).sigma(Site { cos: 1.0, delta: 0.3, out_free: true, in_free: true, shift: 0.0 }).0 / BARN
    }

    #[test]
    fn graphene_matches_measured_knock_on_cross_sections() {
        // Susi et al. 2016, 12C graphene: 10.9 (+9.5/-4.8) mb at 90 kV, 56.6 (+24/-17) at 95, 328 (+119/-87) at 100;
        // none at 80 kV ("80 keV imaging of defect free graphene is easily possible", Meyer et al. 2012).
        let s: Vec<f64> = [80e3, 90e3, 95e3, 100e3].iter().map(|&kv| graphene(kv, 400_000)).collect();
        eprintln!("graphene: {s:?} b");
        assert!(s[0] < 1e-4);
        for (got, (lo, hi)) in s[1..].iter().zip([(6e-3, 20e-3), (40e-3, 81e-3), (241e-3, 447e-3)]) {
            assert!((lo / 1.5..hi * 1.5).contains(got), "{got} b, measured {lo}..{hi}");
        }
        // The tables the simulation uses (60k collisions) carry the rarest case, 90 kV, to the same value.
        assert!((graphene(90e3, 60_000) / s[1] - 1.0).abs() < 0.15, "{} vs {}", graphene(90e3, 60_000), s[1]);
    }

    #[test]
    fn graphene_knock_on_follows_the_holder_temperature() {
        // Below threshold the cross section is the thermal tail: colder holders spare graphene at 95 kV.
        let s = |t: f64| Table::new(95e3, Species::sp2(t), 60_000).sigma(Site { cos: 1.0, delta: 0.3, out_free: true, in_free: true, shift: 0.0 }).0;
        let (cold, room, hot) = (s(100.0), s(293.0), s(800.0));
        assert!(cold < 0.8 * room && hot > 1.5 * room, "{cold:e} {room:e} {hot:e}");
        assert!((Species::sp2(293.0).v2[2] / V2_Z - 1.0).abs() < 1e-12);
    }

    /// McKinley-Feshbach total cross section (m^2) for a resting 12C and an isotropic threshold `td` (eV).
    fn mckinley_feshbach(kv: f64, td: f64) -> f64 {
        let (g, x) = (1.0 + kv / MC2, tmax(kv) / td);
        let b2 = 1.0 - 1.0 / (g * g);
        let k = 4.0 * PI * 0.529_177_21e-10f64.powi(2) * 36.0 * (13.605_693 / MC2).powi(2) * (1.0 - b2) / (b2 * b2);
        let a = 6.0 / 137.036 * b2.sqrt();
        k * (x - 1.0 - b2 * x.ln() + PI * a * (2.0 * x.sqrt() - x.ln() - 2.0)).max(0.0)
    }

    #[test]
    fn far_above_threshold_a_normal_site_is_mckinley_feshbach() {
        // At 300 kV vibrations hardly matter. Head-on, a recoil at angle t from the normal gets T = Tmax cos^2 t, so
        // along each azimuth the site acts as an isotropic threshold where T meets the map; the Monte Carlo must
        // equal McKinley-Feshbach averaged over those azimuths.
        let tm = tmax(300e3);
        assert!((tm - 71.0).abs() < 0.5);
        let exact = (0..360).map(|a| {
            let az = (a as f64 + 0.5).to_radians();
            let gap = |t: f64| tm * t.cos().powi(2) - threshold([t.sin() * az.cos(), t.sin() * az.sin(), t.cos()], true, true);
            let (mut lo, mut hi) = (0.0, PI / 2.0);
            for _ in 0..60 {
                let m = (lo + hi) / 2.0;
                if gap(m) > 0.0 { lo = m } else { hi = m }
            }
            mckinley_feshbach(300e3, tm * lo.cos().powi(2))
        }).sum::<f64>() / 360.0;
        let s = Table::new(300e3, Species::SP2, 400_000).sigma(Site { cos: 1.0, delta: 0.3, out_free: true, in_free: true, shift: 0.0 }).0;
        eprintln!("300 kV normal site {:.2} b, static quadrature {:.2} b, isotropic 21.14 eV {:.2} b", s / BARN, exact / BARN, mckinley_feshbach(300e3, ED_NORMAL) / BARN);
        assert!((s / exact - 1.0).abs() < 0.04);
    }
}

#[cfg(test)]
mod report {
    use super::*;
    #[test]
    #[ignore]
    fn sites_by_voltage() {
        for kv in [80e3, 100e3, 120e3, 150e3, 200e3, 300e3, 400e3] {
            let t = Table::new(kv, Species::SP2, 200_000);
            let s = |cos: f64, delta: f64, o: bool, i: bool, shift: f64| t.sigma(Site { cos, delta, out_free: o, in_free: i, shift }).0 / 1e-28;
            eprintln!("{:>4} kV Tmax {:5.1} | SW top/bottom {:6.3} side(bond) {:6.3} side(between) {:6.3} | SW d=0.8 top {:6.3} | MW outer top {:6.3} side {:6.3} | MW inner top {:6.3} | vacancy nb top {:6.3}",
                kv / 1e3, tmax(kv), s(1.0, 0.0, true, true, 0.0), s(0.0, 0.0, true, true, 0.0), s(0.0, PI / 3.0, true, true, 0.0),
                s(1.0, 0.0, true, true, 7.0 * (0.41f64 / 0.8).powi(2)), s(1.0, 0.0, true, false, 0.0), s(0.0, PI / 6.0, true, false, 0.0), s(1.0, 0.0, false, false, 0.0), s(1.0, 0.0, true, true, ED_VACANCY));
        }
    }
}

