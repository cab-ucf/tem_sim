//! Specimen as LOD terrain. A scene is shapes x materials, rendered on demand into a
//! projected-potential slice stack for the current field of view:
//! coarse windows get continuum mean inner potential, fine windows get atoms (lattice or
//! tile-seeded amorphous) with Lobato scattering factors, so LOD switches keep the mean potential.
//! Alongside, projected number density per species: the tem crate turns it into scattering
//! outside the simulated band / objective aperture (mass-thickness), mass loss and contamination.
pub mod cnt;
pub mod knockon;
pub mod magnet;
pub mod radiolysis;
pub mod presets;
pub mod sample;
mod geometry;
pub use geometry::Rotation;

use rayon::prelude::*;
use std::{f64::consts::{PI, TAU}, sync::{Arc, OnceLock}};
use tem_optics::{C32, C64, CL, Fft2, Grid, H, ME, QE, key, memo, sigma, wavelength};
use twin_core::Rng;

/// Pixel size below which atomistic materials render as atoms.
pub const ATOMIC_DX: f64 = 0.25e-9;
/// Debye-Waller B (m^2), room temperature, all species.
pub const DW_B: f64 = 0.5e-20;
/// Thermal displacement per axis for DW_B, sqrt(B / 8 pi^2) (m).
pub const U_RMS: f64 = 7.96e-12;
/// rms width of the high-angle (absorptive) scattering around each nucleus.
pub const ABS_R: f64 = 0.03e-9;
/// Simulated band: everything beyond (2/3) k_max is removed (antialiasing) and counted as scattered out.
pub const BAND: f64 = 2.0 / 3.0;
/// Raised-cosine edge of the band (fraction of it): a sharp cut rings, and the ringing of every atom near a window's
/// edge (and its periodic images) reaches the whole window.
/// 15 % of it: the potential through two windows 4 nm apart then agrees to 1e-4 where they overlap (1.4 % sharp).
pub fn taper(f: f64) -> f64 {
    const W: f64 = 0.15;
    if f <= 1.0 - W { 1.0 } else if f >= 1.0 { 0.0 } else { 0.5 * (1.0 + (PI * (f - 1.0 + W) / W).cos()) }
}

fn lobato(z: u8) -> &'static [f64; 10] {
    static T: OnceLock<Vec<[f64; 10]>> = OnceLock::new();
    let t = T.get_or_init(|| {
        include_str!("lobato.txt").lines().filter(|l| !l.starts_with('#')).map(|l| {
            let v: Vec<f64> = l.split_whitespace().skip(1).map(|x| x.parse().unwrap()).collect();
            std::array::from_fn(|i| v[i])
        }).collect()
    });
    &t[(z.clamp(1, 103) - 1) as usize]
}

/// Electron scattering factor (m, non-relativistic) at spatial frequency k (1/m); Lobato & Van Dyck 2014.
pub fn fe(z: u8, k: f64) -> f64 {
    let (p, g2) = (lobato(z), (k * 1e-10).powi(2));
    1e-10 * (0..5).map(|i| p[i] * (2.0 + p[5 + i] * g2) / (1.0 + p[5 + i] * g2).powi(2)).sum::<f64>()
}

/// Volume integral of one atom's potential (V m^3) = h^2 / (2 pi m0 e) fe(0).
pub fn vint(z: u8) -> f64 {
    H * H / (TAU_ME_QE) * fe(z, 0.0)
}
const TAU_ME_QE: f64 = 2.0 * PI * ME * QE;

/// Cross-section (m^2) beyond semi-angle `th` at `kv` volts for a differential one `f(k)` (m^2, non-relativistic)
/// at spatial frequency k = theta / lambda.
fn beyond(th: f64, kv: f64, f: impl Fn(f64) -> f64) -> f64 {
    let (l, g) = (wavelength(kv), 1.0 + QE * kv / (ME * CL * CL));
    let (a, b) = ((th / l).max(1e5).ln(), 1e14f64.ln());
    let n = 400;
    let h = (b - a) / n as f64;
    let s: f64 = (0..=n).map(|i| {
        let k = (a + i as f64 * h).exp();
        (if i == 0 || i == n { 0.5 } else { 1.0 }) * f(k) * k * k
    }).sum();
    2.0 * PI * (l * g).powi(2) * s * h
}

/// Elastic cross-section (m^2) for scattering beyond semi-angle `th` at `kv` volts (independent atom).
pub fn sigma_out(z: u8, th: f64, kv: f64) -> f64 {
    beyond(th, kv, |k| fe(z, k).powi(2))
}

/// Inelastic cross-section (m^2) beyond `th` from the atom's electrons: Z / (2 pi^2 a0 q^2)^2 scaled by the incoherent
/// scattering function S = Z - fx^2 / Z (independent electrons; fx from fe by Mott-Bethe, an upper bound within
/// ~15 %), q^2 = k^2 + (theta_E / lambda)^2, theta_E = J / (gamma m v^2), J = 13.5 Z eV. At ADF angles it adds ~1/Z to the elastic
/// signal (B 30 %, O 18 % at 58-200 mrad, 60 kV), which brings the light atoms' Z exponent from 2.09 to 1.89.
pub fn sigma_ee(z: u8, th: f64, kv: f64) -> f64 {
    const A0: f64 = 5.29177e-11;
    let (zf, e) = (z as f64, QE * kv / (ME * CL * CL));
    let ke = 13.5 * zf / (kv * (2.0 + e) / (1.0 + e)) / wavelength(kv);
    beyond(th, kv, |k| {
        let fx = zf - 2.0 * PI * PI * A0 * k * k * fe(z, k);
        (zf - fx * fx / zf) / (2.0 * PI * PI * A0 * (k * k + ke * ke)).powi(2)
    })
}

/// Thermal diffuse cross-section per atom beyond angle `th` (m^2): |f(k)|^2 (1 - exp(-B k^2 / 2)), the intensity
/// Posterior median of a damage parameter, from NumPyro fits to published measurements
/// (`scripts/calibrate_damage.py` writes `calibrated.toml`).
pub fn calibrated(table: &str, key: &str) -> f64 {
    static CAL: std::sync::OnceLock<toml::Table> = std::sync::OnceLock::new();
    let cal = CAL.get_or_init(|| include_str!("calibrated.toml").parse().expect("calibrated.toml"));
    cal[table][key][0].as_float().unwrap_or_else(|| panic!("calibrated {table}.{key}"))
}

/// Inelastic (mostly plasmon) cross-section per atom: Malis et al. give a 161 nm mean free path for carbon
/// (1e29 m^-3) at 200 kV, 10 mrad; per atom it scales ~ sqrt(Z / 6) (ice ~ 260 nm, Au ~ 75 nm), with voltage
/// as the Malis formula. Its 100 / 300 kV ratio is 1.64; radiation damage per electron was measured at 1.57 +- 0.03
/// (Peet et al. 2019), 2.3 sigma below (the ladder's radiolysis miss).
pub fn sigma_in(z: u8, kv: f64) -> f64 {
    let malis = |v: f64| {
        let e = v / 1e3;
        (1.0 + e / 1022.0) / (1.0 + e / 511.0).powi(2) * e / (2.0 * 10.0 * e / 14.5).ln()
    };
    6.2e-23 * (z as f64 / 6.0).sqrt() * malis(200e3) / malis(kv)
}

/// the Debye-Waller factor takes out of the Bragg beams.
pub fn sigma_tds(z: u8, th: f64, kv: f64) -> f64 {
    beyond(th, kv, |k| fe(z, k).powi(2) * (1.0 - (-DW_B * k * k / 2.0).exp()))
}

/// Crystal: cell rows a1, a2, a3 (m), fractional basis; `zone` [uvw] is placed along the beam.
#[derive(Clone, Debug)]
pub struct Lattice {
    pub cell: [[f64; 3]; 3],
    pub basis: Vec<(u8, [f64; 3])>,
    pub zone: [f64; 3],
}

#[derive(Clone, Debug)]
pub struct Material {
    /// (Z, number density m^-3).
    pub species: Vec<(u8, f64)>,
    pub lattice: Option<Lattice>,
    /// false: always continuum (stain, unresolved biology).
    pub atomistic: bool,
    /// Amorphous short-range order as diffuse peaks of the structure factor, S(q) = 1 + sum a exp(-(q - q0)^2 / 2 w^2)
    /// over [q0 (1/m, q = 2 pi / d), a, w]. Atoms stay tile-seeded; their density spectrum is filtered by sqrt(S),
    /// so the potential has the power spectrum N |f|^2 S(q) that sets diffraction rings and the Thon envelope.
    pub peaks: Vec<[f64; 3]>,
    /// A nanotube: walls rendered as rolled graphene, atom by atom, damaged by knock-on.
    pub tube: Option<Arc<cnt::Tube>>,
    /// Knock-on: which atoms the beam can knock out, and how (`knockon::Params`).
    pub ko: Option<Arc<knockon::Params>>,
    /// Ionization damage (`radiolysis::Params`).
    pub radiolysis: Option<Arc<radiolysis::Params>>,
    /// Magnetization (`magnet::Magnet`).
    pub magnet: Option<Arc<magnet::Magnet>>,
    /// Seeds amorphous atoms in place of the part's index (0: the index), for parts generated where the view looks.
    pub seed: u64,
}

/// Evaporated amorphous carbon: diffuse rings at d = 2.13 and 1.23 A (the graphitic (10), (11) spacings);
/// first and second neighbours 1.45 and 2.49 A. Heights are approximate.
pub const AMORPHOUS_CARBON: [[f64; 3]; 2] = [[2.95e10, 0.6, 0.4e10], [5.1e10, 0.3, 0.5e10]];
/// Vitreous (low-density amorphous) ice: first sharp diffraction peak at Q = 1.7 /A, the 3.7 A ring of cryo-EM
/// power spectra. Heights are approximate.
pub const VITREOUS_ICE: [[f64; 3]; 2] = [[1.7e10, 1.0, 0.15e10], [3.0e10, 0.2, 0.35e10]];

impl Material {
    pub fn amorphous(species: &[(u8, f64)]) -> Self {
        Self { species: species.to_vec(), lattice: None, atomistic: true, peaks: vec![], tube: None, ko: None, radiolysis: None, magnet: None, seed: 0 }
    }
    pub fn continuum(species: &[(u8, f64)]) -> Self {
        Self { atomistic: false, ..Self::amorphous(species) }
    }
    pub fn crystal(cell: [[f64; 3]; 3], basis: Vec<(u8, [f64; 3])>) -> Self {
        let vol = dot(cell[0], cross(cell[1], cell[2])).abs();
        let mut sp: Vec<(u8, f64)> = vec![];
        for &(z, _) in &basis {
            match sp.iter_mut().find(|s| s.0 == z) {
                Some(s) => s.1 += 1.0 / vol,
                None => sp.push((z, 1.0 / vol)),
            }
        }
        Self { species: sp, lattice: Some(Lattice { cell, basis, zone: [0.0, 0.0, 1.0] }), atomistic: true, peaks: vec![], tube: None, ko: None, radiolysis: None, magnet: None, seed: 0 }
    }
    pub fn zone(mut self, z: [f64; 3]) -> Self {
        if let Some(l) = &mut self.lattice {
            l.zone = z;
        }
        self
    }
    pub fn structure(mut self, peaks: &[[f64; 3]]) -> Self {
        self.peaks = peaks.to_vec();
        self
    }
    /// Mean inner potential (V).
    pub fn mip(&self) -> f64 {
        self.species.iter().map(|&(z, n)| n * vint(z)).sum()
    }
}

pub fn cubic(a: f64) -> [[f64; 3]; 3] {
    [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]
}
const FCC: [[f64; 3]; 4] = [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]];
fn fcc_plus(z: u8, o: [f64; 3]) -> impl Iterator<Item = (u8, [f64; 3])> {
    FCC.into_iter().map(move |p| (z, [p[0] + o[0], p[1] + o[1], p[2] + o[2]]))
}
pub fn fcc(z: u8, a: f64) -> Material {
    Material::crystal(cubic(a), fcc_plus(z, [0.0; 3]).collect())
}
/// Diamond when z1 == z2.
pub fn zincblende(z1: u8, z2: u8, a: f64) -> Material {
    Material::crystal(cubic(a), fcc_plus(z1, [0.0; 3]).chain(fcc_plus(z2, [0.25; 3])).collect())
}
pub fn rocksalt(z1: u8, z2: u8, a: f64) -> Material {
    Material::crystal(cubic(a), fcc_plus(z1, [0.0; 3]).chain(fcc_plus(z2, [0.5, 0.0, 0.0])).collect())
}

#[derive(Clone, Debug)]
pub enum Shape {
    Box([f64; 3], [f64; 3]),
    Ball([f64; 3], f64),
    /// Spherical shell: center, radius, wall thickness.
    Shell([f64; 3], f64, f64),
    /// Cylindrical shell along z: center, radius, wall, z range. wall >= 2r gives a rod.
    Tube([f64; 2], f64, f64, [f64; 2]),
    /// A physical section cut from a larger object.
    ClipZ(Box<Shape>, [f64; 2]),
    /// The part of a shape on the side of a plane (point, normal) that the normal points to.
    Half(Box<Shape>, [f64; 3], [f64; 3]),
    /// Cylindrical shell along any axis: end points, inner and outer radius (inner 0: solid rod), normals of the
    /// end planes (along the axis: square ends; tilted: mitred, so a bent chain of rods joins seamlessly).
    Rod([f64; 3], [f64; 3], f64, f64, [[f64; 3]; 2]),
    /// A film with round holes (radius, pitch) on a square lattice through the origin: holey carbon.
    Holey(Box<Shape>, f64, f64),
}

/// Inside one of the holes of a holey film.
fn in_hole(x: f64, y: f64, r: f64, pitch: f64) -> bool {
    let (u, v) = (x - (x / pitch).round() * pitch, y - (y / pitch).round() * pitch);
    u * u + v * v < r * r
}

impl Shape {
    /// A rod with square ends.
    pub fn rod(a: [f64; 3], b: [f64; 3], ri: f64, ro: f64) -> Self {
        let u = norm([0, 1, 2].map(|k| b[k] - a[k]));
        Shape::Rod(a, b, ri, ro, [u, u])
    }
    /// Cosine of a rod's steeper end plane to its axis.
    fn miter(a: [f64; 3], b: [f64; 3], n: [[f64; 3]; 2]) -> f64 {
        let u = norm([0, 1, 2].map(|k| b[k] - a[k]));
        n.iter().map(|&n| dot(n, u)).fold(1.0, f64::min)
    }
    /// The ball a shape is, or was cut from: centre and radius.
    pub fn ball(&self) -> Option<([f64; 3], f64)> {
        match self {
            Shape::Ball(c, r) => Some((*c, *r)),
            Shape::Half(s, ..) => s.ball(),
            _ => None,
        }
    }
    pub fn inside(&self, p: [f64; 3]) -> bool {
        let d = |c: [f64; 3]| ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt();
        match *self {
            Shape::Box(lo, hi) => (0..3).all(|i| p[i] >= lo[i] && p[i] < hi[i]),
            Shape::Ball(c, r) => d(c) < r,
            Shape::Shell(c, r, w) => (d(c) - r).abs() < w / 2.0,
            Shape::Tube(c, r, w, z) => p[2] >= z[0] && p[2] < z[1] && ((p[0] - c[0]).hypot(p[1] - c[1]) - r).abs() < w / 2.0,
            Shape::ClipZ(ref shape, z) => p[2] >= z[0] && p[2] < z[1] && shape.inside(p),
            Shape::Half(ref shape, c, n) => dot([0, 1, 2].map(|k| p[k] - c[k]), n) >= 0.0 && shape.inside(p),
            Shape::Holey(ref shape, r, pitch) => shape.inside(p) && !in_hole(p[0], p[1], r, pitch),
            Shape::Rod(a, b, ri, ro, [na, nb]) => {
                let u = norm([0, 1, 2].map(|k| b[k] - a[k]));
                let (q, qb) = ([0, 1, 2].map(|k| p[k] - a[k]), [0, 1, 2].map(|k| p[k] - b[k]));
                let r = (dot(q, q) - dot(q, u).powi(2)).max(0.0).sqrt();
                dot(q, na) >= 0.0 && dot(qb, nb) < 0.0 && r >= ri && r < ro
            }
        }
    }
    pub fn bbox(&self) -> ([f64; 3], [f64; 3]) {
        let cube = |c: [f64; 3], e: f64| (c.map(|x| x - e), c.map(|x| x + e));
        match *self {
            Shape::Box(lo, hi) => (lo, hi),
            Shape::Ball(c, r) => cube(c, r),
            Shape::Shell(c, r, w) => cube(c, r + w / 2.0),
            Shape::Tube(c, r, w, z) => {
                let e = r + w / 2.0;
                ([c[0] - e, c[1] - e, z[0]], [c[0] + e, c[1] + e, z[1]])
            }
            Shape::ClipZ(ref shape, z) => {
                let (mut lo, mut hi) = shape.bbox();
                lo[2] = lo[2].max(z[0]);
                hi[2] = hi[2].min(z[1]);
                (lo, hi)
            }
            Shape::Rod(a, b, _, ro, n) => {
                let e = ro / Shape::miter(a, b, n);
                ([0, 1, 2].map(|k| a[k].min(b[k]) - e), [0, 1, 2].map(|k| a[k].max(b[k]) + e))
            }
            Shape::Holey(ref shape, ..) | Shape::Half(ref shape, ..) => shape.bbox(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Part {
    pub shape: Shape,
    pub mat: Material,
}

/// A specimen. Beam damage is the materials' own (`knockon`, `radiolysis`).
#[derive(Clone, Debug)]
pub struct Scene {
    pub name: String,
    pub parts: Vec<Part>,
    /// Hydrocarbon contamination growth without the cold trap (m per e m^-2).
    pub contam: f64,
    /// Nanotube fields, generated where the view looks.
    pub fields: Vec<Arc<cnt::Field>>,
    /// Specimen (holder) temperature, K.
    pub temperature: f64,
    /// A frozen-phonon configuration: atoms displaced by their thermal vibration (rms sqrt(B / 8 pi^2) per axis)
    /// in place of the Debye-Waller-smeared potential, so thermal diffuse scattering comes out of the multislice.
    pub phonon: Option<u64>,
    /// Most atoms one part may put in a view before it is rendered as continuum instead: all of them, unless a
    /// real-time frontend sets a limit (a bake costs about a microsecond an atom).
    pub atoms_max: f64,
}

impl Scene {
    /// The first radiation-sensitive material.
    pub fn radiolysis(&self) -> Option<&radiolysis::Params> {
        self.parts.iter().find_map(|p| p.mat.radiolysis.as_deref())
    }
}

impl Default for Scene {
    fn default() -> Self {
        Self { name: String::new(), parts: vec![], contam: 0.0, fields: vec![], temperature: 293.0, phonon: None, atoms_max: f64::INFINITY }
    }
}

/// Electrons the specimen has received, for knock-on: the beam direction in the specimen frame and the fluence
/// (e m^-2) per accelerating voltage (V) at a specimen-plane point.
pub struct Exposure {
    /// Distinguishes exposures (the bake it was taken for).
    pub id: u64,
    pub beam: [f64; 3],
    /// Specimen temperature (K).
    pub temperature: f64,
    /// The most H2 the specimen has held at a point, as 300 kV e m^-2 (`radiolysis`).
    pub trapped: Box<dyn Fn(f64, f64) -> f64 + Send + Sync>,
    pub fluence: Box<dyn Fn(f64, f64) -> Vec<(f64, f64)> + Send + Sync>,
}

/// Field of view: world position of pixel (0,0) corner plus grid.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub x0: f64,
    pub y0: f64,
    pub g: Grid,
}

/// Projected density of one species (m^-2); `atoms`: rendered as explicit atoms (in-band scattering simulated).
#[derive(Clone)]
pub struct Rho {
    pub z: u8,
    pub atoms: bool,
    /// From a crystal rendered as continuum: its elastic scattering is coherent (Bragg, handled by the column
    /// solver), so only the thermal diffuse part attenuates.
    pub crystal: bool,
    pub map: Vec<f32>,
}

/// Projected potential (V m) per slice plus projected densities. Crystals rendered as continuum also leave
/// a column map (thickest crystal part per pixel, `u32::MAX` = none, and its thickness) for diffraction contrast.
pub struct Slices {
    pub g: Grid,
    pub dz: f64,
    pub z0: f64,
    pub v: Vec<Vec<f32>>,
    pub rho: Vec<Rho>,
    pub xid: Vec<u32>,
    pub xt: Vec<f32>,
}

impl Slices {
    pub fn thickness(&self) -> f64 {
        self.dz * self.v.len() as f64
    }
    fn rho(&mut self, z: u8, atoms: bool, crystal: bool) -> &mut Vec<f32> {
        let n2 = self.g.n * self.g.n;
        let i = self.rho.iter().position(|r| r.z == z && r.atoms == atoms && r.crystal == crystal).unwrap_or_else(|| {
            self.rho.push(Rho { z, atoms, crystal, map: vec![0.0; n2] });
            self.rho.len() - 1
        });
        &mut self.rho[i].map
    }
}

impl Scene {
    pub fn zrange(&self) -> (f64, f64) {
        let z = self.parts.iter().map(|p| p.shape.bbox()).fold((f64::MAX, f64::MIN), |(a, b), (lo, hi)| (a.min(lo[2]), b.max(hi[2])));
        self.fields.iter().map(|f| f.zrange()).fold(z, |(a, b), (lo, hi)| (a.min(lo), b.max(hi)))
    }

    /// Parts that can meet this viewing prism: the scene's own (indices unchanged), then field tubes nearby.
    pub fn parts_in(&self, w: &Window, rotation: Rotation) -> std::borrow::Cow<'_, [Part]> {
        if self.fields.is_empty() {
            return std::borrow::Cow::Borrowed(&self.parts);
        }
        let span = w.g.n as f64 * w.g.dx;
        let (z0, z1) = self.zrange();
        let corners: Vec<[f64; 3]> = (0..8).map(|k| rotation.inverse([w.x0 + span * (k & 1) as f64, w.y0 + span * (k >> 1 & 1) as f64, if k >> 2 & 1 == 0 { z0 } else { z1 }])).collect();
        let lo = [0, 1].map(|d| corners.iter().map(|c| c[d]).fold(f64::MAX, f64::min));
        let hi = [0, 1].map(|d| corners.iter().map(|c| c[d]).fold(f64::MIN, f64::max));
        let mut parts = self.parts.clone();
        for f in &self.fields {
            parts.extend(f.parts_in(lo, hi));
        }
        std::borrow::Cow::Owned(parts)
    }

    /// What the beam has taken from the atoms in a window's prism (all depths): a signature of the atoms knock-on has
    /// removed (atoms only ever go, so their count is the set). None where damage is continuous (radiolysis).
    pub fn damage(&self, w: &Window, rotation: Rotation, ex: Option<&Exposure>) -> Option<u64> {
        let parts = self.parts_in(w, rotation);
        if parts.iter().any(|p| p.mat.radiolysis.is_some()) {
            return None;
        }
        Some(parts.iter().enumerate().filter(|(_, p)| p.mat.atomistic && (p.mat.ko.is_some() || p.mat.tube.is_some())).filter_map(|(id, p)| {
            let (lo, hi) = rotation.bounds(p.shape.bbox().0, p.shape.bbox().1, w)?;
            let (a, b) = part_box(p, rotation, lo, hi);
            Some((id as u64) << 40 ^ atoms_of(p, id as u64, a, b, ex, &[]).len() as u64)
        }).fold(0xcbf2_9ce4_8422_2325, |h, x| (h ^ x).wrapping_mul(0x100_0000_01b3)))
    }

    /// Crystals a beam through lab point (x, y) crosses, with its path length through each (m).
    pub fn crystals_at(&self, x: f64, y: f64, rotation: Rotation) -> Vec<(&Lattice, f64)> {
        let (o, d) = (rotation.inverse([x, y, 0.0]), rotation.inverse([0.0, 0.0, 1.0]));
        self.parts.iter().filter_map(|p| Some((p.mat.lattice.as_ref()?, p.shape.ray(o, d).iter().map(|r| r.1 - r.0).sum::<f64>()))).filter(|c| c.1 > 0.0).collect()
    }

    /// Nanotubes in a specimen-plane rectangle (m): the ground truth a field holds there.
    pub fn tubes_in(&self, lo: [f64; 2], hi: [f64; 2]) -> Vec<Arc<cnt::Tube>> {
        self.fields.iter().flat_map(|f| f.tubes_in(lo, hi)).collect()
    }

    /// Lab-depth span of the specimen intersecting this viewing prism.
    pub fn depth(&self,w:&Window,rotation:Rotation)->f64 {
        let (a,b)=self.parts_in(w,rotation).iter().filter_map(|p| { let (a,b)=p.shape.bbox(); rotation.bounds(a,b,w) })
            .fold((f64::INFINITY,f64::NEG_INFINITY),|(a,b),(lo,hi)|(a.min(lo[2]),b.max(hi[2])));
        (b-a).max(0.0)
    }

    pub fn render(&self, w: &Window, dz: f64, fft: &Fft2) -> Slices {
        self.render_rotated(w,dz,Rotation::default(),fft,None)
    }

    /// `ex`: the electrons received so far, for knock-on damage (None: pristine).
    pub fn render_rotated(&self,w:&Window,dz:f64,rotation:Rotation,fft:&Fft2,ex:Option<&Exposure>)->Slices {
        let (_,ns)=self.slice_span(w,dz,rotation);
        self.render_chunk(w,dz,rotation,fft,(0,ns),w.g.dx,ex)
    }

    /// First slice plane and slice count for this window (planes anchored to the scene, so panning cannot move
    /// atoms between slices).
    pub fn slice_span(&self,w:&Window,dz:f64,rotation:Rotation)->(f64,usize) {
        let (z0,z1)=self.parts_in(w,rotation).iter().filter_map(|p| { let (lo,hi)=p.shape.bbox(); rotation.bounds(lo,hi,w) })
            .fold((f64::INFINITY,f64::NEG_INFINITY),|(a,b),(lo,hi)|(a.min(lo[2]),b.max(hi[2])));
        let (z0,z1)=if z0.is_finite() { (z0,z1) } else { (0.0,dz) };
        let base=self.zrange().0;
        let z0=base+((z0-base)/dz).floor()*dz;
        (z0,((z1-z0)/dz).ceil().max(1.0) as usize)
    }

    /// Slices `k0..k1` of the window only (memory for a chunk, not the whole depth). Number-density and
    /// crystal-thickness maps are whole-depth projections: they are filled with the first chunk (k0 = 0) for
    /// continuum parts and accumulate over chunks for atoms (each atom is splatted once).
    /// `lod_dx`: the view's pixel size, which decides atoms vs continuum (an oversampled grid must not change it).
    pub fn render_chunk(&self,w:&Window,dz:f64,rotation:Rotation,fft:&Fft2,span:(usize,usize),lod_dx:f64,ex:Option<&Exposure>)->Slices {
        self.render_on(w,dz,rotation,fft,span,lod_dx,ex,None)
    }

    /// Slices `k0..k1` rendered and `wave` carried through them (`render_chunk`, then `propagate`). On the GPU the
    /// atoms' potentials are made there too, and `v` keeps only the continuum.
    #[allow(clippy::too_many_arguments)]
    pub fn advance(&self,wave:&mut Wave,w:&Window,dz:f64,rotation:Rotation,fft:&Fft2,(k0,k1):(usize,usize),lod_dx:f64,ex:Option<&Exposure>,kv:f64,tilt:[f64;2])->Slices {
        let last=k1==self.slice_span(w,dz,rotation).1;
        match wave {
            Wave::Cpu(psi) => { let s=self.render_on(w,dz,rotation,fft,(k0,k1),lod_dx,ex,None); propagate_cpu(&mut [psi],&s,kv,tilt,fft,last); s }
            Wave::Gpu(g) => {
                let s=self.render_on(w,dz,rotation,fft,(k0,k1),lod_dx,ex,Some(g));
                let f=filters(w.g,kv,tilt,dz);
                g.propagate(k1-k0,sigma(kv) as f32,(f.band.0,&f.band.1),(f.prop.0,&f.prop.1),(f.half.0,&f.half.1),last);
                s
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_on(&self,w:&Window,dz:f64,rotation:Rotation,fft:&Fft2,(k0,k1):(usize,usize),lod_dx:f64,ex:Option<&Exposure>,gpu:Option<&mut tem_gpu::Multislice>)->Slices {
        let fine=lod_dx<=ATOMIC_DX; let n=w.g.n;
        let parts=self.parts_in(w,rotation);
        let bounds:Vec<_>=parts.iter().map(|p| { let (lo,hi)=p.shape.bbox(); rotation.bounds(lo,hi,w) }).collect();
        let as_atoms=|p:&Part,b:&Option<([f64;3],[f64;3])>| fine && p.mat.atomistic && (p.mat.tube.is_some() || b.is_some_and(|(lo,hi)| {
            let (a,b)=part_box(p,rotation,lo,hi);
            (0..3).map(|d| (b[d]-a[d]).max(0.0)).product::<f64>()*p.mat.species.iter().map(|s| s.1).sum::<f64>()<=self.atoms_max
        }));
        let (zs,total)=self.slice_span(w,dz,rotation);
        let ns=k1-k0;
        let z0=zs+k0 as f64*dz;
        let mut s=Slices { g:w.g,dz,z0,v:vec![vec![0.0;n*n];ns],rho:vec![],xid:vec![u32::MAX;n*n],xt:vec![0.0;n*n] };
        // Radiolysis bubbles in view (a margin for tilt): voids in every part they sit in.
        let pad=0.1*n as f64*w.g.dx;
        let (vl,vh)=([w.x0-pad,w.y0-pad,f64::MIN],[w.x0+n as f64*w.g.dx+pad,w.y0+n as f64*w.g.dx+pad,f64::MAX]);
        let voids:Vec<([f64;3],f64)>=ex.map_or(vec![],|e| parts.iter().enumerate().flat_map(|(id,p)| radiolysis::bubbles(p,id as u64,vl,vh,e,if fine { 0.0 } else { w.g.dx })).collect());
        // This chunk's slab (lab z): atoms are generated and binned for it alone, so a deep bake costs O(atoms),
        // not O(chunks x atoms). A layer on a slice plane belongs to the slice it starts, whatever the rounding:
        // binning carries a tolerance, and the slab reaches past both planes by it, so neighbours both generate
        // such a layer and exactly one keeps it.
        const EPS:f64=1e-6;
        let slab=[if k0==0 { f64::NEG_INFINITY } else { z0-EPS*dz }, if k1==total { f64::INFINITY } else { zs+(k1 as f64+EPS)*dz }];
        let mut atoms=vec![];
        for (id,p) in parts.iter().enumerate() {
            let Some((lo,hi))=bounds[id] else { continue; };
            if as_atoms(p,&bounds[id]) {
                let (lo,hi)=([lo[0],lo[1],lo[2].max(slab[0])],[hi[0],hi[1],hi[2].min(slab[1])]);
                if lo[2]>hi[2] { continue; }
                let (a,b)=part_box(p,rotation,lo,hi);
                let tag=if p.mat.lattice.is_none() && !p.mat.peaks.is_empty() { id as u32+1 } else { 0 };
                atoms.par_extend(atoms_of(p,id as u64,a,b,ex,&voids).par_iter().filter_map(|&(z,q)| {
                    let q=match self.phonon {
                        Some(c) => { let mut r=Rng::hash(c^(z as u64)<<56,(q[0]/1e-13) as i64^(q[2]/1e-13) as i64,(q[1]/1e-13) as i64); q.map(|x| x+U_RMS*r.normal()) }
                        None => q,
                    };
                    let q=rotation.apply(q);
                    let k=(((q[2]-zs)/dz+EPS).floor().max(0.0) as usize).min(total-1);
                    (q[0]>=w.x0 && q[0]<w.x0+n as f64*w.g.dx && q[1]>=w.y0 && q[1]<w.y0+n as f64*w.g.dx && (k0..k1).contains(&k)).then_some((k-k0,z,tag,q))
                }));
            } else {
                // Radiolysis: what the part keeps of each element.
                let keep=ex.zip(p.mat.radiolysis.as_ref()).map(|(e,r)| move |x:f64,y:f64| { let f=(e.fluence)(x,y); p.mat.species.iter().map(|&(z,_)| r.kept(z,&f,e.temperature)).collect::<Vec<f64>>() });
                fill(p,id,w,rotation,&mut s,lo,hi,k0==0,keep.as_ref().map(|k| k as &(dyn Fn(f64,f64)->Vec<f64>+Sync)));
            }
        }
        for &(c,r) in &voids {
            let held:Vec<(u8,f64)>=parts.iter().zip(&bounds).filter(|(q,b)| !as_atoms(q,b) && q.shape.inside(c)).map(|q| q.0).flat_map(|q| q.mat.species.iter().map(|&(z,n)|(z,-n))).collect();
            let void=Part { shape:Shape::Ball(c,r), mat:Material::continuum(&held) };
            let (bl,bh)=void.shape.bbox();
            if let Some((lo,hi))=rotation.bounds(bl,bh,w) { fill(&void,parts.len(),w,rotation,&mut s,lo,hi,k0==0,None); }
        }
        if !atoms.is_empty() || gpu.is_some() { splat(&mut atoms,&parts,w,&mut s,fft,if self.phonon.is_some() { 0.0 } else { DW_B },gpu); }
        if k0==0 && k1==total { smooth(&mut s.rho,w.g,fft); }
        s
    }
}

/// The part-frame box (clipped to the part) holding a lab box.
fn part_box(p:&Part,rotation:Rotation,lo:[f64;3],hi:[f64;3])->([f64;3],[f64;3]) {
    let (mut a,mut b)=([f64::INFINITY;3],[f64::NEG_INFINITY;3]);
    for k in 0..8 {
        let q=rotation.inverse([0,1,2].map(|d|if k>>d&1==0 {lo[d]} else {hi[d]}));
        for d in 0..3 { a[d]=a[d].min(q[d]); b[d]=b[d].max(q[d]); }
    }
    let (pl,ph)=p.shape.bbox();
    for d in 0..3 { a[d]=a[d].max(pl[d]); b[d]=b[d].min(ph[d]); }
    (a,b)
}

/// Exact solid/ray intersections: potential and number-density maps use the same path lengths. `keep`: share of
/// each species left at a specimen-plane point (radiolysis).
#[allow(clippy::too_many_arguments)]
fn fill(p:&Part,id:usize,w:&Window,rotation:Rotation,s:&mut Slices,lo:[f64;3],hi:[f64;3],maps:bool,keep:Option<&(dyn Fn(f64,f64)->Vec<f64>+Sync)>) {
    let (n,dx,dz,z0)=(w.g.n,w.g.dx,s.dz,s.z0);
    let direction=rotation.inverse([0.0,0.0,1.0]);
    let px=|x:f64,o:f64|(((x-o)/dx).floor().max(0.0) as usize).min(n);
    let (i0,i1,j0,j1)=(px(lo[0],w.x0),(px(hi[0],w.x0)+1).min(n),px(lo[1],w.y0),(px(hi[1],w.y0)+1).min(n));
    // Rods: only the pixels along their projected footprint, sampled finely enough that a wall thinner than a
    // pixel keeps its mass (k x k rays per pixel, each weighted 1/k^2; a hollow tube's walls, not its width).
    let (cand,k):(Vec<usize>,usize)=match p.shape {
        Shape::Rod(a,b,ri,ro,ends) => {
            let (pa,pb)=(rotation.apply(a),rotation.apply(b));
            let (sx,sy)=(pb[0]-pa[0],pb[1]-pa[1]); let l=sx.hypot(sy); let (wd,we)=(ro+dx,ro/Shape::miter(a,b,ends)+dx);
            let k=if ro-ri<dx { ((3.0*dx/(ro-ri)).ceil() as usize).min(16) } else { 1 };
            if l<1e-12 { ((j0..j1).flat_map(|j|(i0..i1).map(move |i|j*n+i)).collect(),k) } else {
                let (ux,uy)=(sx/l,sy/l);
                // lo <= c x + o <= hi as an x interval
                let span=|c:f64,o:f64,lo:f64,hi:f64| if c.abs()<1e-12 { if o>=lo && o<=hi { (f64::MIN,f64::MAX) } else { (1.0,0.0) } } else { let (p,q)=((lo-o)/c,(hi-o)/c); (p.min(q),p.max(q)) };
                ((j0..j1).flat_map(|j| {
                    let yc=w.y0+(j as f64+0.5)*dx;
                    let (a1,b1)=span(-uy,(yc-pa[1])*ux+pa[0]*uy,-wd,wd);
                    let (a2,b2)=span(ux,(yc-pa[1])*uy-pa[0]*ux,-we,l+we);
                    let (xl,xr)=(a1.max(a2),b1.min(b2));
                    let (il,ir)=if xr<xl { (1,0) } else { (px(xl,w.x0).max(i0),(px(xr,w.x0)+1).min(i1)) };
                    (il..ir).map(move |i|j*n+i)
                }).collect(),k)
            }
        }
        _ => ((j0..j1).flat_map(|j|(i0..i1).map(move |i|j*n+i)).collect(),1),
    };
    let wt=1.0/(k*k) as f64;
    let rays:Vec<(usize,Vec<(f64,f64)>)>=cand.par_iter().flat_map_iter(|&i|(0..k*k).map(move |q|(i,q))).map(|(i,q)|(i,p.shape.ray(rotation.inverse([
        w.x0+((i%n) as f64+((q%k) as f64+0.5)/k as f64)*dx,w.y0+((i/n) as f64+((q/k) as f64+0.5)/k as f64)*dx,0.0]),direction))).filter(|r|!r.1.is_empty()).collect();
    let path:Vec<_>=rays.iter().map(|(i,r)|(*i,(wt*r.iter().map(|&(a,b)|b-a).sum::<f64>()) as f32)).collect();
    let kept:Vec<Vec<f64>>=keep.map_or(vec![],|k| rays.par_iter().map(|(i,_)| { let q=rotation.inverse([w.x0+((i%n) as f64+0.5)*dx,w.y0+((i/n) as f64+0.5)*dx,0.0]); k(q[0],q[1]) }).collect());
    let mip=|j:usize| wt*if kept.is_empty() { p.mat.mip() } else { p.mat.species.iter().zip(&kept[j]).map(|(&(z,n),k)| n*k*vint(z)).sum() };
    let mips:Vec<f64>=(0..rays.len()).map(mip).collect();
    s.v.par_iter_mut().enumerate().for_each(|(k,sl)| {
        let z=z0+k as f64*dz;
        for (j,(i,r)) in rays.iter().enumerate() {
            sl[*i]+=(mips[j]*r.iter().map(|&(a,b)|(b.min(z+dz)-a.max(z)).max(0.0)).sum::<f64>()) as f32;
        }
    });
    if !maps { return; }
    for (q,&(z,nd)) in p.mat.species.iter().enumerate() { let r=s.rho(z,false,p.mat.lattice.is_some()); for (j,&(i,l)) in path.iter().enumerate() { r[i]+=(nd*kept.get(j).map_or(1.0,|k| k[q])) as f32*l; } }
    if p.mat.lattice.is_some() {
        for &(i,l) in &path { if l>s.xt[i] { (s.xid[i],s.xt[i])=(id as u32,l); } }
    }
}

/// A crystal particle as it grows: a ball cut by its {111} and {100} facets, each at its own distance from the
/// centre (a truncated octahedron, never the same twice). Any other part's shape is returned as given.
pub fn faceted(shape: Shape, mat: &Material, seed: u64) -> Shape {
    let (&Shape::Ball(c, r), Some(l)) = (&shape, &mat.lattice) else { return shape };
    let ((m, cart), mut rng, s) = (frame(l), Rng(seed), [-1.0, 1.0]);
    let corners = s.into_iter().flat_map(|a| s.into_iter().flat_map(move |b| s.map(|c| [a, b, c])));
    corners.chain((0..3).flat_map(|i| s.map(|a| [0, 1, 2].map(|d| if d == i { a } else { 0.0 })))).fold(shape, |sh, g| {
        let (u, h) = (norm(cart(g)), r * (if g.contains(&0.0) { 0.85 } else { 0.75 } + 0.15 * rng.f64()));
        let n = m.map(|row| dot(row, u));
        Shape::Half(Box::new(sh), [0, 1, 2].map(|d| c[d] + h * n[d]), n.map(|v| -v))
    })
}

/// Lab frame of a crystal (rows: lab = m * crystal), zone axis along lab z.
fn frame(l: &Lattice) -> ([[f64; 3]; 3], impl Fn([f64; 3]) -> [f64; 3]) {
    let c = l.cell;
    let cart = move |f: [f64; 3]| [0, 1, 2].map(|d| f[0] * c[0][d] + f[1] * c[1][d] + f[2] * c[2][d]);
    let ez = norm(cart(l.zone));
    let ex = norm(cross(if ez[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] }, ez));
    ([ex, cross(ez, ex), ez], cart)
}

/// Beams of a crystal for a coupled column calculation: Miller indices and lab-frame reciprocal vectors
/// (1/m, crystal frame placed as in rendering) for every |g| <= gmax, the direct beam first.
pub fn beam_list(l: &Lattice, gmax: f64) -> Vec<([i64; 3], [f64; 3])> {
    let (m, _) = frame(l);
    let c = l.cell;
    let v = dot(c[0], cross(c[1], c[2])).abs();
    let b = [cross(c[1], c[2]), cross(c[2], c[0]), cross(c[0], c[1])].map(|r| r.map(|x| x / v));
    let hmax = |i: usize| (gmax / dot(b[i], b[i]).sqrt()).ceil() as i64;
    let mut out = vec![([0; 3], [0.0; 3])];
    for h in -hmax(0)..=hmax(0) {
        for k in -hmax(1)..=hmax(1) {
            for q in -hmax(2)..=hmax(2) {
                let gc = [0, 1, 2].map(|d| h as f64 * b[0][d] + k as f64 * b[1][d] + q as f64 * b[2][d]);
                if [h, k, q] != [0; 3] && dot(gc, gc).sqrt() <= gmax {
                    out.push(([h, k, q], m.map(|row| dot(row, gc))));
                }
            }
        }
    }
    out
}

/// Fourier coefficient U_g (1/m^2) of the crystal potential, U_g = gamma / (pi V) sum_j f_j(g) e^(-B g^2/4) e^(-2 pi i g.r_j),
/// with Lobato f (m): lambda |U_g| = 1 / xi_g. Used as the coupling between beams g and h (U_{g-h}).
pub fn potential_coeff(l: &Lattice, kv: f64, hkl: [i64; 3]) -> C64 {
    let c = l.cell;
    let v = dot(c[0], cross(c[1], c[2])).abs();
    let b = [cross(c[1], c[2]), cross(c[2], c[0]), cross(c[0], c[1])].map(|r| r.map(|x| x / v));
    let gc = [0, 1, 2].map(|d| hkl[0] as f64 * b[0][d] + hkl[1] as f64 * b[1][d] + hkl[2] as f64 * b[2][d]);
    let g = dot(gc, gc).sqrt();
    let gam = 1.0 + QE * kv / (ME * CL * CL);
    let f = l.basis.iter().fold(C64::default(), |a, &(z, r)| a + C64::from_polar(fe(z, g), -2.0 * PI * (hkl[0] as f64 * r[0] + hkl[1] as f64 * r[1] + hkl[2] as f64 * r[2])));
    f * (gam * (-DW_B * g * g / 4.0).exp() / (PI * v))
}

/// Reflections of a crystal with |g| < gmax (1/m): lab-frame g and extinction distance (m),
/// from the Lobato structure factor x Debye-Waller x gamma (Hirsch et al. xi_g = pi V / (lambda |F_g|)).
pub fn reflections(l: &Lattice, kv: f64, gmax: f64) -> Vec<([f64; 3], f64)> {
    let (m, _) = frame(l);
    let c = l.cell;
    let v = dot(c[0], cross(c[1], c[2])).abs();
    let b = [cross(c[1], c[2]), cross(c[2], c[0]), cross(c[0], c[1])].map(|r| r.map(|x| x / v));
    let (lam, gam) = (wavelength(kv), 1.0 + QE * kv / (ME * CL * CL));
    let hmax = |i: usize| (gmax / dot(b[i], b[i]).sqrt()).ceil() as i64;
    let mut out = vec![];
    for h in -hmax(0)..=hmax(0) {
        for k in -hmax(1)..=hmax(1) {
            for q in -hmax(2)..=hmax(2) {
                let gc = [0, 1, 2].map(|d| h as f64 * b[0][d] + k as f64 * b[1][d] + q as f64 * b[2][d]);
                let g = dot(gc, gc).sqrt();
                if g == 0.0 || g > gmax {
                    continue;
                }
                let f = l.basis.iter().fold(C64::default(), |a, &(z, r)| a + C64::from_polar(fe(z, g), -2.0 * PI * (h as f64 * r[0] + k as f64 * r[1] + q as f64 * r[2])));
                let fg = f.norm() * gam * (-DW_B * g * g / 4.0).exp();
                if fg > 1e-14 {
                    out.push((m.map(|row| dot(row, gc)), PI * v / (lam * fg)));
                }
            }
        }
    }
    out
}

fn atoms_of(p: &Part, id: u64, lo: [f64; 3], hi: [f64; 3], ex: Option<&Exposure>, voids: &[([f64; 3], f64)]) -> Arc<Vec<(u8, [f64; 3])>> {
    let m = &p.mat;
    let Some(e) = ex.filter(|_| m.tube.is_some() || m.ko.is_some() || m.radiolysis.is_some() || !voids.is_empty()) else {
        return Arc::new(match &m.tube { Some(t) => t.atoms(lo, hi, [0.0, 0.0, 1.0]).iter().map(|a| (6, a.p)).collect(), None => atoms_plain(p, id, lo, hi) });
    };
    // Atoms minus what the beam has taken; a margin lets atoms near the edge see their neighbours.
    // Slice chunks of one bake ask for the same atoms, so keep the last few results.
    type Key = (u64, [u64; 6], u64);
    static CACHE: std::sync::Mutex<Vec<(Key, Arc<Vec<(u8, [f64; 3])>>)>> = std::sync::Mutex::new(Vec::new());
    let key: Key = (m.tube.as_ref().map_or(!id, |t| t.id), [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]].map(f64::to_bits), e.id);
    if let Some(hit) = CACHE.lock().unwrap().iter().find(|c| c.0 == key) {
        return hit.1.clone();
    }
    let (a, b) = (lo.map(|v| v - 2e-9), hi.map(|v| v + 2e-9));
    let at = |q: [f64; 3]| q.map(|x| (x / 1e-12).round() as i64);
    let hash = |z: u8, q: [f64; 3], salt: u64| { let c = at(q); Rng::hash(c[2] as u64 ^ (z as u64) << 56 ^ salt, c[0], c[1]) };
    // Knock-on.
    let (all, gone): (Vec<(u8, [f64; 3])>, Vec<bool>) = match (&m.tube, &m.ko) {
        (Some(t), _) => {
            let w = t.atoms(a, b, e.beam);
            (w.iter().map(|w| (6, w.p)).collect(), knockon::removed(&t.targets(&w, e.temperature), knockon::ED_VACANCY, e.beam, &*e.fluence))
        }
        (None, Some(k)) => {
            let all = atoms_plain(p, id, a, b);
            // Species depend on the element and temperature only (each holds a Debye integral): once per element.
            let mut zs: Vec<u8> = all.iter().map(|a| a.0).collect();
            zs.sort_unstable();
            zs.dedup();
            let sps: Vec<_> = zs.iter().map(|&z| k.species(z, e.temperature)).collect();
            let sp = |z: u8| sps[zs.binary_search(&z).unwrap()];
            let sites = if k.sp2 { sheet_sites(&all, e.beam) } else { vec![knockon::Site::FREE; all.len()] };
            let tg: Vec<knockon::Target> = all.iter().zip(sites).map(|(&(z, q), site)| knockon::Target { p: q, sp: sp(z), site, key: hash(z, q, 0).u64() }).collect();
            let gone = knockon::removed(&tg, k.vacancy(), e.beam, &*e.fluence);
            (all, gone)
        }
        _ => {
            let all = atoms_plain(p, id, a, b);
            let n = all.len();
            (all, vec![false; n])
        }
    };
    // Radiolysis: volatile atoms leave at their element's rate; none are left inside bubbles.
    let lost = |&(z, q): &(u8, [f64; 3])| m.radiolysis.as_ref().is_some_and(|r| hash(z, q, 0x7261_6431).f64() > r.kept(z, &(e.fluence)(q[0], q[1]), e.temperature));
    let void = |q: [f64; 3]| voids.iter().any(|(c, r)| (0..3).map(|d| (q[d] - c[d]).powi(2)).sum::<f64>() < r * r);
    let out: Arc<Vec<(u8, [f64; 3])>> = Arc::new(all.into_iter().zip(gone).filter(|(a, g)| !g && (0..3).all(|d| a.1[d] >= lo[d] && a.1[d] < hi[d]) && !lost(a) && !void(a.1)).map(|(a, _)| a).collect());
    // Bounded by the atoms held (2^25: 1 GB) as well as by entries: a film under the beam is millions per exposure.
    let mut c = CACHE.lock().unwrap();
    c.push((key, out.clone()));
    while c.len() > 64 || c.iter().map(|e| e.1.len()).sum::<usize>() > 1 << 25 {
        c.remove(0);
    }
    out
}

/// Knock-on sites of sp2 sheet atoms from their bonds (neighbours within 0.17 nm): the sheet normal (towards the
/// beam's side) and the beam's in-plane azimuth from the nearest bond, as for a nanotube's wall. Fewer than two
/// bonds: the box's edge, outside any view; taken as a sheet in the specimen plane.
fn sheet_sites(all: &[(u8, [f64; 3])], beam: [f64; 3]) -> Vec<knockon::Site> {
    const R: f64 = 0.17e-9;
    let cell = |p: [f64; 3]| p.map(|x| (x / R).floor() as i64);
    let mut grid: std::collections::HashMap<[i64; 3], Vec<usize>> = Default::default();
    all.iter().enumerate().for_each(|(i, a)| grid.entry(cell(a.1)).or_default().push(i));
    let unit = |v: [f64; 3]| { let l = dot(v, v).sqrt(); v.map(|x| x / l) };
    all.par_iter().map(|&(_, p)| {
        let c = cell(p);
        let bonds: Vec<[f64; 3]> = (0..27).flat_map(|k| grid.get(&[c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1]).into_iter().flatten())
            .map(|&j| [0, 1, 2].map(|d| all[j].1[d] - p[d])).filter(|b| { let l = dot(*b, *b); l > 0.0 && l < R * R }).map(unit).collect();
        if bonds.len() < 2 {
            return knockon::Site { cos: beam[2].abs(), ..knockon::Site::FREE };
        }
        let x = [bonds[0][1] * bonds[1][2] - bonds[0][2] * bonds[1][1], bonds[0][2] * bonds[1][0] - bonds[0][0] * bonds[1][2], bonds[0][0] * bonds[1][1] - bonds[0][1] * bonds[1][0]];
        let n = unit(x).map(|v| v * dot(x, beam).signum());
        let cos = dot(beam, n);
        let inplane = [0, 1, 2].map(|d| beam[d] - cos * n[d]);
        let delta = if dot(inplane, inplane) < 1e-12 { 0.0 } else { bonds.iter().map(|b| dot(unit(inplane), *b).clamp(-1.0, 1.0).acos()).fold(PI, f64::min) };
        knockon::Site { cos, delta, ..knockon::Site::FREE }
    }).collect()
}

fn atoms_plain(p: &Part, id: u64, lo: [f64; 3], hi: [f64; 3]) -> Vec<(u8, [f64; 3])> {
    let inside = |a: &(u8, [f64; 3])| p.shape.inside(a.1) && (0..3).all(|i|a.1[i]>=lo[i] && a.1[i]<hi[i]);
    if let Some(l) = &p.mat.lattice {
        return lattice_points(l, lo, hi).into_iter().filter(inside).collect();
    }
    // Amorphous: 1 nm voxels (from the part's base), content seeded by (part, voxel) so every window and every
    // chunk of a bake agrees; only the voxels a box meets are drawn.
    const T: f64 = 1e-9;
    let t = |x: f64| (x / T).floor() as i64;
    let (base, top) = p.shape.bbox();
    let id = if p.mat.seed != 0 { p.mat.seed } else { id };
    let (z0, z1) = (t(lo[2].max(base[2]) - base[2]), t(hi[2].min(top[2]) - base[2]));
    let voxels: Vec<[i64; 3]> = (z0..=z1).flat_map(|tz| (t(lo[1])..=t(hi[1])).flat_map(move |ty| (t(lo[0])..=t(hi[0])).map(move |tx| [tx, ty, tz]))).collect();
    voxels.par_iter().flat_map_iter(|&[tx, ty, tz]| {
        let (zb, zt) = (base[2] + tz as f64 * T, (base[2] + (tz + 1) as f64 * T).min(top[2]));
        let mut r = Rng::hash(id ^ (tz as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15), tx, ty);
        p.mat.species.iter().flat_map(move |&(z, nd)| {
            let k = r.poisson(nd * T * T * (zt - zb).max(0.0)) as usize;
            (0..k).map(|_| (z, [(tx as f64 + r.f64()) * T, (ty as f64 + r.f64()) * T, zb + r.f64() * (zt - zb)])).collect::<Vec<_>>()
        }).filter(inside).collect::<Vec<_>>()
    }).collect()
}

fn norm(a: [f64; 3]) -> [f64; 3] {
    let l = dot(a, a).sqrt();
    a.map(|x| x / l)
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Lattice sites (world origin) inside the lab box [lo, hi), zone along lab z.
fn lattice_points(l: &Lattice, lo: [f64; 3], hi: [f64; 3]) -> Vec<(u8, [f64; 3])> {
    let c = l.cell;
    let (m, cart) = frame(l);
    // Fractional coordinates of a crystal-frame point: reciprocal rows b_i = (a_j x a_k) / V.
    let v = dot(c[0], cross(c[1], c[2]));
    let b = [cross(c[1], c[2]), cross(c[2], c[0]), cross(c[0], c[1])].map(|r| r.map(|x| x / v));
    let (mut fmin, mut fmax) = ([f64::MAX; 3], [f64::MIN; 3]);
    for k in 0..8 {
        let p = [0, 1, 2].map(|d| if k >> d & 1 == 0 { lo[d] } else { hi[d] });
        let q = [0, 1, 2].map(|d| m[0][d] * p[0] + m[1][d] * p[1] + m[2][d] * p[2]);
        for d in 0..3 {
            fmin[d] = fmin[d].min(dot(b[d], q));
            fmax[d] = fmax[d].max(dot(b[d], q));
        }
    }
    let r = |d: usize| fmin[d].floor() as i64 - 1..=fmax[d].ceil() as i64 + 1;
    let mut out = vec![];
    for i in r(0) {
        for j in r(1) {
            for k in r(2) {
                for &(z, f) in &l.basis {
                    let pl = m.map(|row| dot(row, cart([i as f64 + f[0], j as f64 + f[1], k as f64 + f[2]])));
                    if (0..3).all(|d| pl[d] >= lo[d] && pl[d] < hi[d]) {
                        out.push((z, pl));
                    }
                }
            }
        }
    }
    out
}

/// Atoms -> slices: per slice, species and amorphous structure (`atoms`: slice, Z, part + 1 or 0, position), a
/// bilinear number-density splat is filtered by the projected Lobato potential (x Debye-Waller x sqrt S(q)) and
/// band-limited; densities feed `rho`. Atoms are spread as Gaussians of one pixel rms (9 x 9 taps) and the
/// kernel divides that blur out exactly, so every atom carries its analytic potential to the band edge whatever
/// its sub-pixel position (a bilinear splat leaves a hidden Debye-Waller B ~ 13 dx^2 and up to 19 % aliasing).
/// With `gpu`, every slice pair's potential is made there (pairs without atoms keep their continuum as it is, as
/// here) and `s.v` keeps the continuum alone.
fn splat(atoms: &mut [(usize, u8, u32, [f64; 3])], parts: &[Part], w: &Window, s: &mut Slices, fft: &Fft2, b: f64, mut gpu: Option<&mut tem_gpu::Multislice>) {
    let (n, dx) = (w.g.n, w.g.dx);
    atoms.sort_by_key(|a| (a.0, a.1, a.2));
    let kc = BAND * w.g.kmax();
    let mut species: Vec<u8> = atoms.iter().map(|a| a.1).collect();
    species.sort();
    species.dedup();
    let c = H * H / TAU_ME_QE;
    let mut keys: Vec<(u8, u32)> = atoms.iter().map(|a| (a.1, a.2)).collect();
    keys.sort();
    keys.dedup();
    let structure = |st: u32, q: f64| if st == 0 { 1.0 } else { 1.0 + parts[st as usize - 1].mat.peaks.iter().map(|p| p[1] * (-((TAU * q - p[0]) / p[2]).powi(2) / 2.0).exp()).sum::<f64>() };
    let kern: Vec<(u64, Arc<Vec<f32>>)> = keys.iter().map(|&(z, st)| {
        let peaks: Vec<f64> = if st == 0 { vec![] } else { parts[st as usize - 1].mat.peaks.iter().flatten().copied().collect() };
        // The spread's Gaussian blur (one pixel rms) is divided out.
        let k = key(&[&[n as f64, dx, b, z as f64][..], &peaks].concat());
        (k, memo(k, || {
            w.g.kmap(|kx, ky| kx * kx + ky * ky).into_par_iter().map(|q| if q > kc * kc { 0.0 } else { (c * fe(z, q.sqrt()) * (-b * q / 4.0).exp() * structure(st, q.sqrt()).sqrt() / (-2.0 * PI * PI * q * dx * dx).exp() * taper(q.sqrt() / kc)) as f32 }).collect()
        }))
    }).collect();
    let bk = key(&[n as f64, dx, kc]);
    let band = memo(bk, || w.g.kmap(|kx, ky| (kx.hypot(ky) <= kc) as u8 as f32));
    let a2 = 1.0 / (dx * dx);
    // Number density is a depth projection: accumulate it in real space, transform once per species.
    let mut den: Vec<Vec<f32>> = species.iter().map(|_| vec![0.0; n * n]).collect();
    // Real slices in pairs: slice a in the real part, slice a + 1 in the imaginary part of one complex transform.
    // Every filter here is real and even in q, so the two never mix: half the transforms.
    let ns = s.v.len();
    // Spectra stay transposed (forward_t / inverse_t): every filter here is radial, so it reads the same either way.
    let nb = if gpu.is_some() { 0 } else { n * n };
    let (mut acc, mut spec, mut buf, mut bspec) = [0; 4].map(|_| vec![C32::default(); nb]).into();
    for sa in (0..ns).step_by(2) {
        let sb = (sa + 1 < ns).then_some(sa + 1);
        let (k, end) = (atoms.partition_point(|a| a.0 < sa), atoms.partition_point(|a| a.0 <= sa + 1));
        if k == end && gpu.is_none() {
            continue;
        }
        if let Some(g) = gpu.as_deref_mut().filter(|_| k == end) {
            g.pair(sa / 2, [&s.v[sa], sb.map_or(&[][..], |b| &s.v[b])], (bk, &band), &[], a2 as f32);
            continue;
        }
        if gpu.is_none() {
            // Continuum in this pair (most atom-resolved slices have none): band-limited with the atoms.
            if s.v[sa].par_iter().chain(sb.map_or(&[][..], |b| &s.v[b][..])).any(|&x| x != 0.0) {
                acc.par_iter_mut().enumerate().for_each(|(i, a)| *a = C32::new(s.v[sa][i], sb.map_or(0.0, |b| s.v[b][i])));
                fft.forward_t(&mut acc, &mut spec);
                spec.par_iter_mut().zip(band.par_iter()).for_each(|(a, b)| *a *= b);
            } else {
                spec.par_iter_mut().for_each(|a| *a = C32::default());
            }
        }
        // Pixel coordinates, sorted by kernel and then row (for the banded spreads below).
        let mut group: Vec<Px> = atoms[k..end].iter().map(|a| {
            let (u, t) = ((a.3[0] - w.x0) / dx - 0.5, (a.3[1] - w.y0) / dx - 0.5);
            (a.1, a.2, t.floor() as i64, u, t, a.0 != sa)
        }).collect();
        group.sort_by(|a, b| (a.0, a.1, a.2).cmp(&(b.0, b.1, b.2)));
        let (mut g0, mut on_gpu) = (0, vec![]);
        while g0 < group.len() {
            let key = (group[g0].0, group[g0].1);
            let g1 = g0 + group[g0..].iter().take_while(|a| (a.0, a.1) == key).count();
            let (si, ki) = (species.iter().position(|&q| q == key.0).unwrap(), keys.iter().position(|&q| q == key).unwrap());
            density(&group[g0..g1], n, a2, &mut den[si]);
            if gpu.is_some() {
                on_gpu.push((kern[ki].0, &kern[ki].1[..], group[g0..g1].iter().map(|a| [a.3 as f32, a.4 as f32, a.5 as u8 as f32, 0.0]).collect()));
            } else {
                spread(&group[g0..g1], n, a2, &mut buf);
                fft.forward_t(&mut buf, &mut bspec);
                spec.par_iter_mut().zip(&bspec).zip(kern[ki].1.par_iter()).for_each(|((a, b), f)| *a += b * f);
            }
            g0 = g1;
        }
        if let Some(g) = gpu.as_deref_mut() {
            g.pair(sa / 2, [&s.v[sa], sb.map_or(&[][..], |b| &s.v[b])], (bk, &band), &on_gpu, a2 as f32);
            continue;
        }
        fft.inverse_t(&mut spec, &mut acc);
        s.v[sa].par_iter_mut().zip(&acc).for_each(|(v, a)| *v = a.re);
        if let Some(b) = sb {
            s.v[b].par_iter_mut().zip(&acc).for_each(|(v, a)| *v = a.im);
        }
    }
    // Raw densities: `smooth` them once the whole depth is in.
    for (si, d) in den.into_iter().enumerate() {
        s.rho(species[si], true, false).par_iter_mut().zip(d).for_each(|(m, d)| *m += d);
    }
}

/// Atom number densities to Gaussians of ABS_R rms (non-negative), two maps per transform: the filter is real and
/// even. Once per render, after every chunk's atoms are in (the filter is linear).
pub fn smooth(rho: &mut [Rho], g: Grid, fft: &Fft2) {
    let f = memo(key(&[g.n as f64, g.dx, ABS_R]), || g.kmap(|kx, ky| (-2.0 * PI * PI * ABS_R * ABS_R * (kx * kx + ky * ky)).exp() as f32));
    let mut maps: Vec<&mut Vec<f32>> = rho.iter_mut().filter(|r| r.atoms).map(|r| &mut r.map).collect();
    for pair in maps.chunks_mut(2) {
        let mut c: Vec<C32> = (0..g.n * g.n).into_par_iter().map(|i| C32::new(pair[0][i], pair.get(1).map_or(0.0, |m| m[i]))).collect();
        fft.forward(&mut c);
        c.par_iter_mut().zip(f.par_iter()).for_each(|(a, b)| *a *= b);
        fft.inverse(&mut c);
        for (k, m) in pair.iter_mut().enumerate() {
            m.par_iter_mut().zip(&c).for_each(|(m, c)| *m = if k == 0 { c.re } else { c.im }.max(0.0));
        }
    }

}

/// An atom in pixels: kernel (Z, structure), row, u, t, second slice of its pair.
type Px = (u8, u32, i64, f64, f64, bool);

/// Bands of 16 rows of an n-wide grid, in parallel, each with its first row and the atoms (sorted by row j) whose
/// rows j - lo ..= j + hi reach it: every band writes its own rows only. Periodic, as every filter after this (an
/// atom on an edge keeps all of its weight): atoms near the top and bottom edges also reach the other side.
fn bands<'a, T: Send>(out: &'a mut [T], n: usize, atoms: &'a [Px], [lo, hi]: [i64; 2]) -> impl ParallelIterator<Item = (i64, &'a mut [T], Vec<Px>)> + 'a {
    let n_ = n as i64;
    out.par_chunks_mut(16 * n).enumerate().map(move |(b, band)| {
        let r0 = 16 * b as i64;
        let r1 = r0 + (band.len() / n) as i64;
        let near = |r0: i64, r1: i64, s: i64| atoms[atoms.partition_point(|a| a.2 + hi < r0)..atoms.partition_point(|a| a.2 - lo < r1)].iter().map(move |a| (a.0, a.1, a.2 + s, a.3, a.4 + s as f64, a.5));
        (r0, band, near(r0, r1, 0).chain(near(r0 + n_, r1 + n_, -n_)).chain(near(r0 - n_, r1 - n_, n_)).collect())
    })
}

/// Number density (`a2` = 1 / dx^2 per atom), bilinear.
fn density(atoms: &[Px], n: usize, a2: f64, den: &mut [f32]) {
    bands(den, n, atoms, [0, 1]).for_each(|(r0, band, atoms)| {
        for &(_, _, j, u, t, _) in &atoms {
            let (i, fu, ft) = (u.floor() as i64, u - u.floor(), t - j as f64);
            for (di, dj, wt) in [(0, 0, (1.0 - fu) * (1.0 - ft)), (1, 0, fu * (1.0 - ft)), (0, 1, (1.0 - fu) * ft), (1, 1, fu * ft)] {
                let row = j + dj - r0;
                if row >= 0 && (row as usize) < band.len() / n {
                    band[row as usize * n + (i + di).rem_euclid(n as i64) as usize] += (wt * a2) as f32;
                }
            }
        }
    });
}

/// Atoms into `buf` (cleared) as unit Gaussians of one pixel rms: real part slice a, imaginary part slice b. Taps
/// from the Gaussian's ratio recurrence: two exps per axis.
fn spread(atoms: &[Px], n: usize, a2: f64, buf: &mut [C32]) {
    let taps = |f: f64| {
        let (mut g, mut q, mut t) = ([0.0; 9], (3.5 + f).exp(), (-(4.0 + f).powi(2) / 2.0).exp());
        for x in &mut g {
            (*x, t, q) = (t, t * q, q * (-1f64).exp());
        }
        let s: f64 = g.iter().sum();
        g.map(|x| x / s)
    };
    bands(buf, n, atoms, [4, 4]).for_each(|(r0, band, atoms)| {
        band.fill(C32::default());
        for &(_, _, j, u, t, im) in &atoms {
            let (i, gx, gy) = (u.floor() as i64, taps(u - u.floor()), taps(t - j as f64));
            for (bb, hb) in gy.iter().enumerate() {
                let row = j + bb as i64 - 4 - r0;
                if row < 0 || row as usize >= band.len() / n {
                    continue;
                }
                for (aa, ga) in gx.iter().enumerate() {
                    let (b, v) = (&mut band[row as usize * n + (i + aa as i64 - 4).rem_euclid(n as i64) as usize], (ga * hb * a2) as f32);
                    if im { b.im += v } else { b.re += v }
                }
            }
        }
    });
}

/// L0: phase-object projection with small-angle beam tilt; stage rotation is in the geometry. Tilted, each slice is
/// shifted to the tilted propagator's exit-plane coordinates exactly (a Fourier ramp: no interpolation blur).
pub fn phase_object(s: &Slices, kv: f64, tilt: [f64; 2], fft: &Fft2) -> Vec<C32> {
    let n = s.g.n;
    let vp: Vec<f32> = if tilt == [0.0; 2] {
        (0..n * n).into_par_iter().map(|i| s.v.iter().map(|v| v[i]).sum()).collect()
    } else {
        let mut acc = vec![C32::default(); n * n];
        for (k, sl) in s.v.iter().enumerate() {
            let d = tilt.map(|t| (s.thickness() - (k as f64 + 0.5) * s.dz) * t.tan());
            let mut f: Vec<C32> = sl.iter().map(|&v| C32::new(v, 0.0)).collect();
            fft.forward(&mut f);
            acc.par_iter_mut().zip(f).zip(s.g.kmap(|x, y| C32::from_polar(1.0, (-TAU * (x * d[0] + y * d[1])) as f32))).for_each(|((a, f), r)| *a += f * r);
        }
        fft.inverse(&mut acc);
        acc.iter().map(|c| c.re).collect()
    };
    let sg = sigma(kv) as f32;
    vp.into_par_iter().map(|v| C32::from_polar(1.0, sg * v)).collect()
}

/// L1: symmetric split-step multislice; projected slices lie at their midplanes.
/// Tilt is the incident beam angle; specimen coordinates have already been rotated.
pub fn multislice(s: &Slices, kv: f64, tilt: [f64; 2], fft: &Fft2) -> Vec<C32> {
    let mut psi = vec![C32::new(1.0, 0.0); s.g.n * s.g.n];
    propagate(&mut psi, s, kv, tilt, fft, true);
    psi
}

/// Multislice through the slices of `s`, continuing `psi` (chunks of a deep specimen); `last`: the final chunk,
/// which ends with half a slice of propagation to the exit plane.
pub fn propagate(psi: &mut [C32], s: &Slices, kv: f64, tilt: [f64; 2], fft: &Fft2, last: bool) {
    propagate_all(&mut [psi], s, kv, tilt, fft, last);
}

/// A slice's propagator, half of it (to the exit plane after the last slice) and the antialias band, as transposed
/// spectra (kx <-> ky) with their memo keys.
struct Filters {
    prop: (u64, Arc<Vec<C32>>),
    half: (u64, Arc<Vec<C32>>),
    band: (u64, Arc<Vec<f32>>),
}

fn filters(g: Grid, kv: f64, tilt: [f64; 2], dz: f64) -> Filters {
    let (l, kc) = (wavelength(kv), BAND * g.kmax());
    let propagator = |distance: f64| g.kmap(|ky, kx| {
        if kx.hypot(ky) > kc {
            C32::default()
        } else {
            C32::from_polar(1.0, (-PI * l * distance * (kx * kx + ky * ky) - TAU * distance * (kx * tilt[0].tan() + ky * tilt[1].tan())) as f32)
        }
    });
    let k = |d: f64| key(&[g.n as f64, g.dx, l, d, tilt[0], tilt[1], 1.0]);
    let at = |d: f64| (k(d), memo(k(d), || propagator(d)));
    Filters { prop: at(dz), half: at(0.5 * dz), band: (k(-1.0), memo(k(-1.0), || g.kmap(|kx, ky| (kx.hypot(ky) <= kc) as u8 as f32))) }
}

/// The wave of one bake: on the GPU when there is one (grids of 256 and up), else here.
pub enum Wave {
    Cpu(Vec<C32>),
    Gpu(tem_gpu::Multislice),
}

impl Wave {
    /// A unit plane wave on an n x n grid.
    pub fn new(n: usize) -> Self {
        match (n >= 256).then(|| tem_gpu::Multislice::new(n)).flatten() {
            Some(g) => Wave::Gpu(g),
            None => Wave::Cpu(vec![C32::new(1.0, 0.0); n * n]),
        }
    }
    pub fn into_vec(self) -> Vec<C32> {
        match self {
            Wave::Cpu(v) => v,
            Wave::Gpu(g) => g.read(),
        }
    }
}

/// `propagate` for many waves at once, each slice's transmission computed once for all of them; on the GPU when
/// there is one and the work is worth it (the waves go up and come back once).
pub fn propagate_all(psis: &mut [&mut [C32]], s: &Slices, kv: f64, tilt: [f64; 2], fft: &Fft2, last: bool) {
    if s.g.n * s.g.n * psis.len() < 256 * 256 || !propagate_gpu(psis, s, kv, tilt, last) {
        propagate_cpu(psis, s, kv, tilt, fft, last);
    }
}

/// `propagate_all` on the GPU; false (nothing done) without one.
fn propagate_gpu(psis: &mut [&mut [C32]], s: &Slices, kv: f64, tilt: [f64; 2], last: bool) -> bool {
    let Some(mut g) = tem_gpu::Multislice::waves(s.g.n, &psis.iter().map(|p| &p[..]).collect::<Vec<_>>()) else { return false };
    {
        let f = filters(s.g, kv, tilt, s.dz);
        let chunks: Vec<&[Vec<f32>]> = s.v.chunks(16).collect();
        for (c, ch) in chunks.iter().enumerate() {
            for (k, pair) in ch.chunks(2).enumerate() {
                g.pair(k, [&pair[0], pair.get(1).map_or(&[][..], |v| &v[..])], (f.band.0, &f.band.1), &[], 0.0);
            }
            g.propagate(ch.len(), sigma(kv) as f32, (f.band.0, &f.band.1), (f.prop.0, &f.prop.1), (f.half.0, &f.half.1), last && c + 1 == chunks.len());
        }
        for (p, w) in psis.iter_mut().zip(g.read_all()) {
            p.copy_from_slice(&w);
        }
    }
    true
}

fn propagate_cpu(psis: &mut [&mut [C32]], s: &Slices, kv: f64, tilt: [f64; 2], fft: &Fft2, last: bool) {
    let (sg, nn) = (sigma(kv) as f32, s.g.n * s.g.n);
    let Filters { prop, half, band } = filters(s.g, kv, tilt, s.dz);
    let (prop, half, band) = (prop.1, half.1, band.1);
    let (mut transmission, mut spec) = (vec![C32::default(); nn], vec![C32::default(); nn]);
    let mut sps: Vec<Vec<C32>> = psis.iter().map(|_| vec![C32::default(); nn]).collect();
    let n = s.g.n;
    for (j, sl) in s.v.iter().enumerate() {
        transmission.par_iter_mut().zip(sl).for_each(|(p, v)| *p = C32::from_polar(1.0, sg * v));
        // Band-limit exp(i sigma V), not just V: exponentiation creates higher harmonics.
        fft.filter_t(&mut transmission, &mut spec, |i, r| r.iter_mut().zip(&band[i * n..]).for_each(|(p, b)| *p *= b));
        let q = if last && j + 1 == s.v.len() { &*half } else { &*prop };
        psis.par_iter_mut().zip(&mut sps).for_each(|(psi, sp)| {
            psi.par_iter_mut().zip(&transmission).for_each(|(p, t)| *p *= t);
            fft.filter_t(psi, sp, |i, r| r.iter_mut().zip(&q[i * n..]).for_each(|(p, q)| *p *= q));
        });
    }
}

/// Error of the projection approximation at the finest observed spatial frequency:
/// Fresnel phase pi lambda t k^2 accumulated across thickness t.
pub fn projection_err(thickness: f64, kv: f64, k_obs: f64) -> f64 {
    PI * wavelength(kv) * thickness * k_obs * k_obs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_carries_many_waves_through_strong_slices() {
        // PRISM and CBED carry many waves: two here, through slices of up to +/-20 rad, tilted. Skipped without a
        // GPU (TEM_GPU=1: any adapter).
        for n in [80, 96] {
            let g = Grid { n, dx: 0.05e-9 };
            let v: Vec<Vec<f32>> = (0..6).map(|j| (0..n * n).map(|i| (((i * 7919 + j * 104729) % 1000) as f32 * 1e-3 - 0.5) * 40.0 / sigma(200e3) as f32).collect()).collect();
            let s = Slices { g, dz: 0.2e-9, z0: 0.0, v, rho: vec![], xid: vec![], xt: vec![] };
            let waves = || (0..2).map(|k| (0..n * n).map(|i| C32::from_polar(1.0, (i % (n + k)) as f32 * 0.01)).collect::<Vec<C32>>()).collect::<Vec<_>>();
            let (mut a, mut b) = (waves(), waves());
            propagate_cpu(&mut a.iter_mut().map(|x| &mut x[..]).collect::<Vec<_>>(), &s, 200e3, [0.01, -0.02], &Fft2::new(n), true);
            if !propagate_gpu(&mut b.iter_mut().map(|x| &mut x[..]).collect::<Vec<_>>(), &s, 200e3, [0.01, -0.02], true) {
                return eprintln!("no GPU: skipped");
            }
            let e = a.concat().iter().zip(&b.concat()).map(|(x, y)| (x - y).norm()).fold(0.0, f32::max);
            assert!(e < 1e-4, "n {n}: max |cpu - gpu| {e:.2e}");
        }
    }

    #[test]
    fn gpu_multislice_matches_the_cpu() {
        // Si [110] with oxide and amorphous faces: atoms of several kernels (0.033 nm pixels), then the same stack as
        // continuum (0.5 nm), tilted beam, chunked as bakes are. Skipped without a GPU (TEM_GPU=1: any adapter).
        let (scene, n, rot) = (presets::si_device(), 320, Rotation::new([0.0; 2]));
        for (dx, dz) in [(0.033e-9, 0.25e-9), (0.5e-9, 2e-9)] {
            let w = Window { x0: -(n as f64) * dx / 2.0, y0: -(n as f64) * dx / 2.0, g: Grid { n, dx } };
            let mut gpu = Wave::new(n);
            if matches!(gpu, Wave::Cpu(_)) {
                return eprintln!("no GPU: skipped");
            }
            let (ff, mut cpu, ns) = (Fft2::new(n), Wave::Cpu(vec![C32::new(1.0, 0.0); n * n]), scene.slice_span(&w, dz, rot).1);
            for k0 in (0..ns).step_by(8) {
                for wave in [&mut cpu, &mut gpu] {
                    scene.advance(wave, &w, dz, rot, &ff, (k0, (k0 + 8).min(ns)), dx, None, 200e3, [2e-3, -1e-3]);
                }
            }
            let (a, b) = (cpu.into_vec(), gpu.into_vec());
            let err = a.iter().zip(&b).map(|(x, y)| (x - y).norm()).fold(0.0, f32::max);
            let mean = a.iter().map(|x| x.norm()).sum::<f32>() / a.len() as f32;
            eprintln!("dx {dx:e}: {ns} slices, max |cpu - gpu| {err:e} (mean |psi| {mean:.3})");
            assert!(err < 1e-3 * mean, "dx {dx:e}: {err:e}");
        }
    }

    #[test]
    fn thermal_diffuse_is_a_fraction_of_elastic_scattering() {
        // Au and Si at 200 kV: the Debye-Waller part of elastic scattering, beyond 0 and beyond 10 mrad.
        for z in [14u8, 79] {
            let (t0, e0) = (sigma_tds(z, 0.0, 200e3), sigma_out(z, 0.0, 200e3));
            let (t1, e1) = (sigma_tds(z, 0.01, 200e3), sigma_out(z, 0.01, 200e3));
            eprintln!("Z {z}: TDS / elastic = {:.3} (all angles), {:.3} (> 10 mrad)", t0 / e0, t1 / e1);
            assert!(t0 < 0.4 * e0 && t0 > 0.005 * e0 && t1 / e1 > t0 / e0, "Z {z}");
        }
    }


    fn film(t: f64) -> Scene {
        Scene { name: "a-C".into(), parts: vec![Part { shape: Shape::Box([-1e-6, -1e-6, 0.0], [1e-6, 1e-6, t]), mat: Material::amorphous(&[(6, 1.0e29)]) }], ..Default::default() }
    }
    fn mean(s: &Slices) -> f64 {
        s.v.iter().flatten().map(|&c| c as f64).sum::<f64>() / (s.g.n * s.g.n) as f64
    }

    #[test]
    fn rotated_slab_has_exact_path_even_when_thinner_than_one_slice() {
        let mut scene=film(0.13e-9); scene.parts[0].mat.atomistic=false;
        let w=Window { x0:-4e-9,y0:-4e-9,g:Grid { n:16,dx:0.5e-9 } };
        let fft=Fft2::new(16);
        for angles in [[0.0,0.0],[0.0,PI/3.0],[0.4,-0.7]] {
            let r=Rotation::new(angles); let s=scene.render_rotated(&w,0.7e-9,r,&fft,None);
            let path=0.13e-9/(angles[0].cos()*angles[1].cos());
            assert!((mean(&s)/(scene.parts[0].mat.mip()*path)-1.0).abs()<2e-6);
            for &n in &s.rho[0].map { assert!((n as f64/(1e29*path)-1.0).abs()<2e-6); }
            assert!(s.v.iter().flatten().all(|v|*v>=0.0));
            assert!(s.v.len()<64,"local clipping should avoid slicing the full micrometre-wide slab");
        }
    }

    #[test]
    fn sphere_projection_and_mass_are_invariant_under_rotation() {
        let mut scene=film(1e-9);
        scene.parts[0]=Part { shape:Shape::Ball([0.0;3],6e-9),mat:Material::continuum(&[(6,1e29)]) };
        let w=Window { x0:-10e-9,y0:-10e-9,g:Grid { n:64,dx:20e-9/64.0 } }; let fft=Fft2::new(64);
        let base=scene.render(&w,0.9e-9,&fft);
        let volume=base.rho[0].map.iter().map(|&n|n as f64/1e29*w.g.dx.powi(2)).sum::<f64>();
        assert!((volume/(4.0/3.0*PI*(6e-9_f64).powi(3))-1.0).abs()<0.003);
        for angles in [[0.0,PI/3.0],[0.7,-0.9]] {
            let s=scene.render_rotated(&w,0.9e-9,Rotation::new(angles),&fft,None);
            for (&a,&b) in s.rho[0].map.iter().zip(&base.rho[0].map) { assert!((a-b).abs()<1e-6*1.2e21); }
            assert!((mean(&s)/mean(&base)-1.0).abs()<1e-6);
        }
    }

    #[test]
    fn rotated_atoms_preserve_integrated_potential_and_material_sites() {
        let part=Part { shape:Shape::Ball([0.0;3],0.8e-9),mat:fcc(79,0.4078e-9) };
        let (lo,hi)=part.shape.bbox(); let count=atoms_of(&part,0,lo,hi,None,&[]).len();
        let scene=Scene { parts:vec![part],..film(1e-9) };
        let w=Window { x0:-1.6e-9,y0:-1.6e-9,g:Grid { n:64,dx:0.05e-9 } }; let fft=Fft2::new(64);
        for angles in [[0.0,0.0],[0.5,0.8],[-0.7,0.3]] {
            let s=scene.render_rotated(&w,0.25e-9,Rotation::new(angles),&fft,None);
            let integral=mean(&s)*(64.0*w.g.dx).powi(2);
            assert!((integral/(count as f64*vint(79))-1.0).abs()<2e-6);
        }
        let amor=Part { shape:Shape::Box([-1e-9;3],[1e-9;3]),mat:Material::amorphous(&[(6,1e29)]) };
        let all=atoms_of(&amor,7,[-1e-9;3],[1e-9;3],None,&[]).to_vec();
        let lo=[-0.7e-9,-0.6e-9,-0.3e-9]; let hi=[0.8e-9,0.9e-9,0.5e-9];
        let crop=atoms_of(&amor,7,lo,hi,None,&[]).to_vec();
        let expected:Vec<_>=all.into_iter().filter(|(_,p)|(0..3).all(|i|p[i]>=lo[i]&&p[i]<hi[i])).collect();
        assert!(!crop.is_empty()); assert_eq!(crop,expected);
    }

    #[test]
    fn atoms_render_without_hidden_blur() {
        // One Au atom at 16 sub-pixel offsets: the slice spectrum averages to the analytic projected potential
        // c fe(k) e^(-B k^2 / 4) out to the band's tapered edge (an uncorrected bilinear splat loses ~28 % there).
        let (n, dx) = (64, 0.05e-9);
        let (g, fft, c) = (Grid { n, dx }, Fft2::new(n), H * H / TAU_ME_QE);
        let mut bins = [(0.0, 0.0); 4];
        for k in 0..16 {
            let o = [(k % 4) as f64 / 4.0 + 0.1, (k / 4) as f64 / 4.0 + 0.05];
            let part = Part { shape: Shape::Box([-1e-10; 3], [1e-10; 3]), mat: Material::crystal(cubic(1e-6), vec![(79, [0.0; 3])]) };
            let scene = Scene { parts: vec![part], ..film(1e-9) };
            let w = Window { x0: -(n as f64 / 2.0 + o[0]) * dx, y0: -(n as f64 / 2.0 + o[1]) * dx, g };
            let s = scene.render(&w, 0.25e-9, &fft);
            let mut v: Vec<C32> = (0..n * n).map(|i| C32::new(s.v.iter().map(|x| x[i]).sum(), 0.0)).collect();
            fft.forward(&mut v);
            for (i, a) in v.iter().enumerate() {
                let (kx, ky) = (g.freq(i % n), g.freq(i / n));
                let (q, f) = (kx.hypot(ky), kx.hypot(ky) / (BAND * g.kmax()));
                if q == 0.0 || f > 1.0 { continue; }
                let want = C64::from_polar(c * fe(79, q) * (-DW_B * q * q / 4.0).exp() * taper(f) / (dx * dx), TAU * (kx * (w.x0 + 0.5 * dx) + ky * (w.y0 + 0.5 * dx)));
                let b = &mut bins[((f * 4.0) as usize).min(3)];
                *b = (b.0 + (C64::new(a.re as f64, a.im as f64) / want).re, b.1 + 1.0);
            }
        }
        for (i, b) in bins.iter().enumerate() { assert!((b.0 / b.1 - 1.0).abs() < 0.01, "band quarter {i}: {:.4}", b.0 / b.1); }
    }

    #[test]
    fn amorphous_structure_shapes_the_potential_spectrum() {
        // Same tile-seeded atoms with and without short-range order: the spectrum ratio is S(q), whose first
        // amorphous-carbon peak (the 2.13 A ring) is 1.6; crystals ignore it.
        let (n, dx) = (128, 0.04e-9);
        let (g, fft) = (Grid { n, dx }, Fft2::new(n));
        let spectrum = |mat: Material| {
            let scene = Scene { parts: vec![Part { shape: Shape::Box([-1e-6, -1e-6, 0.0], [1e-6, 1e-6, 2e-9]), mat }], ..film(1e-9) };
            let s = scene.render(&Window { x0: 0.0, y0: 0.0, g }, 0.25e-9, &fft);
            let mut v: Vec<C32> = (0..n * n).map(|i| C32::new(s.v.iter().map(|x| x[i]).sum(), 0.0)).collect();
            fft.forward(&mut v);
            v.iter().map(|c| c.norm_sqr() as f64).collect::<Vec<_>>()
        };
        let ring = |a: &[f64], b: &[f64], k: f64| {
            let near: Vec<usize> = (1..n * n).filter(|&i| (g.freq(i % n).hypot(g.freq(i / n)) / k - 1.0).abs() < 0.03).collect();
            near.iter().map(|&i| a[i]).sum::<f64>() / near.iter().map(|&i| b[i]).sum::<f64>()
        };
        let (plain, ordered) = (spectrum(Material::amorphous(&[(6, 1e29)])), spectrum(Material::amorphous(&[(6, 1e29)]).structure(&AMORPHOUS_CARBON)));
        assert!((ring(&ordered, &plain, 1.0 / 2.13e-10) / 1.6 - 1.0).abs() < 0.02, "{}", ring(&ordered, &plain, 1.0 / 2.13e-10));
        assert!((ring(&ordered, &plain, 1.0 / 5e-10) - 1.0).abs() < 0.01);
        let si = || zincblende(14, 14, 0.5431e-9);
        assert_eq!(spectrum(si()), spectrum(si().structure(&AMORPHOUS_CARBON)));
    }

    /// Monolayer 2H-MoS2 (a = 0.316 nm, S-S 0.312 nm) in the z = 0..0.5 nm slab; S has a surface barrier.
    pub(crate) fn mos2(es: f64) -> Material {
        let cell = [[0.316e-9, 0.0, 0.0], [-0.158e-9, 0.27368e-9, 0.0], [0.0, 0.0, 1e-9]];
        let ko = knockon::Params { barrier: vec![(16, es)], debye: 600.0, vacancy: 0.0, sp2: false, excited: vec![] };
        Material { ko: Some(Arc::new(ko)), ..Material::crystal(cell, vec![(42, [1.0 / 3.0, 2.0 / 3.0, 0.25]), (16, [2.0 / 3.0, 1.0 / 3.0, 0.094]), (16, [2.0 / 3.0, 1.0 / 3.0, 0.406])]) }
    }

    #[test]
    fn mos2_loses_exit_face_sulfur_first_and_never_molybdenum() {
        // Beam along +z, 1e6 e/A^2: the exit-face S (z = 0.41 nm) has nothing ahead; the entrance-face S sits right
        // behind it and can only follow once it is gone; Mo (Tmax 9 eV at 300 kV) has no barrier entry and stays.
        let part = Part { shape: Shape::Box([-4e-9, -4e-9, 0.0], [4e-9, 4e-9, 0.5e-9]), mat: mos2(6.9) };
        let (lo, hi) = ([-3e-9, -3e-9, 0.0], [3e-9, 3e-9, 0.5e-9]);
        let count = |a: &[(u8, [f64; 3])]| [a.iter().filter(|q| q.0 == 42).count(), a.iter().filter(|q| q.0 == 16 && q.1[2] < 0.2e-9).count(), a.iter().filter(|q| q.0 == 16 && q.1[2] > 0.3e-9).count()];
        let n0 = count(&atoms_of(&part, 0, lo, hi, None, &[]));
        let mut left = vec![];
        for (i, kv) in [60e3, 80e3, 120e3, 300e3].into_iter().enumerate() {
            let ex = Exposure { id: 900 + i as u64, beam: [0.0, 0.0, 1.0], temperature: 293.0, trapped: Box::new(|_, _| 0.0), fluence: Box::new(move |_, _| vec![(kv, 1e26)]) };
            let n = count(&atoms_of(&part, 0, lo, hi, Some(&ex), &[]));
            eprintln!("{} kV: Mo {}/{}, entrance S {}/{}, exit S {}/{}", kv / 1e3, n[0], n0[0], n[1], n0[1], n[2], n0[2]);
            assert_eq!(n[0], n0[0]);
            left.push([n[1] as f64 / n0[1] as f64, n[2] as f64 / n0[2] as f64]);
        }
        // Ground state only (no excited channel here): ~2 b at 80 kV, ~90 b at 120 kV, ~160 b at 300 kV.
        assert!(left[0][1] == 1.0 && (0.95..1.0).contains(&left[1][1]) && left[2][1] < 0.6 && left[3][1] < 0.3 && left[3][0] < 0.9, "{left:?}");
        assert!(left.iter().all(|f| 1.0 - f[0] <= 1.0 - f[1]), "entrance S only after exit S: {left:?}");
    }

    #[test]
    fn carbon_film_is_eaten_from_its_exit_face() {
        // 2 nm amorphous carbon, ~75 b per exit-face atom at 300 kV: 1e6 e/A^2 takes about one layer, 1e8 the whole
        // film (a hole), from the exit face inwards.
        let part = Part { shape: Shape::Box([-3e-9, -3e-9, 0.0], [3e-9, 3e-9, 2e-9]), mat: Material { ko: knockon::Params::preset("a-c").map(Arc::new), ..Material::amorphous(&[(6, 1e29)]) } };
        let (lo, hi) = ([-2e-9, -2e-9, 0.0], [2e-9, 2e-9, 2e-9]);
        let n0 = atoms_of(&part, 0, lo, hi, None, &[]).len() as f64;
        let left = |e: f64, id: u64| {
            let ex = Exposure { id, beam: [0.0, 0.0, 1.0], temperature: 293.0, trapped: Box::new(|_, _| 0.0), fluence: Box::new(move |_, _| vec![(300e3, e * 1e20)]) };
            let a = atoms_of(&part, 0, lo, hi, Some(&ex), &[]);
            (a.len() as f64 / n0, a.iter().map(|q| q.1[2]).fold(0.0, f64::max))
        };
        let (one, top1) = left(1e6, 801);
        let (all, _) = left(1e8, 802);
        eprintln!("left after 1e6: {one:.3} (top at {:.2} nm), after 1e8: {all:.3}", top1 * 1e9);
        assert!((0.88..0.97).contains(&one) && (top1 - 2e-9).abs() < 0.1e-9 && all < 0.01, "{one} {all}");
    }

    #[test]
    fn holey_film_has_its_open_area() {
        // 1 um holes at 1.4 um pitch remove pi 0.25 / 1.96 = 40 % of the film, in continuum and in atoms.
        let mut s = film(3e-9);
        s.parts[0].shape = Shape::Holey(Box::new(s.parts[0].shape.clone()), 500e-9, 1400e-9);
        let w = Window { x0: -700e-9, y0: -700e-9, g: Grid { n: 140, dx: 10e-9 } };
        let v = mean(&s.render(&w, 1e-9, &Fft2::new(140))) / (s.parts[0].mat.mip() * 3e-9);
        assert!((v - (1.0 - PI * 0.25 / 1.96)).abs() < 0.01, "{v}");
        assert!(!s.parts[0].shape.inside([0.0, 0.0, 1e-9]) && s.parts[0].shape.inside([700e-9, 0.0, 1e-9]));
    }

    #[test]
    fn atomic_and_continuum_potentials_add_in_shared_slices() {
        let mut scene=film(0.5e-9); let w=Window { x0:0.0,y0:0.0,g:Grid { n:32,dx:0.1e-9 } }; let fft=Fft2::new(32);
        let atom=mean(&scene.render(&w,0.25e-9,&fft));
        let mut support=scene.parts[0].clone(); support.mat.atomistic=false;
        let continuum=support.mat.mip()*0.5e-9;
        scene.parts.push(support);
        assert!((mean(&scene.render(&w,0.25e-9,&fft))/(atom+continuum)-1.0).abs()<1e-6);
    }

    #[test]
    fn scattering_factors_match_tables() {
        // fe(0) (A): C 2.51, Au ~10.6 (Lobato / Kirkland); C elastic mfp at 200 kV ~ 200 nm.
        assert!((fe(6, 0.0) / 2.51e-10 - 1.0).abs() < 0.02);
        assert!((vint(6) / 1.2e-28 - 1.0).abs() < 0.02);
        let mfp = 1.0 / (1e29 * sigma_out(6, 0.0, 200e3));
        assert!((150e-9..300e-9).contains(&mfp), "{mfp}");
        assert!(sigma_out(79, 10e-3, 200e3) < sigma_out(79, 0.0, 200e3));
    }

    #[test]
    fn lod_is_contrast_consistent() {
        // Same window, coarse continuum vs fine atoms: equal mean projected potential and density.
        let sc = film(5e-9);
        let n = 64;
        let fine = Window { x0: 0.0, y0: 0.0, g: Grid { n, dx: 0.2e-9 } };
        let coarse = Window { g: Grid { n, dx: 0.3e-9 }, ..fine };
        let (a, b) = (sc.render(&fine, 0.5e-9, &Fft2::new(n)), sc.render(&coarse, 0.5e-9, &Fft2::new(n)));
        assert!((mean(&a) / mean(&b) - 1.0).abs() < 0.05, "{} vs {}", mean(&a), mean(&b));
        assert!((mean(&b) / 5e-9 / 12.0 - 1.0).abs() < 0.05); // MIP ~ 12 V
        let r = |s: &Slices| s.rho[0].map.iter().map(|&x| x as f64).sum::<f64>() / (n * n) as f64;
        assert!((r(&a) / r(&b) - 1.0).abs() < 0.05 && a.rho[0].atoms && !b.rho[0].atoms);
    }

    #[test]
    fn extinction_distances_match_tables() {
        // Hirsch et al. at 100 kV: Au(111) 18.3 nm, Si(220) 75.7 nm; x (lambda gamma)_100 / (lambda gamma)_200 = 1.27.
        let xi = |m: &Material, g: f64| reflections(m.lattice.as_ref().unwrap(), 200e3, g * 1.01).iter().filter(|r| (dot(r.0, r.0).sqrt() / g - 1.0).abs() < 1e-3).map(|r| r.1).fold(f64::MAX, f64::min);
        let au = xi(&fcc(79, 0.4078e-9), 3f64.sqrt() / 0.4078e-9);
        let si = xi(&zincblende(14, 14, 0.5431e-9), 8f64.sqrt() / 0.5431e-9);
        assert!((18e-9..32e-9).contains(&au), "{au}");
        assert!((85e-9..110e-9).contains(&si), "{si}");
    }

    #[test]
    fn silicon_110_has_4_atoms_per_cell() {
        let si = zincblende(14, 14, 0.5431e-9).zone([1.0, 1.0, 0.0]);
        let a = 0.5431e-9;
        let (lx, ly, lz) = (a / 2f64.sqrt(), a, a / 2f64.sqrt());
        let n = lattice_points(si.lattice.as_ref().unwrap(), [0.0; 3], [10.0 * lx, 10.0 * ly, 10.0 * lz]).len();
        assert_eq!(n, 4000);
    }

    #[test]
    fn multislice_matches_phase_object_when_thin_and_is_unitary() {
        let n = 128;
        let fft = Fft2::new(n);
        let w = Window { x0: 0.0, y0: 0.0, g: Grid { n, dx: 0.1e-9 } };
        let s = film(1e-9).render(&w, 0.5e-9, &fft);
        let (a, b) = (phase_object(&s, 300e3, [0.0; 2], &fft), multislice(&s, 300e3, [0.0; 2], &fft));
        let err = a.iter().zip(&b).map(|(x, y)| (x - y).norm_sqr()).sum::<f32>() / (n * n) as f32;
        let norm = b.iter().map(|x| x.norm_sqr()).sum::<f32>() / (n * n) as f32;
        assert!(err < 1e-3, "{err}");
        assert!((norm - 1.0).abs() < 0.02, "{norm}");
    }

    #[test]
    fn fib_lamella_has_oxide_and_damage_on_both_faces() {
        let s = presets::si_device();
        assert_eq!(s.zrange(), (0.0, 40e-9));
        let at = |x: f64, z: f64| s.parts.iter().find(|p| p.shape.inside([x, 0.0, z])).map(|p| (p.mat.lattice.is_some(), p.mat.species.iter().map(|q| q.0).collect::<Vec<_>>()));
        for x in [-1e-6, 10e-9, 1e-6] {
            for z in [0.5e-9, 39.5e-9] { assert_eq!(at(x, z), Some((false, vec![14, 8])), "oxide at x {x}, z {z}"); }
            for z in [2e-9, 38e-9] { assert_eq!(at(x, z), Some((false, vec![14, 31])), "damage at x {x}, z {z}"); }
            assert!(at(x, 20e-9).is_some_and(|m| m.0), "crystal inside at x {x}");
        }
    }

    #[test]
    fn biological_section_has_its_stated_thickness() {
        let scene = presets::neuron(1);
        let (lo, hi) = scene.zrange();
        assert_eq!(lo, 0.0);
        assert!((hi - 70e-9).abs() < 1e-20);
        assert!(scene.parts.iter().all(|p| !p.shape.inside([0.0, 0.0, 80e-9])));
    }

    #[test]
    fn a_region_renders_alike_through_any_window() {
        // Au particles on carbon through two windows 50 px apart: where they overlap the projected potentials agree
        // (a sharp band edge made every atom ring across the window: 1.4 % at 143 px).
        let scene = presets::au_np(1);
        let (n, dx, s) = (160usize, 0.028e-9, 50usize);
        let fft = Fft2::new(n);
        let proj = |x0: f64| {
            let sl = scene.render_rotated(&Window { x0, y0: -2.24e-9, g: Grid { n, dx } }, 0.25e-9, Rotation::default(), &fft, None);
            (0..n * n).map(|i| sl.v.iter().map(|v| v[i] as f64).sum()).collect::<Vec<f64>>()
        };
        let (a, b) = (proj(-2.24e-9), proj(-2.24e-9 + s as f64 * dx));
        let at = |y: usize, x: usize| (a[y * n + x + s], b[y * n + x]);
        let (d, t): (f64, f64) = (30..n - 30).flat_map(|y| (30..n - s - 30).map(move |x| (y, x))).map(|(y, x)| { let (u, v) = at(y, x); ((u - v).powi(2), u * u) }).fold((0.0, 0.0), |p, q| (p.0 + q.0, p.1 + q.1));
        assert!((d / t).sqrt() < 1e-3, "{:e}", (d / t).sqrt());
    }

    #[test]
    fn graphene_sites_follow_the_tilt() {
        // A flat sheet in the specimen plane: inside it, beam . normal is the tilt's cosine and the azimuth from the
        // nearest bond lies within 0..60 degrees (0 when the beam's in-plane part runs along a bond).
        let (a, c) = (0.246e-9, 0.142e-9);
        let atoms: Vec<(u8, [f64; 3])> = (0..400).flat_map(|i| {
            let o = [(i % 20) as f64 * a + (i / 20) as f64 * a / 2.0, (i / 20) as f64 * a * 3f64.sqrt() / 2.0];
            [(6, [o[0], o[1], 0.0]), (6, [o[0], o[1] + c, 0.0])]
        }).collect();
        for (t, az) in [(0.0, 0.0), (PI / 3.0, PI / 2.0), (PI / 4.0, 0.3)] {
            let beam = [t.sin() * az.cos(), t.sin() * az.sin(), t.cos()];
            let sites = sheet_sites(&atoms, beam);
            let inner: Vec<_> = sites.iter().zip(&atoms).enumerate().filter(|(_, (_, a))| (1e-9..3e-9).contains(&a.1[0]) && (1e-9..3e-9).contains(&a.1[1])).map(|(i, (s, _))| (i % 2, *s)).collect();
            assert!(!inner.is_empty() && inner.iter().all(|(_, s)| (s.cos - t.cos()).abs() < 1e-9 && (-1e-9..=PI / 3.0 + 1e-9).contains(&s.delta)), "{t}: {:?}", inner[0]);
            // One sublattice bonds along +y (and -30, -150 degrees), the other along -y: a beam leaning along +y meets
            // the first's bond end on, and falls between two of the second's.
            if az == PI / 2.0 {
                assert!(inner.iter().all(|&(b, s)| (s.delta - b as f64 * PI / 3.0).abs() < 1e-3), "{:?}", &inner[..2]);
            }
        }
    }

    #[test]
    fn crystal_layers_on_slice_planes_each_fill_one_slice() {
        // Au [001], one atomic layer per slice (dz = a / 2), the layers on the planes: rounding must not drop a layer
        // into its neighbour or lose it at a chunk boundary.
        let a = 0.4078e-9;
        let scene = Scene { parts: vec![Part { shape: Shape::Box([-1e-6, -1e-6, 0.0], [1e-6, 1e-6, 24.75 * a]), mat: fcc(79, a) }], ..Default::default() };
        let (w, fft) = (Window { x0: 0.0, y0: 0.0, g: Grid { n: 32, dx: 4.0 * a / 32.0 } }, Fft2::new(32));
        let (dz, rot) = (a / 2.0, Rotation::default());
        let total = scene.slice_span(&w, dz, rot).1;
        let sums: Vec<f64> = (0..total).step_by(8).flat_map(|k| scene.render_chunk(&w, dz, rot, &fft, (k, (k + 8).min(total)), w.g.dx, None).v).map(|v| v.iter().map(|&x| x as f64).sum()).collect();
        let full = sums.iter().cloned().fold(0.0, f64::max);
        assert!(sums.iter().all(|&x| (x / full - 1.0).abs() < 1e-3), "{} slices, sums {sums:?}", sums.len());
    }

    #[test]
    fn tilted_projection_matches_weak_phase_multislice() {
        // Also detail near the band edge (21 / 64 per px) under shifts of up to half a pixel: no interpolation blur.
        let g = Grid { n: 64, dx: 1e-9 };
        let mut s = film(1e-9).render(&Window { x0: 0.0, y0: 0.0, g }, 1e-9, &Fft2::new(64));
        for (f, tilt) in [(1.0, [0.013, -0.009]), (21.0, [0.067, 0.0])] {
            s.v = (0..8).map(|j| (0..4096).map(|i| (0.01 / sigma(200e3) * (TAU * (f * (i % 64) as f64 / 64.0 + j as f64 / 8.0)).sin()) as f32).collect()).collect();
            let (p, m) = (phase_object(&s, 200e3, tilt, &Fft2::new(64)), multislice(&s, 200e3, tilt, &Fft2::new(64)));
            let err = p.iter().zip(m).map(|(a, b)| (a - b).norm_sqr()).sum::<f32>() / 4096.0;
            assert!(err.sqrt() < 2e-4, "{f} per window: {err}");
        }
    }
}
