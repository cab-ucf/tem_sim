//! Sample files: TOML in nm, so instructors add specimens without touching Rust.
//! One shape (`box`, `ball`, `shell`, `tube`) and one material per `[[part]]`; see `samples/*.toml`.
use crate::*;
use serde::Deserialize;
use std::path::Path;

const NM: f64 = 1e-9;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    name: String,
    /// nm of hydrocarbon per e/A^2 without the cold trap.
    #[serde(default)]
    contam: f64,
    /// Holder temperature (K).
    #[serde(default = "room")]
    temperature: f64,
    #[serde(default)]
    part: Vec<P>,
    /// Nanotube fields (see `cnt::Spec`); the scenario seed reshuffles them (another grid of the same sample).
    #[serde(default)]
    cnt: Vec<crate::cnt::Spec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct P {
    #[serde(rename = "box")]
    bx: Option<[[f64; 3]; 2]>,
    ball: Option<([f64; 3], f64)>,
    shell: Option<([f64; 3], f64, f64)>,
    tube: Option<([f64; 2], f64, f64, [f64; 2])>,
    /// [[Z, atoms/nm^3], ...]
    amorphous: Option<Vec<(u8, f64)>>,
    continuum: Option<Vec<(u8, f64)>>,
    /// [Z, a nm]
    fcc: Option<(u8, f64)>,
    diamond: Option<(u8, f64)>,
    zincblende: Option<(u8, u8, f64)>,
    rocksalt: Option<(u8, u8, f64)>,
    /// cell rows in nm, basis [Z, fx, fy, fz]
    crystal: Option<Crystal>,
    zone: Option<[f64; 3]>,
    /// Amorphous short-range order: "carbon" or "ice".
    structure: Option<String>,
    /// Round holes [radius, pitch] nm on a square lattice through the origin (holey carbon).
    holes: Option<[f64; 2]>,
    /// Knock-on: "graphene", "mos2", "a-c" or `{ barrier = [[Z, Es eV], ...], debye = K, vacancy = eV, sp2 = bool }`
    /// (see `knockon::Params`).
    knock_on: Option<Named<crate::knockon::Params>>,
    /// Ionization damage: "resin", "protein", "ice" or a table (see `radiolysis::Params`).
    radiolysis: Option<Named<crate::radiolysis::Params>>,
    /// Magnetization: `{ ms = A/m, texture = "x" | "y" | "stripes" | "vortex", period = nm, wall = nm }`.
    magnet: Option<crate::magnet::Magnet>,
    repeat: Option<Repeat>,
}

/// A calibrated material by name, or the parameters themselves.
#[derive(Deserialize)]
#[serde(untagged)]
enum Named<T> {
    Name(String),
    Table(T),
}

impl<T: Clone> Named<T> {
    fn get(&self, preset: impl Fn(&str) -> Option<T>) -> Result<T, String> {
        match self {
            Named::Table(t) => Ok(t.clone()),
            Named::Name(n) => preset(n).ok_or_else(|| format!("unknown preset {n:?}")),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Crystal {
    cell: [[f64; 3]; 3],
    basis: Vec<(u8, f64, f64, f64)>,
}

/// n copies at random xy offsets inside `xy` (nm); balls/shells get radii in `r`, resting on their bottom.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Repeat {
    n: usize,
    xy: [[f64; 2]; 2],
    r: Option<[f64; 2]>,
    #[serde(default)]
    zones: Vec<[f64; 3]>,
    #[serde(default)]
    seed: u64,
}

fn room() -> f64 {
    293.0
}

fn nm3(v: &[(u8, f64)]) -> Vec<(u8, f64)> {
    v.iter().map(|&(z, n)| (z, n * 1e27)).collect()
}

pub fn parse(src: &str) -> Result<Scene, String> {
    parse_seeded(src, 0)
}

/// As [`parse`], with nanotube fields reseeded by `seed`.
pub fn parse_seeded(src: &str, seed: u64) -> Result<Scene, String> {
    let f: File = toml::from_str(src).map_err(|e| e.to_string())?;
    let v = |a: [f64; 3]| a.map(|x| x * NM);
    let mut parts = vec![];
    for (i, p) in f.part.iter().enumerate() {
        let err = |w: &str| format!("part {}: {w}", i + 1);
        let shapes: Vec<Shape> = [
            p.bx.map(|[a, b]| Shape::Box(v(a), v(b))),
            p.ball.map(|(c, r)| Shape::Ball(v(c), r * NM)),
            p.shell.map(|(c, r, w)| Shape::Shell(v(c), r * NM, w * NM)),
            p.tube.map(|(c, r, w, z)| Shape::Tube(c.map(|x| x * NM), r * NM, w * NM, z.map(|x| x * NM))),
        ].into_iter().flatten().collect();
        let mats: Vec<Material> = [
            p.amorphous.as_deref().map(|s| Material::amorphous(&nm3(s))),
            p.continuum.as_deref().map(|s| Material::continuum(&nm3(s))),
            p.fcc.map(|(z, a)| fcc(z, a * NM)),
            p.diamond.map(|(z, a)| zincblende(z, z, a * NM)),
            p.zincblende.map(|(z1, z2, a)| zincblende(z1, z2, a * NM)),
            p.rocksalt.map(|(z1, z2, a)| rocksalt(z1, z2, a * NM)),
            p.crystal.as_ref().map(|c| Material::crystal(c.cell.map(v), c.basis.iter().map(|&(z, x, y, w)| (z, [x, y, w])).collect())),
        ].into_iter().flatten().collect();
        let ([shape], [mat]) = (shapes.as_slice(), mats.as_slice()) else { return Err(err("needs exactly one shape and one material")) };
        let holed = p.holes.map(|[r, pitch]| Shape::Holey(Box::new(shape.clone()), r * NM, pitch * NM));
        let shape = holed.as_ref().unwrap_or(shape);
        let mat = p.zone.map_or(mat.clone(), |z| mat.clone().zone(z));
        let radiolysis = p.radiolysis.as_ref().map(|r| r.get(crate::radiolysis::Params::preset)).transpose().map_err(|e| err(&e))?;
        let ko = p.knock_on.as_ref().map(|k| k.get(crate::knockon::Params::preset)).transpose().map_err(|e| err(&e))?;
        let mat = Material { ko: ko.map(Arc::new), radiolysis: radiolysis.map(Arc::new), magnet: p.magnet.clone().map(Arc::new), ..mat };
        let mat = match p.structure.as_deref() {
            None => mat,
            Some("carbon") => mat.structure(&AMORPHOUS_CARBON),
            Some("ice") => mat.structure(&VITREOUS_ICE),
            Some(o) => return Err(err(&format!("unknown structure {o:?} (carbon, ice)"))),
        };
        let Some(rep) = &p.repeat else {
            parts.push(Part { shape: crate::faceted(shape.clone(), &mat, i as u64), mat });
            continue;
        };
        let mut rng = Rng(rep.seed ^ i as u64);
        for k in 0..rep.n {
            let o = [0, 1].map(|d| (rep.xy[0][d] + rng.f64() * (rep.xy[1][d] - rep.xy[0][d])) * NM);
            let r = rep.r.map(|[a, b]| (a + rng.f64() * (b - a)) * NM);
            let mv = |c: [f64; 3], r0: f64, r1: f64| [c[0] + o[0], c[1] + o[1], c[2] - r0 + r1];
            let shape = match (shape, r) {
                (Shape::Ball(c, r0), Some(r1)) => Shape::Ball(mv(*c, *r0, r1), r1),
                (Shape::Shell(c, r0, w), Some(r1)) => Shape::Shell(mv(*c, *r0, r1), r1, *w),
                (Shape::Ball(c, r0), None) => Shape::Ball(mv(*c, 0.0, 0.0), *r0),
                (Shape::Shell(c, r0, w), None) => Shape::Shell(mv(*c, 0.0, 0.0), *r0, *w),
                (Shape::Box(a, b), _) => Shape::Box(mv(*a, 0.0, 0.0), mv(*b, 0.0, 0.0)),
                (Shape::Tube(c, r0, w, z), _) => Shape::Tube([c[0] + o[0], c[1] + o[1]], *r0, *w, *z),
                (Shape::Rod(a, b, ri, ro, n), _) => Shape::Rod(mv(*a, 0.0, 0.0), mv(*b, 0.0, 0.0), *ri, *ro, *n),
                (Shape::Holey(..), _) => return Err("holes cannot be repeated".into()),
                (Shape::ClipZ(..) | Shape::Half(..), _) => return Err("section clipping is only available in built-in specimens".into()),
            };
            let mat = if rep.zones.is_empty() { mat.clone() } else { mat.clone().zone(rep.zones[k % rep.zones.len()]) };
            parts.push(Part { shape: crate::faceted(shape, &mat, rep.seed ^ (i as u64) << 32 ^ k as u64), mat });
        }
    }
    Ok(Scene { name: f.name, parts, contam: f.contam * 1e-29, temperature: f.temperature, fields: f.cnt.into_iter().map(|mut c| {
        c.seed ^= seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        std::sync::Arc::new(crate::cnt::Field::new(c))
    }).collect(), phonon: None, atoms_max: f64::INFINITY })
}

/// Course presets, then every `*.toml` in `dir` (sorted). Bad files are reported, not fatal.
pub fn library(seed: u64, dir: &Path) -> (Vec<Scene>, Vec<String>) {
    let mut out: Vec<Scene> = presets::NAMES.iter().filter_map(|n| presets::by_name(n, seed)).collect();
    let mut errs = vec![];
    let mut files: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "toml")).collect();
    files.sort();
    for p in files {
        match std::fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|s| parse_seeded(&s, seed)) {
            Ok(s) => out.push(s),
            Err(e) => errs.push(format!("{}: {e}", p.display())),
        }
    }
    (out, errs)
}

#[cfg(test)]
mod tests {
    #[test]
    fn shipped_samples_parse() {
        let (lib, errs) = super::library(0, &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../samples"));
        assert!(errs.is_empty(), "{errs:?}");
        assert!(lib.len() > super::presets::NAMES.len());
    }
}
