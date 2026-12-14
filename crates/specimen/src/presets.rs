//! Course specimens. Each is a few lines of shapes x materials; add new ones the same way.
use crate::*;

const NM: f64 = 1e-9;
const UM: f64 = 1e-6;

pub const NAMES: &[&str] = &["a-c", "au-np", "si-device", "neuron", "cryo", "fibroblast", "fibroblast-rt"];

pub fn by_name(name: &str, seed: u64) -> Option<Scene> {
    Some(match name {
        "a-c" => carbon_film(20.0 * NM),
        "au-np" => au_np(seed),
        "si-device" => si_device(),
        "neuron" => neuron(seed),
        "cryo" => cryo(seed),
        "fibroblast" => fibroblast(seed, true),
        "fibroblast-rt" => fibroblast(seed, false),
        _ => return None,
    })
}

fn slab(lo: [f64; 3], hi: [f64; 3], mat: Material) -> Part {
    Part { shape: Shape::Box(lo, hi), mat }
}
/// Evaporated carbon; surface atoms leave above the sublimation energy (`knockon`).
fn carbon() -> Material {
    Material { ko: knockon::Params::preset("a-c").map(Arc::new), ..Material::amorphous(&[(6, 1.0e29)]).structure(&AMORPHOUS_CARBON) }
}

/// Thon rings, astigmatism, focus: the calibration target of every TEM.
pub fn carbon_film(t: f64) -> Scene {
    Scene { name: "a-c".into(), parts: vec![slab([-5.0 * UM, -5.0 * UM, 0.0], [5.0 * UM, 5.0 * UM, t], carbon())], contam: 2e-33, ..Default::default() }
}

/// Faceted Au nanoparticles (2-8 nm radius, random zones) on 10 nm a-C: search, focus, lattice fringes, ring SAED.
pub fn au_np(seed: u64) -> Scene {
    let mut r = Rng(seed);
    let zones = [[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 1.0, 1.0]];
    let mut s = carbon_film(10.0 * NM);
    for k in 0..400 {
        let rad = (2.0 + 6.0 * r.f64()) * NM;
        let c = if k == 0 { [0.0, 0.0] } else { [(r.f64() - 0.5) * 6.0 * UM, (r.f64() - 0.5) * 6.0 * UM] };
        let mat = fcc(79, 0.4078 * NM).zone(zones[k % 4]);
        s.parts.push(Part { shape: crate::faceted(Shape::Ball([c[0], c[1], 10.0 * NM + rad], rad), &mat, seed ^ k as u64), mat });
    }
    Scene { name: "au-np".into(), ..s }
}

/// FIB cross-section of a high-k gate stack: Si[110] | SiO2 | HfO2 | TiN[100] | poly-Si[111], 40 nm thick. Like a real
/// lamella after a low-kV final polish, each face carries 1 nm of native oxide over 2.5 nm of amorphous, Ga-implanted
/// silicon (30 kV milling alone leaves ~20-25 nm), which lowers lattice-fringe contrast and adds an amorphous halo.
pub fn si_device() -> Scene {
    let (t, y, ox, dmg) = (40.0 * NM, 5.0 * UM, 1.0 * NM, 2.5 * NM);
    let (z0, z1) = (ox + dmg, t - ox - dmg);
    let layer = |x0: f64, x1: f64, m: Material| slab([x0, -y, z0], [x1, y, z1], m);
    let face = |a: f64, b: f64, m: Material| slab([-5.0 * UM, -y, a], [5.0 * UM, y, b], m);
    let si = |z: [f64; 3]| zincblende(14, 14, 0.5431 * NM).zone(z);
    let (oxide, damaged) = (Material::amorphous(&[(14, 2.2e28), (8, 4.4e28)]), Material::amorphous(&[(14, 4.9e28), (31, 1.0e27)]));
    Scene {
        name: "si-device".into(),
        parts: vec![
            layer(-5.0 * UM, 0.0, si([1.0, 1.0, 0.0])),
            layer(0.0, 1.5 * NM, oxide.clone()),
            layer(1.5 * NM, 4.0 * NM, Material::amorphous(&[(72, 2.8e28), (8, 5.6e28)])),
            layer(4.0 * NM, 20.0 * NM, rocksalt(22, 7, 0.424 * NM)),
            layer(20.0 * NM, 5.0 * UM, si([1.0, 1.0, 1.0])),
            face(0.0, ox, oxide.clone()),
            face(ox, z0, damaged.clone()),
            face(z1, t - ox, damaged),
            face(t - ox, t, oxide),
        ],
        contam: 2e-33,
        ..Default::default()
    }
}

/// 70 nm epoxy section (C, O, H), OsO4/uranyl stained: myelinated axons, microtubules, synapse, vesicles, mitochondria.
pub fn neuron(seed: u64) -> Scene {
    let mut r = Rng(seed);
    let t = 70.0 * NM;
    let chem = Some(Arc::new(crate::radiolysis::Params::resin()));
    let resin = Material { radiolysis: chem.clone(), ..Material::amorphous(&[(6, 5.0e28), (8, 1.0e28), (1, 5.0e28)]) };
    let stain = Material { radiolysis: chem, ..Material::continuum(&[(6, 6e28), (76, 3e27), (92, 1.5e27)]) };
    let tube = |c: [f64; 2], rad: f64, w: f64| Part { shape: Shape::Tube(c, rad, w, [0.0, t]), mat: stain.clone() };
    let mut p = vec![slab([-6.0 * UM, -6.0 * UM, 0.0], [6.0 * UM, 6.0 * UM, t], resin)];
    let mut u = |s: f64| (r.f64() - 0.5) * s;
    for k in 0..14 {
        let (c, rad) = ([u(8.0 * UM), u(8.0 * UM)], (0.3 + 0.6 * (u(1.0) + 0.5)) * UM);
        p.push(tube(c, rad, 7.0 * NM));
        if k % 2 == 0 {
            (1..=10).for_each(|m| p.push(tube(c, rad + m as f64 * 12.0 * NM, 4.0 * NM))); // myelin, 12 nm period
        }
        for _ in 0..12 {
            let (a, d) = (u(std::f64::consts::TAU), (u(1.0) + 0.5) * 0.8 * rad);
            p.push(tube([c[0] + d * a.cos(), c[1] + d * a.sin()], 12.0 * NM, 5.0 * NM)); // microtubules
        }
    }
    let (sc, sr) = ([1.5 * UM, -1.0 * UM], 0.6 * UM); // presynaptic terminal
    p.push(tube(sc, sr, 7.0 * NM));
    for _ in 0..120 {
        let (a, d) = (u(std::f64::consts::TAU), (u(1.0) + 0.5) * 0.9 * sr);
        p.push(Part { shape: Shape::Shell([sc[0] + d * a.cos(), sc[1] + d * a.sin(), t / 2.0], 20.0 * NM, 5.0 * NM), mat: stain.clone() });
    }
    for _ in 0..6 {
        let (c, rad) = ([u(8.0 * UM), u(8.0 * UM)], (0.15 + 0.1 * (u(1.0) + 0.5)) * UM);
        p.push(Part { shape: Shape::Shell([c[0], c[1], t / 2.0], rad, 8.0 * NM), mat: stain.clone() });
        (0..5).for_each(|i| p.push(tube([c[0] + (i as f64 - 2.0) * rad / 3.0, c[1]], rad / 5.0, 6.0 * NM))); // cristae
    }
    let parts = p.into_iter().map(|p| Part { shape: Shape::ClipZ(Box::new(p.shape), [0.0, t]), mat: p.mat }).collect();
    Scene { name: "neuron".into(), parts, contam: 2e-33, ..Default::default() }
}

/// Vitreous ice with liposomes and proteins: weak phase, needs defocus, dose-limited.
/// Inclusions are continuum excess potential over ice (~ +3 V).
pub fn cryo(seed: u64) -> Scene {
    let mut r = Rng(seed);
    let t = 100.0 * NM;
    let ice = Material { radiolysis: Some(Arc::new(crate::radiolysis::Params::ice())), ..Material::amorphous(&[(8, 3.1e28), (1, 6.2e28)]).structure(&VITREOUS_ICE) };
    let excess = Material { radiolysis: Some(Arc::new(crate::radiolysis::Params::protein())), ..Material::continuum(&[(6, 2.5e28)]) };
    let mut p = vec![slab([-4.0 * UM, -4.0 * UM, 0.0], [4.0 * UM, 4.0 * UM, t], ice)];
    let mut u = |s: f64| (r.f64() - 0.5) * s;
    for k in 0..3000 {
        let c = if k == 0 { [0.0, 0.0] } else { [u(6.0 * UM), u(6.0 * UM)] };
        let shape = if k % 5 == 0 {
            let rad = (20.0 + 30.0 * (u(1.0) + 0.5)) * NM;
            Shape::Shell([c[0], c[1], t / 2.0], rad, 4.0 * NM)
        } else {
            Shape::Ball([c[0], c[1], t / 2.0 + u(60.0 * NM)], (4.0 + 4.0 * (u(1.0) + 0.5)) * NM)
        };
        p.push(Part { shape, mat: excess.clone() });
    }
    Scene { name: "cryo".into(), parts: p, temperature: 93.0, ..Default::default() }
}

/// A fibroblast: a 150 nm cryo-FIB lamella (vitreous, 93 K) or a 70 nm stained resin section (room temperature).
/// Nucleus (chromatin, envelope), mitochondria with cristae, stress fibres (actin bundles) and microtubules in the
/// section plane, ribosomes, vesicles. Damage is the materials' own: protein and ice radiolysis when cold (gas,
/// bubbles), resin mass loss when warm.
pub fn fibroblast(seed: u64, cold: bool) -> Scene {
    let mut r = Rng(seed ^ 0xf1b);
    let t = if cold { 150.0 * NM } else { 70.0 * NM };
    let chem = |p: radiolysis::Params| Some(Arc::new(p));
    let (matrix, protein, chromatin, membrane) = if cold {
        let ice = Material { radiolysis: chem(radiolysis::Params::ice()), ..Material::amorphous(&[(8, 3.1e28), (1, 6.2e28)]).structure(&VITREOUS_ICE) };
        // Excess over the ice they displace (~ +3 V), with protein's N and S and DNA's P.
        let ex = |c: f64, p: f64| Material { radiolysis: chem(radiolysis::Params::protein()), ..Material::continuum(&[(6, c), (7, 0.25 * c), (16, 0.01 * c), (15, p)]) };
        (ice, ex(2.0e28, 0.0), ex(2.6e28, 2e27), ex(2.5e28, 1e27))
    } else {
        let resin = Material { radiolysis: chem(radiolysis::Params::resin()), ..Material::amorphous(&[(6, 5.0e28), (8, 1.0e28), (1, 5.0e28)]) };
        let st = |os: f64, u: f64| Material { radiolysis: chem(radiolysis::Params::resin()), ..Material::continuum(&[(6, 6e28), (7, 1e28), (76, os), (92, u)]) };
        (resin, st(5e26, 5e26), st(1e27, 2.5e27), st(3e27, 1.5e27))
    };
    let mut u = |s: f64| (r.f64() - 0.5) * s;
    let mid = t / 2.0;
    let mut p = vec![slab([-8.0 * UM, -8.0 * UM, 0.0], [8.0 * UM, 8.0 * UM, t], matrix)];
    let mut add = |shape: Shape, mat: &Material| p.push(Part { shape: Shape::ClipZ(Box::new(shape), [0.0, t]), mat: mat.clone() });
    // Nucleus: chromatin clumps inside a double envelope.
    let nc = [-3.0 * UM, 1.5 * UM];
    add(Shape::Shell([nc[0], nc[1], mid], 3.0 * UM, 8.0 * NM), &membrane);
    add(Shape::Shell([nc[0], nc[1], mid], 3.04 * UM, 8.0 * NM), &membrane);
    for _ in 0..400 {
        let (a, d) = (u(std::f64::consts::TAU), (u(1.0) + 0.5).sqrt() * 2.8 * UM);
        add(Shape::Ball([nc[0] + d * a.cos(), nc[1] + d * a.sin(), mid + u(t)], (30.0 + 40.0 * (u(1.0) + 0.5)) * NM), &chromatin);
    }
    for _ in 0..8 {
        let (c, rad) = ([2.0 * UM + u(4.0 * UM), u(8.0 * UM)], (0.25 + 0.15 * (u(1.0) + 0.5)) * UM);
        add(Shape::Shell([c[0], c[1], mid], rad, 7.0 * NM), &membrane);
        add(Shape::Shell([c[0], c[1], mid], rad - 15.0 * NM, 7.0 * NM), &membrane);
        (0..6).for_each(|i| add(Shape::Tube([c[0] + (i as f64 - 2.5) * rad / 3.5, c[1]], rad / 6.0, 6.0 * NM, [0.0, t]), &membrane));
    }
    // Stress fibres along ~x; microtubules any way, both in the section plane.
    for k in 0..90 {
        let fibre = k < 30;
        let (a, l, c) = (if fibre { u(0.3) } else { u(std::f64::consts::PI) }, (2.0 + 4.0 * (u(1.0) + 0.5)) * UM, [1.5 * UM + u(9.0 * UM), u(14.0 * UM)]);
        let (dx, dy) = (a.cos() * l / 2.0, a.sin() * l / 2.0);
        let z = mid + u(t / 2.0);
        let (ri, ro) = if fibre { (0.0, (15.0 + 25.0 * (u(1.0) + 0.5)) * NM) } else { (7.5 * NM, 12.5 * NM) };
        add(Shape::rod([c[0] - dx, c[1] - dy, z], [c[0] + dx, c[1] + dy, z], ri, ro), &protein);
    }
    for k in 0..4000 {
        let c = [u(16.0 * UM), u(16.0 * UM), mid + u(t - 40.0 * NM)];
        add(if k % 20 == 0 { Shape::Shell(c, (30.0 + 30.0 * (u(1.0) + 0.5)) * NM, 6.0 * NM) } else { Shape::Ball(c, 12.5 * NM) }, if k % 20 == 0 { &membrane } else { &protein });
    }
    let name = if cold { "fibroblast" } else { "fibroblast-rt" };
    Scene { name: name.into(), parts: p, contam: if cold { 0.0 } else { 2e-33 }, temperature: if cold { 93.0 } else { 293.0 }, ..Default::default() }
}
