//! Ionization damage (radiolysis): what the beam's inelastic events do to a material.
//! Physics in: damage per electron follows the inelastic cross section (1.64x more per electron at 100 than at
//! 300 keV by `sigma_in`; measured 1.57 +- 0.03, the stopping power would give 1.75; Peet et al. 2019), so a material's
//! chemistry is stated at 300 kV and carried to any voltage by `sigma_in`. Consequences out:
//! - at room temperature the volatile share of each element leaves, at its measured characteristic exposure
//!   (N before O before C; Egerton 2004, Aronova et al. 2010): mass loss, lighter contrast;
//! - below 170 K the same takes `cryo` times the exposure (fragments are caged; 3-100x, Egerton 2004), and the
//!   gas (H2) stays in the matrix, leaking out over `escape` seconds (diffusion: bubbling needs ~3x the dose when
//!   exposures are 10 min rather than 10 s apart; Cheng et al. 2014). Past a supersaturation it nucleates bubbles
//!   whose radius follows from the gas each holds at the Laplace pressure 2 gamma / r. Bubbles stay once formed.
use crate::{Exposure, Part, sigma_in};
use serde::Deserialize;
use twin_core::Rng;

const KB: f64 = 1.380_649e-23;
/// Below this (K) fragments and gas are trapped.
pub const CRYO: f64 = 170.0;

/// A material's radiation chemistry: `radiolysis = "protein"` (see `preset`) or a table of these fields.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// [Z, volatile share, room-temperature exposure (e/A^2 at 300 kV) that takes 1 - 1/e of it].
    #[serde(default)]
    pub volatile: Vec<(u8, f64, f64)>,
    /// Cold, the losses need this many times the exposure.
    #[serde(default = "one")]
    pub cryo: f64,
    /// H2 per atom per e/A^2 at 300 kV; H2 per atom at which bubbles nucleate; seconds for the H2 to leak out.
    #[serde(default)]
    pub gas: f64,
    #[serde(default)]
    pub nucleate: f64,
    #[serde(default = "forever")]
    pub escape: f64,
    /// Nucleation sites (nm^-3) and the matrix's surface energy (J m^-2).
    #[serde(default = "sites")]
    pub sites: f64,
    #[serde(default = "gamma")]
    pub gamma: f64,
}

fn one() -> f64 {
    1.0
}
fn forever() -> f64 {
    f64::INFINITY
}
fn sites() -> f64 {
    1.25e-4
}
fn gamma() -> f64 {
    0.2
}

/// Exposure (e m^-2) at 300 kV doing what `fluence` ((V, e m^-2) per voltage) did.
pub fn at_300kv(fluence: &[(f64, f64)]) -> f64 {
    fluence.iter().map(|&(kv, f)| f * sigma_in(6, kv) / sigma_in(6, 300e3)).sum()
}

impl Params {
    /// Embedded epoxy (Epon), 300 kV, room temperature, fitted (`calibrated`) to Aronova et al. 2010: oxygen goes
    /// at 54 e/A^2, 25 -> 9 at.%; ~30 % of the mass by 68 e/A^2, 40 % in the end; N and P stay. Cold: x8, PMMA's
    /// oxygen (Egerton 2013).
    pub fn resin() -> Self {
        let c = |k: &str| crate::calibrated("resin", k);
        Params { volatile: vec![(1, c("h_share"), c("h_dose")), (8, c("o_share"), 54.0), (6, c("c_share"), c("c_dose"))], cryo: 8.0, ..Self::inert() }
    }
    /// Protein, membranes, cytoplasm: loses mass like resin when warm; cold, H2 (G ~ 0.5 per 100 eV, which sets the
    /// bubbles' size) nucleating bubbles at the onset exposure and leaking out over the escape time fitted to Cheng
    /// et al. 2014 (third 17 e/A^2 exposure 10 s apart, ~3x the dose 10 min apart) and Wu et al. 2012 (~50 e/A^2).
    pub fn protein() -> Self {
        let (gas, c) = (7e-4, |k: &str| crate::calibrated("bubbling", k));
        Params { gas, nucleate: gas * c("dstar"), escape: c("escape"), ..Self::resin() }
    }
    /// Vitreous ice: little H2 (G(H2) ~ 0.45 warm, less cold), so pure ice bubbles only far beyond protein.
    pub fn ice() -> Self {
        Params { gas: 7e-5, ..Self::protein() }
    }
    fn inert() -> Self {
        Params { volatile: vec![], cryo: 1.0, gas: 0.0, nucleate: 0.0, escape: forever(), sites: sites(), gamma: gamma() }
    }
    pub fn preset(name: &str) -> Option<Self> {
        Some(match name {
            "resin" => Self::resin(),
            "protein" => Self::protein(),
            "ice" => Self::ice(),
            _ => return None,
        })
    }

    /// Fraction of element z left after `fluence` at `t` K.
    pub fn kept(&self, z: u8, fluence: &[(f64, f64)], t: f64) -> f64 {
        let Some(&(_, share, d)) = self.volatile.iter().find(|v| v.0 == z) else { return 1.0 };
        let d = d * 1e20 * if t < CRYO { self.cryo } else { 1.0 };
        1.0 - share * (1.0 - (-at_300kv(fluence) / d).exp())
    }

    /// Bubble radius (m) at a nucleation site, given the most H2 (as 300 kV e m^-2) the matrix has held there and
    /// its atom density (m^-3): the excess over nucleation gathers at the site, (4/3) pi r^3 (2 gamma / r) = N k T.
    pub fn bubble(&self, trapped: f64, atoms: f64, t: f64) -> f64 {
        if t >= CRYO || self.gas <= 0.0 {
            return 0.0;
        }
        let excess = (self.gas * trapped / 1e20 - self.nucleate).max(0.0) * atoms / (self.sites * 1e27);
        (3.0 * excess * KB * t / (8.0 * std::f64::consts::PI * self.gamma)).sqrt()
    }
}

/// Bubbles of a part in the specimen-frame box [lo, hi): (centre, radius), whole bubbles inside the part, at least
/// `min` across. Sites sit one per cell of a jittered cubic lattice (`sites` per nm^3), seeded by part and cell.
pub fn bubbles(p: &Part, id: u64, lo: [f64; 3], hi: [f64; 3], ex: &Exposure, min: f64) -> Vec<([f64; 3], f64)> {
    let (Some(r), true) = (&p.mat.radiolysis, ex.temperature < CRYO) else { return vec![] };
    if r.gas <= 0.0 {
        return vec![];
    }
    let atoms: f64 = p.mat.species.iter().map(|s| s.1).sum();
    let s = r.sites.powf(-1.0 / 3.0) * 1e-9;
    let (b0, b1) = p.shape.bbox();
    let c = |x: f64| (x / s).floor() as i64;
    let mut out = vec![];
    for cy in c(lo[1])..=c(hi[1]) {
        for cx in c(lo[0])..=c(hi[0]) {
            let trapped = (ex.trapped)((cx as f64 + 0.5) * s, (cy as f64 + 0.5) * s);
            if r.bubble(trapped, atoms, ex.temperature) <= (min / 2.0).max(0.0) {
                continue;
            }
            for cz in c(b0[2].max(lo[2]))..=c(b1[2].min(hi[2])) {
                let mut g = Rng::hash(id ^ (cz as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15), cx, cy);
                let q = [cx, cy, cz].map(|k| (k as f64 + g.f64()) * s);
                let rad = r.bubble((ex.trapped)(q[0], q[1]), atoms, ex.temperature);
                let inside = (0..6).all(|k| p.shape.inside(std::array::from_fn(|d| q[d] + if d == k / 2 { if k % 2 == 0 { rad } else { -rad } } else { 0.0 })));
                if rad > 0.0 && rad >= min / 2.0 && inside && (0..3).all(|d| q[d] >= lo[d] && q[d] < hi[d]) {
                    out.push((q, rad));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn damage_per_electron_follows_the_inelastic_cross_section() {
        // 100 vs 300 keV: 1.57 +- 0.03 measured (Peet et al. 2019).
        let r = sigma_in(6, 100e3) / sigma_in(6, 300e3);
        assert!((1.5..1.7).contains(&r), "{r}");
        // Epon at room temperature (Aronova et al. 2010; mass: C 72 %, O 20 %, H 8 %): ~30 % of the mass gone by
        // 68 e/A^2, 40 % in the end, oxygen 25 -> ~9 at.% of C + O.
        let p = Params::resin();
        let mass = |e: f64| { let f = [(300e3, e * 1e20)]; 72.0 * p.kept(6, &f, 293.0) + 20.0 * p.kept(8, &f, 293.0) + 8.0 * p.kept(1, &f, 293.0) };
        let end = [(300e3, 1e24)];
        let (c, o) = (0.75 * p.kept(6, &end, 293.0), 0.25 * p.kept(8, &end, 293.0));
        assert!((25.0..35.0).contains(&(100.0 - mass(68.0))) && (36.0..44.0).contains(&(100.0 - mass(1e4))), "{} {}", 100.0 - mass(68.0), 100.0 - mass(1e4));
        assert!((0.07..0.12).contains(&(o / (c + o))), "O {:.3}", o / (c + o));
        assert!(p.kept(8, &[(300e3, 68e20)], 90.0) > 0.85, "cold keeps oxygen");
    }

    #[test]
    fn bubbles_form_in_cold_protein_inside_its_volume() {
        use crate::{Material, Shape};
        let part = Part { shape: Shape::Box([-50e-9, -50e-9, 0.0], [50e-9, 50e-9, 60e-9]), mat: Material { radiolysis: Some(std::sync::Arc::new(Params::protein())), ..Material::continuum(&[(6, 2.5e28), (1, 4e28), (8, 8e27), (7, 7e27)]) } };
        let ex = |e: f64, t: f64| Exposure { id: 1, beam: [0.0, 0.0, 1.0], temperature: t, trapped: Box::new(move |_, _| e * 1e20), fluence: Box::new(move |_, _| vec![(300e3, e * 1e20)]) };
        let count = |e: f64, t: f64| bubbles(&part, 3, [-40e-9, -40e-9, -1.0], [40e-9, 40e-9, 1.0], &ex(e, t), 0.0);
        assert!(count(40.0, 90.0).is_empty() && count(300.0, 293.0).is_empty());
        let b = count(300.0, 90.0);
        assert!(!b.is_empty() && b.iter().all(|(c, r)| c[2] - r >= 0.0 && c[2] + r <= 60e-9), "{} bubbles", b.len());
    }

    #[test]
    fn bubbles_need_cold_and_a_supersaturation_and_grow_with_dose() {
        let p = Params::protein();
        let r = |e: f64, t: f64| p.bubble(e * 1e20, 1e29, t);
        assert_eq!(r(50.0, 293.0), 0.0);
        assert_eq!(r(50.0, 90.0), 0.0);
        assert!(r(150.0, 90.0) > 2e-9 && r(300.0, 90.0) > r(150.0, 90.0) && r(300.0, 90.0) < 30e-9, "{} {}", r(150.0, 90.0), r(300.0, 90.0));
    }
}
