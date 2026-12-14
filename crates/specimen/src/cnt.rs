//! Carbon nanotubes rolled from graphene by chirality (n, m), and fields of them lying on a support film,
//! generated per tile from a seed so a whole grid can be explored. Damage is the knock-on physics of
//! `knockon` applied atom by atom to the dose each atom has received.
use crate::{AMORPHOUS_CARBON, Material, Part, Shape, fcc, knockon};
use serde::Deserialize;
use std::{
    collections::HashMap,
    f64::consts::PI,
    sync::{Arc, Mutex},
};
use twin_core::Rng;

/// Graphene lattice constant and the van der Waals spacing between walls and between tubes (m).
pub const A: f64 = 0.246e-9;
pub const GAP: f64 = 0.34e-9;
/// Graphite number density (m^-3): a 0.34 nm wall carries graphene's 38.2 atoms/nm^2.
pub const GRAPHITE: f64 = 1.133e29;
const S3: f64 = 1.732_050_807_568_877_2;
const A1: [f64; 2] = [A * S3 / 2.0, A / 2.0];
const A2: [f64; 2] = [A * S3 / 2.0, -A / 2.0];
const NM: f64 = 1e-9;
/// Where each wall is cut to unroll it: off every lattice row, so no atom sits on the seam twice.
const SEAM: f64 = 1.414_213_562e-3 * A;

pub fn diameter((n, m): (u32, u32)) -> f64 {
    A * ((n * n + n * m + m * m) as f64).sqrt() / PI
}

/// The chirality nearest to diameter `d` at chiral angle `theta` (0 zigzag .. pi/6 armchair).
pub fn chirality(d: f64, theta: f64) -> (u32, u32) {
    let r = 2.0 * theta.tan() / (S3 - theta.tan());
    let n = PI * d / A / (1.0 + r + r * r).sqrt();
    ((n.round() as u32).max(1), (n * r).round() as u32)
}

#[derive(Clone, Debug)]
pub struct Tube {
    pub id: u64,
    /// The whole tube this is a segment of (a bent tube is a chain of mitred segments), and its length (m).
    pub strand: u64,
    pub length: f64,
    /// Axis end points (m) and the normals of the end planes.
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub ends: [[f64; 3]; 2],
    /// Chiralities, outermost wall first.
    pub walls: Vec<(u32, u32)>,
    /// Rotation of the lattice about the axis (rad).
    pub twist: f64,
    /// Bundle it belongs to (0: none).
    pub bundle: u64,
}

/// A wall atom: position, lattice key (wall, i, j, sublattice), and how the beam meets it.
#[derive(Clone, Copy, Debug)]
pub struct WallAtom {
    pub p: [f64; 3],
    pub key: (u16, i32, i32, u8),
    pub site: knockon::Site,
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
fn d2(p: [f64; 2], q: [f64; 2]) -> f64 {
    p[0] * q[0] + p[1] * q[1]
}

/// One wall's unrolled lattice: circumference direction c, axis direction t (both in the graphene plane).
struct Wall {
    cl: f64,
    r: f64,
    /// (a1, a2, basis) . c and . t
    c: [f64; 3],
    t: [f64; 3],
    /// Bond directions from an A site, angles in the (c, t) frame.
    bonds: [f64; 3],
}

impl Wall {
    fn new((n, m): (u32, u32)) -> Self {
        let cv = [n as f64 * A1[0] + m as f64 * A2[0], n as f64 * A1[1] + m as f64 * A2[1]];
        let cl = cv[0].hypot(cv[1]);
        let (ch, th) = ([cv[0] / cl, cv[1] / cl], [-cv[1] / cl, cv[0] / cl]);
        let b = [(A1[0] + A2[0]) / 3.0, (A1[1] + A2[1]) / 3.0];
        let bonds = [b, [b[0] - A1[0], b[1] - A1[1]], [b[0] - A2[0], b[1] - A2[1]]].map(|v| d2(v, th).atan2(d2(v, ch)));
        Self { cl, r: cl / (2.0 * PI), c: [d2(A1, ch), d2(A2, ch), d2(b, ch)], t: [d2(A1, th), d2(A2, th), d2(b, th)], bonds }
    }
}

impl Tube {
    fn axis(&self) -> ([f64; 3], f64) {
        let d = [0, 1, 2].map(|k| self.b[k] - self.a[k]);
        let l = dot(d, d).sqrt();
        (d.map(|x| x / l), l)
    }
    pub fn outer(&self) -> f64 {
        diameter(self.walls[0])
    }
    pub fn inner(&self) -> f64 {
        diameter(*self.walls.last().unwrap())
    }
    /// The solid this tube occupies: walls 0.34 nm thick.
    pub fn shape(&self) -> Shape {
        let (ro, ri) = (self.outer() / 2.0 + GAP / 2.0, (self.inner() / 2.0 - GAP / 2.0).max(0.0));
        Shape::Rod(self.a, self.b, ri, ro, self.ends)
    }
    /// That solid at graphite density, its atoms the rolled walls.
    pub fn part(self: &Arc<Self>) -> Part {
        Part { shape: self.shape(), mat: Material { tube: Some(self.clone()), ..Material::amorphous(&[(6, GRAPHITE)]) } }
    }

    /// Wall atoms inside the box [lo, hi), with the beam (unit vector, specimen frame) for knock-on geometry.
    /// Wall atoms as knock-on targets: sp2 carbon at `temperature`, keyed by tube and lattice site.
    pub fn targets(&self, atoms: &[WallAtom], temperature: f64) -> Vec<knockon::Target> {
        let key = |w: &WallAtom| Rng::hash(self.id, w.key.0 as i64 * 1_000_003 + w.key.1 as i64, (w.key.2 as i64) << 1 | w.key.3 as i64).u64();
        let sp = Some(knockon::Species::sp2(temperature));
        atoms.iter().map(|w| knockon::Target { p: w.p, sp, site: w.site, key: key(w) }).collect()
    }

    pub fn atoms(&self, lo: [f64; 3], hi: [f64; 3], beam: [f64; 3]) -> Vec<WallAtom> {
        let (u, len) = self.axis();
        let e1 = if u[2].abs() < 0.99 { norm([-u[2] * u[0], -u[2] * u[1], 1.0 - u[2] * u[2]]) } else { norm(cross(u, [0.0, 1.0, 0.0])) };
        let e2 = cross(u, e1);
        let ts: Vec<f64> = (0..8).map(|k| dot([0, 1, 2].map(|d| if k >> d & 1 == 0 { lo[d] } else { hi[d] } - self.a[d]), u)).collect();
        // Mitred ends reach past the axis ends by up to r tan(angle); the end planes cut there.
        let e = self.outer() / 2.0 * self.ends.iter().map(|&n| (dot(n, u).powi(-2) - 1.0).max(0.0).sqrt()).fold(0.0, f64::max);
        let (y0, y1) = (ts.iter().cloned().fold(f64::MAX, f64::min).max(-e), ts.iter().cloned().fold(f64::MIN, f64::max).min(len + e));
        let cut = |p: [f64; 3]| dot([0, 1, 2].map(|d| p[d] - self.a[d]), self.ends[0]) < 0.0 || dot([0, 1, 2].map(|d| p[d] - self.b[d]), self.ends[1]) >= 0.0;
        let mut out = vec![];
        if y1 <= y0 {
            return out;
        }
        for (k, &ch) in self.walls.iter().enumerate() {
            let w = Wall::new(ch);
            let curv = 7.0 * (0.41e-9 / (2.0 * w.r)).powi(2);
            let (out_free, in_free) = (k == 0, k + 1 == self.walls.len());
            let det = w.c[0] * w.t[1] - w.c[1] * w.t[0];
            let ij = |x: f64, y: f64| [(w.t[1] * x - w.c[1] * y) / det, (-w.t[0] * x + w.c[0] * y) / det];
            let corners = [ij(SEAM, y0), ij(w.cl + SEAM, y0), ij(SEAM, y1), ij(w.cl + SEAM, y1)];
            let (imin, imax) = (corners.iter().map(|c| c[0]).fold(f64::MAX, f64::min).floor() as i32 - 1, corners.iter().map(|c| c[0]).fold(f64::MIN, f64::max).ceil() as i32 + 1);
            for i in imin..=imax {
                for s in 0..2u8 {
                    let (bx, by) = (s as f64 * w.c[2], s as f64 * w.t[2]);
                    let (xa, ya) = (i as f64 * w.c[0] + bx, i as f64 * w.t[0] + by);
                    // c[1] > 0 and t[1] < 0 for every chirality (a2 lies 30-60 deg from c, 120-150 deg from t).
                    let jlo = ((SEAM - xa) / w.c[1]).ceil().max(((y1 - ya) / w.t[1]).ceil()) as i32;
                    let jhi = ((w.cl + SEAM - xa) / w.c[1]).ceil().min(((y0 - ya) / w.t[1]).floor() + 1.0) as i32;
                    for j in jlo..jhi {
                        let (x, y) = (xa + j as f64 * w.c[1], ya + j as f64 * w.t[1]);
                        if x < SEAM || x >= w.cl + SEAM || y < y0 || y >= y1 {
                            continue;
                        }
                        let phi = 2.0 * PI * x / w.cl + self.twist;
                        let (sp, cp) = phi.sin_cos();
                        let nrm = [0, 1, 2].map(|d| cp * e1[d] + sp * e2[d]);
                        let p = [0, 1, 2].map(|d| self.a[d] + y * u[d] + w.r * nrm[d]);
                        if (0..3).any(|d| p[d] < lo[d] || p[d] >= hi[d]) || cut(p) {
                            continue;
                        }
                        let circ = [0, 1, 2].map(|d| -sp * e1[d] + cp * e2[d]);
                        let az = dot(beam, u).atan2(dot(beam, circ)) - if s == 1 { PI } else { 0.0 };
                        let delta = w.bonds.iter().map(|g| (az - g).rem_euclid(2.0 * PI)).map(|d| d.min(2.0 * PI - d)).fold(PI, f64::min);
                        let site = knockon::Site { cos: dot(beam, nrm), delta, out_free, in_free, shift: curv };
                        out.push(WallAtom { p, key: (k as u16, i, j, s), site });
                    }
                }
            }
        }
        out
    }
}

/// A population of tubes: outer diameter lognormal (median nm, sigma), wall count uniform in [min, max] (fewer
/// if the tube is too thin), a fraction of objects being bundles of on average `bundle[1]` tubes. `weight`: share
/// of all tubes (not objects).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Kind {
    pub weight: f64,
    pub d: [f64; 2],
    pub walls: [u32; 2],
    #[serde(default)]
    pub bundle: [f64; 2],
    /// Persistence length (nm) of the path on the support (0: straight). Curvature wanders over a tenth of it.
    #[serde(default)]
    pub bend: f64,
}

/// Tubes dispersed on a support: objects (tubes or bundles) per um^2, modulated by a clumping field (sigma of
/// ln density, correlation length um), lying flat on the support top `z` (nm) in random directions, lengths
/// lognormal (median nm, sigma), centres inside `area` (nm).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    #[serde(default)]
    pub seed: u64,
    pub area: [[f64; 2]; 2],
    pub z: f64,
    pub density: f64,
    #[serde(default)]
    pub clump: [f64; 2],
    pub length: [f64; 2],
    pub kind: Vec<Kind>,
    /// Growth catalyst left inside capped tube tips: [Z, fcc lattice constant nm, share of tubes]. Other ends are broken.
    #[serde(default)]
    pub catalyst: Option<(u8, f64, f64)>,
    /// Amorphous carbon lumps on the walls and on broken ends: [per um of tube, median radius nm].
    #[serde(default)]
    pub soot: [f64; 2],
}

/// A field of tubes, generated per 2 um tile on demand (cached).
#[derive(Debug)]
pub struct Field {
    pub spec: Spec,
    cache: Cache,
}

/// A tile's tubes and what sits on them (catalyst, shells, soot).
type Tile = (Vec<Arc<Tube>>, Vec<Part>);

#[derive(Default)]
struct Cache(Mutex<HashMap<(i64, i64), Arc<Tile>>>);
impl std::fmt::Debug for Cache {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("Cache")
    }
}

const TILE: f64 = 2e-6;

fn lognormal(r: &mut Rng, [median, sigma]: [f64; 2]) -> f64 {
    median * (sigma * r.normal()).exp()
}

impl Field {
    pub fn new(spec: Spec) -> Self {
        Self { spec, cache: Cache::default() }
    }
    /// Longest object (m): lengths are capped at 4 medians.
    fn lmax(&self) -> f64 {
        4.0 * self.spec.length[0] * NM
    }
    /// Highest point above the support (m).
    pub fn zrange(&self) -> (f64, f64) {
        let dmax = self.spec.kind.iter().map(|k| k.d[0] * (3.0 * k.d[1]).exp() * (1.0 + 2.0 * k.bundle[1].max(1.0).sqrt())).fold(0.0, f64::max);
        (self.spec.z * NM, (self.spec.z + dmax + 1.0 + 8.0 * self.spec.soot[1]) * NM)
    }
    /// Smooth lognormal density modulation (mean ~1) at (x, y) m.
    fn clump(&self, x: f64, y: f64) -> f64 {
        let [s, l] = self.spec.clump;
        if s <= 0.0 || l <= 0.0 {
            return 1.0;
        }
        let (u, v) = (x / (l * 1e-6), y / (l * 1e-6));
        let (i, j) = (u.floor() as i64, v.floor() as i64);
        let g = |a: i64, b: i64| Rng::hash(self.spec.seed ^ 0xc1u64, a, b).normal();
        let sm = |t: f64| t * t * (3.0 - 2.0 * t);
        let (fu, fv) = (sm(u - i as f64), sm(v - j as f64));
        let val = (g(i, j) * (1.0 - fu) + g(i + 1, j) * fu) * (1.0 - fv) + (g(i, j + 1) * (1.0 - fu) + g(i + 1, j + 1) * fu) * fv;
        (s * val - s * s / 2.0).exp()
    }
    fn tile(&self, tx: i64, ty: i64) -> Arc<Tile> {
        let mut c = self.cache.0.lock().unwrap();
        if let Some(t) = c.get(&(tx, ty)) {
            return t.clone();
        }
        if c.len() > 4096 {
            c.clear();
        }
        let t = Arc::new(self.generate(tx, ty));
        c.insert((tx, ty), t.clone());
        t
    }
    fn generate(&self, tx: i64, ty: i64) -> Tile {
        let sp = &self.spec;
        let mut r = Rng::hash(sp.seed, tx, ty);
        let (x0, y0) = (tx as f64 * TILE, ty as f64 * TILE);
        let area = sp.area.map(|p| p.map(|v| v * NM));
        let density = sp.density * 1e12 * self.clump(x0 + TILE / 2.0, y0 + TILE / 2.0);
        // Objects per kind so that tube shares match the weights.
        let per = |k: &Kind| 1.0 - k.bundle[0] + k.bundle[0] * k.bundle[1].max(1.0);
        let ow: Vec<f64> = sp.kind.iter().map(|k| k.weight / per(k)).collect();
        let total: f64 = ow.iter().sum();
        let (mut out, mut extra) = (vec![], vec![]);
        for o in 0..r.poisson(density * TILE * TILE) as u64 {
            let c = [x0 + r.f64() * TILE, y0 + r.f64() * TILE];
            let (mut pick, mut k) = (r.f64() * total, 0);
            while k + 1 < ow.len() && pick > ow[k] {
                pick -= ow[k];
                k += 1;
            }
            let kind = &sp.kind[k];
            let len = lognormal(&mut r, sp.length).min(4.0 * sp.length[0]) * NM;
            let ang = r.f64() * 2.0 * PI;
            let nb = if r.f64() < kind.bundle[0] && kind.bundle[1] > 1.0 { (r.f64().max(1e-12).ln() / (1.0 - 1.0 / kind.bundle[1]).ln()).ceil().max(1.0) as usize } else { 1 };
            if c[0] < area[0][0] || c[0] > area[1][0] || c[1] < area[0][1] || c[1] > area[1][1] {
                continue;
            }
            let ds: Vec<f64> = (0..nb).map(|_| lognormal(&mut r, kind.d).max(0.4) * NM).collect();
            // Bundle: hexagonal close packing in the cross section, flat on the support.
            let pitch = ds.iter().cloned().fold(0.0, f64::max) + GAP;
            let mut hex: Vec<(f64, f64)> = (-6..=6).flat_map(|a| (-6..=6).map(move |b| (a as f64 + b as f64 / 2.0, b as f64 * S3 / 2.0))).collect();
            hex.sort_by(|p, q| (p.0.hypot(p.1)).total_cmp(&q.0.hypot(q.1)));
            let hex = &hex[..nb.min(hex.len())];
            let low = hex.iter().map(|h| h.1).fold(f64::MAX, f64::min);
            let path = path(&mut r, kind.bend * NM, len, ang);
            let bid = if nb > 1 { Rng::hash(sp.seed ^ 0xb0, tx, ty).u64() ^ o } else { 0 };
            for (t, (&d, &(hx, hy))) in ds.iter().zip(hex).enumerate() {
                let nw = r.f64();
                let maxw = 1 + ((d - 0.7 * NM) / (2.0 * GAP)).max(0.0) as u32;
                let walls = (kind.walls[0] + (nw * (kind.walls[1].saturating_sub(kind.walls[0]) + 1) as f64) as u32).min(kind.walls[1]).clamp(1, maxw);
                let walls: Vec<(u32, u32)> = (0..walls).map(|w| chirality(d - 2.0 * w as f64 * GAP, r.f64() * PI / 6.0)).collect();
                let (rad, rin) = (diameter(walls[0]) / 2.0, diameter(*walls.last().unwrap()) / 2.0);
                let (h, z) = (hx * pitch, sp.z * NM + (hy - low) * pitch + rad);
                let mut pts: Vec<([f64; 3], [f64; 3])> = path.iter().map(|&(j, n, cs)| ([c[0] + j[0] - n[1] * h / cs, c[1] + j[1] + n[0] * h / cs, z], [n[0], n[1], 0.0])).collect();
                let strand = Rng::hash(sp.seed ^ (o << 16) ^ t as u64, tx, ty).u64();
                let twist = r.f64() * 2.0 * PI;
                let seed = |k: u64| Rng::hash(strand, -1 - k as i64, 0).u64() | 1;
                // Tip growth: the catalyst stays in the tip, each wall closed over it in a hemispherical cap flush
                // with it (a sheet of graphene's atoms).
                let tip = sp.catalyst.filter(|c| r.f64() < c.2);
                if let Some((zc, lat, _)) = tip {
                    const SHEET: f64 = 0.12e-9;
                    const ZONES: [[f64; 3]; 4] = [[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 1.0, 1.0]];
                    let (e, n) = *pts.last().unwrap();
                    let rp = (rin - GAP / 2.0) * (0.8 + 0.2 * r.f64());
                    let zone = ZONES[(4.0 * r.f64()) as usize].map(|v| v + 0.03 * r.normal());
                    extra.push(Part { shape: Shape::Ball(e, rp), mat: fcc(zc, lat * NM).zone(zone) });
                    for (k, &w) in walls.iter().enumerate() {
                        let mat = Material { seed: seed(k as u64 + 1), ..Material::amorphous(&[(6, GRAPHITE * GAP / SHEET)]) };
                        extra.push(Part { shape: Shape::Half(Box::new(Shape::Shell(e, diameter(w) / 2.0, SHEET)), e, n), mat });
                    }
                }
                // Every other end is where the tube broke: an oblique cut (to 35 deg), amorphous carbon on its rim.
                for (i, k) in [0, pts.len() - 1].into_iter().enumerate().take(2 - tip.is_some() as usize) {
                    let (mut q, (e, n)) = (Rng(seed(90 + i as u64)), pts[k]);
                    let ((s, c), phi, rl) = ((1.2 * (q.f64() - 0.5)).sin_cos(), q.f64() * PI, sp.soot[1] * NM * (0.5 + q.f64()));
                    pts[k].1 = [c * n[0] - s * n[1], s * n[0] + c * n[1], 0.0];
                    if rl > 0.0 {
                        let mat = Material { seed: seed(92 + i as u64), ..Material::amorphous(&[(6, 1e29)]).structure(&AMORPHOUS_CARBON) };
                        extra.push(Part { shape: Shape::Ball([e[0] - n[1] * rad * phi.cos(), e[1] + n[0] * rad * phi.cos(), e[2] + rad * phi.sin()], rl), mat });
                    }
                }
                for (i, w) in pts.windows(2).enumerate() {
                    let id = if i == 0 { strand } else { Rng::hash(strand, i as i64, 0).u64() };
                    out.push(Arc::new(Tube { id, strand, length: len, a: w[0].0, b: w[1].0, ends: [w[0].1, w[1].1], walls: walls.clone(), twist, bundle: bid }));
                }
                for k in 0..if sp.soot[0] > 0.0 { r.poisson(sp.soot[0] * len * 1e6) as u64 } else { 0 } {
                    let w = &pts[(r.f64() * (pts.len() - 1) as f64) as usize..];
                    let (f, phi, rl) = (r.f64(), r.f64() * PI, lognormal(&mut r, [sp.soot[1], 0.4]) * NM);
                    let u = norm([0, 1, 2].map(|q| w[1].0[q] - w[0].0[q]));
                    let off = (rad + 0.5 * rl) * phi.cos();
                    let at = [w[0].0[0] + f * (w[1].0[0] - w[0].0[0]) - u[1] * off, w[0].0[1] + f * (w[1].0[1] - w[0].0[1]) + u[0] * off, z + (rad + 0.5 * rl) * phi.sin()];
                    let mat = Material { seed: seed(100 + k), ..Material::amorphous(&[(6, 1e29)]).structure(&AMORPHOUS_CARBON) };
                    extra.push(Part { shape: Shape::Ball(at, rl), mat });
                }
            }
        }
        (out, extra)
    }
    fn tiles(&self, lo: [f64; 2], hi: [f64; 2]) -> Vec<Arc<Tile>> {
        let h = self.lmax() / 2.0 + 0.1e-6;
        let t = |v: f64| (v / TILE).floor() as i64;
        (t(lo[1] - h)..=t(hi[1] + h)).flat_map(|ty| (t(lo[0] - h)..=t(hi[0] + h)).map(move |tx| (tx, ty))).map(|(tx, ty)| self.tile(tx, ty)).collect()
    }
    /// Tube segments whose bounding boxes meet [lo, hi] (specimen frame, m).
    pub fn tubes_in(&self, lo: [f64; 2], hi: [f64; 2]) -> Vec<Arc<Tube>> {
        self.tiles(lo, hi).iter().flat_map(|t| t.0.iter().filter(|t| meets(&t.shape(), lo, hi)).cloned().collect::<Vec<_>>()).collect()
    }
    /// Everything there to render: tube segments, then catalyst, shells and soot.
    pub fn parts_in(&self, lo: [f64; 2], hi: [f64; 2]) -> Vec<Part> {
        let extra = self.tiles(lo, hi).iter().flat_map(|t| t.1.iter().filter(|p| meets(&p.shape, lo, hi)).cloned().collect::<Vec<_>>()).collect::<Vec<_>>();
        self.tubes_in(lo, hi).iter().map(|t| t.part()).chain(extra).collect()
    }
}

fn meets(s: &Shape, lo: [f64; 2], hi: [f64; 2]) -> bool {
    let (bl, bh) = s.bbox();
    bl[0] <= hi[0] && bh[0] >= lo[0] && bl[1] <= hi[1] && bh[1] >= lo[1]
}

/// A path of length `len` (m) starting along `ang`, its middle at the origin: joints, with the unit normal of the
/// plane each segment end lies in (bisecting a bend) and that normal's cosine to the segment. Curvature is an
/// Ornstein-Uhlenbeck process over a tenth of the persistence length `lp`, so the heading diffuses as a worm-like
/// chain's beyond that; a segment turns ~2.5 deg. lp = 0: one straight segment, and no random draws.
fn path(r: &mut Rng, lp: f64, len: f64, ang: f64) -> Vec<([f64; 2], [f64; 2], f64)> {
    let ns = if lp > 0.0 { (50.0 * len / lp).ceil() as usize } else { 1 };
    let (s, xi) = (len / ns as f64, lp / 10.0);
    let (sk, rho) = ((2.0 * lp * xi).sqrt().recip(), (-s / xi).exp());
    let mut th = vec![ang];
    let mut k = if ns > 1 { sk * r.normal() } else { 0.0 };
    for _ in 1..ns {
        th.push(th.last().unwrap() + k * s);
        k = rho * k + sk * (1.0 - rho * rho).sqrt() * r.normal();
    }
    let d: Vec<[f64; 2]> = th.iter().map(|t| [t.cos(), t.sin()]).collect();
    let mut j = vec![[0.0; 2]];
    for v in &d {
        let p = *j.last().unwrap();
        j.push([p[0] + s * v[0], p[1] + s * v[1]]);
    }
    let m = [0, 1].map(|q| (j[ns / 2][q] + j[ns.div_ceil(2)][q]) / 2.0);
    (0..=ns).map(|i| {
        let (p, q) = (d[i.saturating_sub(1)], d[i.min(ns - 1)]);
        let n = [p[0] + q[0], p[1] + q[1]];
        let l = n[0].hypot(n[1]);
        let n = [n[0] / l, n[1] / l];
        ([j[i][0] - m[0], j[i][1] - m[1]], n, n[0] * q[0] + n[1] * q[1])
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chirality_sets_diameter_and_atom_count() {
        assert!((diameter((10, 10)) - 1.356e-9).abs() < 2e-12);
        assert_eq!(chirality(1.356e-9, PI / 6.0), (10, 10));
        assert_eq!(chirality(diameter((17, 0)), 0.0), (17, 0));
        // 40 nm of (10, 10): 2 atoms per graphene cell of 0.0524 nm^2 over the rolled area (to within one ring).
        let t = Tube { id: 1, a: [0.0, 0.0, 1e-9], b: [40e-9, 0.0, 1e-9], walls: vec![(10, 10)], twist: 0.3, bundle: 0, strand: 1, length: 0.0, ends: [[1.0, 0.0, 0.0]; 2] };
        let atoms = t.atoms([-1e-9, -5e-9, -5e-9], [41e-9, 5e-9, 5e-9], [0.0, 0.0, 1.0]);
        let want = PI * diameter((10, 10)) * 40e-9 / (S3 / 2.0 * A * A) * 2.0;
        assert!((atoms.len() as f64 - want).abs() <= 20.0, "{} vs {want}", atoms.len());
        // Every atom sits on the cylinder, and nearest neighbours are 0.142 nm apart.
        let r = diameter((10, 10)) / 2.0;
        assert!(atoms.iter().all(|a| ((a.p[1]).hypot(a.p[2] - 1e-9) - r).abs() < 1e-13));
        let mid: Vec<&WallAtom> = atoms.iter().filter(|a| (a.p[0] - 20e-9).abs() < 0.3e-9).collect();
        for a in &mid {
            let nn = atoms.iter().filter(|b| b.key != a.key).map(|b| dot([0, 1, 2].map(|d| a.p[d] - b.p[d]), [0, 1, 2].map(|d| a.p[d] - b.p[d])).sqrt()).fold(f64::MAX, f64::min);
            assert!((nn - 0.142e-9).abs() < 0.003e-9, "{nn}");
        }
    }

    #[test]
    fn beam_geometry_follows_the_wall() {
        // A tube along x seen down z: top and bottom atoms face the beam, side atoms are edge-on.
        let t = Tube { id: 1, a: [0.0, 0.0, 0.0], b: [5e-9, 0.0, 0.0], walls: vec![(10, 10), (5, 5)], twist: 0.0, bundle: 0, strand: 1, length: 0.0, ends: [[1.0, 0.0, 0.0]; 2] };
        let atoms = t.atoms([-1e-9; 3], [6e-9, 1e-9, 1e-9], [0.0, 0.0, 1.0]);
        let r = diameter((10, 10)) / 2.0;
        for a in atoms.iter().filter(|a| a.key.0 == 0) {
            let want = a.p[2] / r;
            assert!((a.site.cos - want).abs() < 1e-9 && a.site.out_free && !a.site.in_free);
        }
        assert!(atoms.iter().filter(|a| a.key.0 == 1).all(|a| !a.site.out_free && a.site.in_free && a.site.shift > 2.0));
    }

    #[test]
    fn a_field_reproduces_its_population() {
        let spec: Spec = toml::from_str(r#"
            seed = 3
            area = [[-20000, -20000], [20000, 20000]]
            z = 5
            density = 1.0
            length = [1000, 0.3]
            [[kind]]
            weight = 0.5
            d = [1.4, 0.1]
            walls = [1, 1]
            bundle = [0.5, 8]
            [[kind]]
            weight = 0.5
            d = [12, 0.2]
            walls = [4, 10]
        "#).unwrap();
        let f = Field::new(spec);
        let tubes = f.tubes_in([-19e-6, -19e-6], [19e-6, 19e-6]);
        let sw: Vec<f64> = tubes.iter().filter(|t| t.walls.len() == 1).map(|t| t.outer() * 1e9).collect();
        let mw: Vec<f64> = tubes.iter().filter(|t| t.walls.len() > 1).map(|t| t.outer() * 1e9).collect();
        let share = sw.len() as f64 / tubes.len() as f64;
        let gmean = |v: &[f64]| (v.iter().map(|x| x.ln()).sum::<f64>() / v.len() as f64).exp();
        eprintln!("{} tubes, SW share {share:.2}, medians {:.2} / {:.2} nm", tubes.len(), gmean(&sw), gmean(&mw));
        assert!((share - 0.5).abs() < 0.06 && (gmean(&sw) / 1.4 - 1.0).abs() < 0.03 && (gmean(&mw) / 12.0 - 1.0).abs() < 0.05);
        assert!(tubes.iter().all(|t| t.a[2] >= 5e-9 && t.walls.iter().all(|&c| diameter(c) > 0.6e-9)));
        // Tiles agree wherever they are asked from.
        let a = f.tubes_in([0.0, 0.0], [1e-6, 1e-6]).iter().map(|t| t.id).collect::<std::collections::BTreeSet<_>>();
        let b = Field::new(f.spec.clone()).tubes_in([-1e-6, -1e-6], [2e-6, 2e-6]).iter().map(|t| t.id).collect::<std::collections::BTreeSet<_>>();
        assert!(a.is_subset(&b) && !a.is_empty());
    }

    #[test]
    fn bent_tubes_join_without_gaps_or_overlaps() {
        let spec: Spec = toml::from_str(r#"
            area = [[-3000, -3000], [3000, 3000]]
            z = 0
            density = 0.3
            length = [1500, 0.3]
            [[kind]]
            weight = 1
            d = [15, 0.1]
            walls = [8, 12]
            bend = 300
        "#).unwrap();
        let segs = Field::new(spec).tubes_in([-1e-5; 2], [1e-5; 2]);
        let chain: Vec<_> = segs.iter().filter(|s| s.strand == segs[0].strand).collect();
        let turn = chain.windows(2).map(|w| dot(w[0].ends[0], w[1].ends[0]).acos()).sum::<f64>();
        assert!(chain.len() > 100 && turn > 1.0, "{} segments, {turn} rad", chain.len());
        // Just either side of each mitre plane, inside the wall shell: in exactly one segment.
        let (ri, ro) = (chain[0].inner() / 2.0, chain[0].outer() / 2.0);
        let mut r = Rng(7);
        for w in chain.windows(2) {
            let (j, n) = (w[0].b, w[0].ends[1]);
            let (u, _) = w[0].axis();
            for _ in 0..20 {
                let (rho, phi, s) = (ri + (ro - ri) * (0.05 + 0.9 * r.f64()), r.f64() * 2.0 * PI, (r.f64() - 0.5) * 2e-11);
                let x = rho * phi.cos() / dot(u, n);
                let p = [j[0] - n[1] * x + n[0] * s, j[1] + n[0] * x + n[1] * s, j[2] + rho * phi.sin()];
                assert_eq!(chain.iter().filter(|t| t.shape().inside(p)).count(), 1);
            }
        }
    }

    #[test]
    fn knock_on_takes_tops_and_bottoms_first_and_spares_80_kv() {
        // One (10, 10) tube lying along x, 1e6 e/A^2 at several voltages. Nothing below the threshold; at 120 kV
        // only atoms whose walls face the beam go; at 300 kV the side walls join in. Vacancies grow: removed atoms
        // have removed neighbours far more often than independent removals would.
        let t = Tube { id: 9, a: [0.0, 0.0, 0.0], b: [30e-9, 0.0, 0.0], walls: vec![(10, 10)], twist: 0.1, bundle: 0, strand: 9, length: 0.0, ends: [[1.0, 0.0, 0.0]; 2] };
        let atoms = t.atoms([-1e-9; 3], [31e-9, 1e-9, 1e-9], [0.0, 0.0, 1.0]);
        for kv in [80e3, 120e3, 300e3] {
            let gone = knockon::removed(&t.targets(&atoms, 293.0), knockon::ED_VACANCY, [0.0, 0.0, 1.0], &|_, _| vec![(kv, 1e26)]);
            let k = gone.iter().filter(|&&g| g).count();
            let face = |lo: f64, hi: f64| {
                let sel: Vec<usize> = (0..atoms.len()).filter(|&i| (lo..hi).contains(&atoms[i].site.cos.abs())).collect();
                sel.iter().filter(|&&i| gone[i]).count() as f64 / sel.len() as f64
            };
            let (top, side) = (face(0.9, 1.01), face(0.0, 0.3));
            eprintln!("{} kV: {k} of {} atoms gone; tops/bottoms {top:.3}, sides {side:.3}", kv / 1e3, atoms.len());
            // Removed atoms with a removed nearest neighbour, against independent removals (3 neighbours each).
            let near = |i: usize, j: usize| dot([0, 1, 2].map(|d| atoms[i].p[d] - atoms[j].p[d]), [0, 1, 2].map(|d| atoms[i].p[d] - atoms[j].p[d])) < (0.16e-9f64).powi(2);
            let gi: Vec<usize> = (0..atoms.len()).filter(|&i| gone[i]).collect();
            let paired = gi.iter().filter(|&&i| gi.iter().any(|&j| j != i && near(i, j))).count() as f64 / gi.len().max(1) as f64;
            let independent = 1.0 - (1.0 - k as f64 / atoms.len() as f64).powi(3);
            eprintln!("   paired {paired:.2} vs independent {independent:.2}");
            match kv as u32 {
                80_000 => assert_eq!(k, 0),
                120_000 => assert!(top > 0.04 && side < 0.1 * top && paired > 3.0 * independent),
                _ => assert!(side > 0.3 * top && top > 0.1),
            }
        }
    }
}

#[cfg(test)]
mod render {
    use super::*;
    use crate::{Rotation, Scene, Window};
    use tem_optics::{Fft2, Grid};
    #[test]
    fn tube_atoms_reach_the_slices() {
        let t = Arc::new(Tube { id: 1, a: [-20e-9, 0.0, 5e-9], b: [20e-9, 0.0, 5e-9], walls: vec![(10, 10)], twist: 0.0, bundle: 0, strand: 1, length: 0.0, ends: [[1.0, 0.0, 0.0]; 2] });
        let scene = Scene { name: "t".into(), parts: vec![t.part()], ..Default::default() };
        let (n, dx) = (128, 0.05e-9);
        let w = Window { x0: -3.2e-9, y0: -3.2e-9, g: Grid { n, dx } };
        let s = scene.render_rotated(&w, 0.25e-9, Rotation::default(), &Fft2::new(n), None);
        let rho: f64 = s.rho.iter().map(|r| r.map.iter().map(|&v| v as f64).sum::<f64>()).sum::<f64>() * dx * dx;
        let want = t.atoms([-3.2e-9, -3.2e-9, 0.0], [3.2e-9, 3.2e-9, 10e-9], [0.0, 0.0, 1.0]).len();
        eprintln!("rho atoms {rho:.1}, generated {want}, slices {}, atoms flag {:?}", s.v.len(), s.rho.iter().map(|r| r.atoms).collect::<Vec<_>>());
        assert!((rho / want as f64 - 1.0).abs() < 0.02);
    }
}
