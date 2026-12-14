//! Physical audit of the 3D instrument: solids must not interpenetrate (except declared assemblies),
//! the beam path must be clear and enclosed in vacuum, holder/apertures must sit where the optics
//! put them, and the operator must be able to see the screen. Run: cargo test --release -p tem-view audit
use crate::model::*;
use glam::Vec3;

pub fn model() -> Model {
    Model::named("jeol-2100", None, None).unwrap()
}

/// Every built-in instrument in its own room.
pub fn models() -> impl Iterator<Item = (&'static str, Model)> {
    INSTRUMENTS.iter().map(|(n, _)| (*n, Model::named(n, None, None).unwrap()))
}

/// Solid membership by ray parity (majority of three skew rays), per object.
pub struct Solids<'a> {
    #[allow(dead_code)]
    pub m: &'a Model,
    objs: Vec<(usize, Vec3, Vec3, &'a [Vertex])>,
}

impl<'a> Solids<'a> {
    pub fn new(m: &'a Model) -> Self {
        let objs = m.objs.iter().filter(|o| o.tex == 0).map(|o| {
            let v = &m.verts[o.range.0 as usize..(o.range.0 + o.range.1) as usize];
            let (lo, hi) = v.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), v| (a.min(v.p.into()), b.max(v.p.into())));
            (o.part, lo, hi, v)
        }).collect();
        Self { m, objs }
    }
    fn inside_obj(v: &[Vertex], p: Vec3) -> bool {
        let dirs = [Vec3::new(1.0, 0.0137, 0.0071), Vec3::new(-0.0093, 1.0, 0.0213), Vec3::new(0.0171, -0.0119, -1.0)];
        dirs.iter().filter(|d| {
            let d = d.normalize();
            v.chunks_exact(3).filter(|t| ray_tri(p, d, t[0].p.into(), t[1].p.into(), t[2].p.into()).is_some()).count() % 2 == 1
        }).count() >= 2
    }
    /// Which of `parts` contain p.
    pub fn at_in(&self, p: Vec3, parts: &[usize]) -> Vec<usize> {
        let mut out: Vec<usize> = self.objs.iter().filter(|o| parts.contains(&o.0) && p.cmpge(o.1).all() && p.cmple(o.2).all() && Self::inside_obj(o.3, p)).map(|o| o.0).collect();
        out.dedup();
        out
    }
    /// Parts whose solid contains p.
    pub fn at(&self, p: Vec3) -> Vec<usize> {
        let mut out: Vec<usize> = self.objs.iter().filter(|o| p.cmpge(o.1).all() && p.cmple(o.2).all() && Self::inside_obj(o.3, p)).map(|o| o.0).collect();
        out.dedup();
        out
    }
    /// About n points just inside part `pi`: mesh vertices pushed 0.2 mm along the inward normal.
    /// Surface-near points find contacts and overlaps (one solid inside another included) without
    /// rejection sampling, so thin cables and liners cost the same as boxes.
    pub fn samples(&self, pi: usize, n: usize) -> Vec<Vec3> {
        self.objs.iter().filter(|o| o.0 == pi).flat_map(|o| o.3.iter().step_by((o.3.len() / n.max(1)).max(1)).map(|v| Vec3::from(v.p) - Vec3::from(v.n) * 2e-4)).collect()
    }
    /// p is inside part b with a 0.3 mm margin in every axis direction (touching faces do not count).
    fn deep(&self, b: usize, p: Vec3) -> bool {
        let d = 3e-4;
        [Vec3::ZERO, Vec3::X * d, -Vec3::X * d, Vec3::Y * d, -Vec3::Y * d, Vec3::Z * d, -Vec3::Z * d].iter().all(|o| {
            let q = p + *o;
            self.objs.iter().any(|ob| ob.0 == b && q.cmpge(ob.1).all() && q.cmple(ob.2).all() && Self::inside_obj(ob.3, q))
        })
    }
}

pub fn ray_tri(o: Vec3, d: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let (e1, e2) = (b - a, c - a);
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-14 {
        return None;
    }
    let s = o - a;
    let u = s.dot(p) / det;
    let q = s.cross(e1);
    let v = d.dot(q) / det;
    let t = e2.dot(q) / det;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 1e-6).then_some(t)
}

/// Parts that are meant to interpenetrate (assemblies, ports through walls). Matched by name prefix.
const ASSEMBLIES: &[(&str, &str)] = &[
    ("Chair", "Chair"),
    ("Gun pump port", "Gun tank"),
    ("Cold finger", "Cold trap dewar"),
    ("Specimen holder", "Specimen grid"),
    ("HT cable", "HT cable"),
    ("Cooling", "Cooling"),
    ("Turbo line", "Turbo line"),
    ("Foreline", "Foreline"),
    ("Column pump manifold", "Projector chamber"),
    ("Monitor stand", "FFT monitor"),
    ("Monitor stand", "Camera monitor"),
    ("Turbo line (to chamber)", "Viewing chamber"),
    ("Binocular", "Binocular mount"),
    ("Binocular", "Eyepiece"),
    ("Goniometer motor mount", "Goniometer"),
    ("Foreline", "Turbo pump"),
    // Sealed feedthroughs into the specimen chamber.
    ("Specimen chamber wall", "Specimen holder"),
    ("Specimen chamber wall", "Cold finger"),
    ("Specimen chamber wall", "Objective aperture"),
    ("Gun pump port", "X-FEG housing"),
    ("HT cable", "HT tank"),
    ("FluCam", "Viewing chamber"),
    ("FluCam", "FluCam"),
    ("Monitor stand", "Control PC monitor"),
    ("Monitor stand", "FluCam monitor"),
    ("Riser", "Cooling water riser"),
    ("Cooling water hose", "Riser"),
    ("Monitor stand", "Monitor foot"),
    ("Stage cable", "Goniometer"),
    ("Gauge line", "Stage bracket"),
    ("Ethernet port", "Data plate"),
    ("Stage block", "Goniometer"),
    ("Stage motor", "Stage block"),
    ("Left control panel", "Operator desk"),
    ("Right control panel", "Operator desk"),
    ("Service tag", "Stage cable"),
    ("LN2 hose", "Cold trap dewar"),
    ("Monitor foot", "Operator desk"),
];

fn allowed(a: &str, b: &str) -> bool {
    (a.ends_with(" wall") && b.ends_with(" wall")) || ASSEMBLIES.iter().any(|(x, y)| (a.starts_with(x) && b.starts_with(y)) || (a.starts_with(y) && b.starts_with(x)))
}

/// Overlapping part pairs: (a, b, fraction of a's samples inside b).
pub fn overlaps(m: &Model) -> Vec<(String, String, f32)> {
    let s = Solids::new(m);
    let mut out = vec![];
    let n = m.parts.len();
    let samples: Vec<Vec<Vec3>> = (0..n).map(|i| s.samples(i, 400)).collect();
    for a in 0..n {
        for b in 0..n {
            let (pa, pb) = (&m.parts[a], &m.parts[b]);
            if a == b || allowed(&pa.name, &pb.name) || (pa.lo.cmpgt(pb.hi).any() || pb.lo.cmpgt(pa.hi).any()) {
                continue;
            }
            if a > b {
                continue;
            }
            let k = |x: usize, y: usize| samples[x].iter().filter(|&&p| p.cmpge(m.parts[y].lo).all() && p.cmple(m.parts[y].hi).all() && s.deep(y, p)).count();
            let (kab, kba) = (k(a, b), k(b, a));
            if kab >= 2 || kba >= 2 {
                out.push((pa.name.clone(), pb.name.clone(), (kab as f32 / samples[a].len().max(1) as f32).max(kba as f32 / samples[b].len().max(1) as f32)));
            }
        }
    }
    out
}

pub fn part(m: &Model, name: &str) -> usize {
    m.parts.iter().position(|p| p.name == name).unwrap_or_else(|| panic!("no part {name}"))
}

/// First opaque part hit on the segment a -> b (ignoring `skip`), with distance.
pub fn blocked(m: &Model, a: Vec3, b: Vec3, skip: &[&str]) -> Option<(String, f32)> {
    let d = (b - a).normalize();
    let len = (b - a).length();
    let mut best: Option<(String, f32)> = None;
    for o in m.objs.iter().filter(|o| o.tex == 0 && o.color[3] >= 1.0) {
        let name = &m.parts[o.part].name;
        if skip.iter().any(|s| name.starts_with(s)) {
            continue;
        }
        for t in m.verts[o.range.0 as usize..(o.range.0 + o.range.1) as usize].chunks_exact(3) {
            if let Some(s) = ray_tri(a, d, t[0].p.into(), t[1].p.into(), t[2].p.into()) {
                if s < len - 1e-4 && best.as_ref().is_none_or(|x| s < x.1) {
                    best = Some((name.clone(), s));
                }
            }
        }
    }
    best
}


#[cfg(test)]
mod tests {
    use super::*;

    /// Every hand-panel control acts on something the twin knows, in every routing of the Multifunction knobs.
    #[test]
    fn thermo_panels_drive_known_controls() {
        let m = Model::named("talos-f200x", None, None).unwrap();
        let known = |c: &str| tem::controls::CONTROLS.contains(&c);
        for k in &m.knobs {
            let d = &k.def;
            assert!(ACTS.contains(&d.act.as_str()), "{}: unknown act {}", d.name, d.act);
            assert!(known(&d.ctl), "{} drives {}", d.name, d.ctl);
        }
        for (y, df, stig) in [(false, false, 0), (true, false, 1), (false, false, 2), (true, true, 0)] {
            assert!(known(multi_route(y, df, stig)));
        }
        assert_eq!((multi_route(false, true, 1), multi_route(true, false, 1)), ("beam.tilt_x", "obj.stig_y"));
    }

    #[test]
    fn audit_no_interpenetration() {
        for (n, m) in models() {
            let o = overlaps(&m);
            for (a, b, f) in &o {
                eprintln!("{n}: OVERLAP {a} <-> {b}: {:.1} % of {a}", 100.0 * f);
            }
            assert!(o.is_empty(), "{n}: {} overlapping pairs", o.len());
        }
    }

    #[test]
    fn audit_beam_path_clear_and_enclosed() {
        for (n, m) in models() {
        let s = Solids::new(&m);
        let cathode = m.parts.iter().find(|p| p.name.contains("cathode")).unwrap().name.clone();
        let pass = [cathode.as_str(), "Specimen grid", "Condenser aperture", "Objective aperture", "SA aperture", "Screen plate", "Scintillator", "Fibre-optic plate", "CCD sensor", "CMOS sensor", "Peltier", "Camera electronics"];
        let (top, bottom) = (m.parts[part(&m, &cathode)].lo.y - 0.001, m.parts[part(&m, "Scintillator")].hi.y + 0.001);
        let mut bad = vec![];
        let mut open = vec![];
        let mut y = top;
        while y > bottom {
            for p in [Vec3::new(0.0, y, 0.0), Vec3::new(0.0008, y, 0.0), Vec3::new(0.0, y, -0.0008)] {
                for pi in s.at(p) {
                    if !pass.iter().any(|n| m.parts[pi].name.starts_with(n)) {
                        bad.push(format!("{} at y = {y:.4}", m.parts[pi].name));
                    }
                }
            }
            // Vacuum: some radius (beyond the beam) where a full ring of points is solid.
            let closed = (2..150).map(|k| k as f32 * 0.002).any(|r| (0..24).all(|i| {
                let a = std::f32::consts::TAU * i as f32 / 24.0;
                !s.at(Vec3::new(r * a.cos(), y, r * a.sin())).is_empty()
            }));
            if !closed {
                open.push(y);
            }
            y -= 0.002;
        }
        bad.dedup();
        assert!(bad.is_empty(), "{n}: beam blocked: {bad:?}");
        assert!(open.is_empty(), "{n}: column open to air at y = {:?}", open.iter().map(|y| format!("{y:.3}")).collect::<Vec<_>>());
        }
    }

    #[test]
    fn audit_everything_is_supported() {
        // Contact graph (within 3 mm, or designed interpenetration) must connect every part to the floor.
        for (name, m) in models() {
        let s = Solids::new(&m);
        let n = m.parts.len();
        let d = 0.003;
        let dirs = [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z].map(|v| v * d);
        let near: Vec<Vec<usize>> = (0..n).map(|a| {
            let (lo, hi) = (m.parts[a].lo - Vec3::splat(d), m.parts[a].hi + Vec3::splat(d));
            let cand: Vec<usize> = (0..n).filter(|&b| b != a && !(lo.cmpgt(m.parts[b].hi).any() || m.parts[b].lo.cmpgt(hi).any())).collect();
            let mut out = vec![];
            for p in s.samples(a, 400) {
                for q in dirs.map(|v| p + v) {
                    for b in s.at_in(q, &cand) {
                        if cand.contains(&b) && !out.contains(&b) {
                            out.push(b);
                        }
                    }
                }
            }
            out
        }).collect();
        let mut seen = vec![false; n];
        let mut stack = vec![part(&m, "Floor")];
        while let Some(a) = stack.pop() {
            if std::mem::replace(&mut seen[a], true) {
                continue;
            }
            stack.extend((0..n).filter(|&b| !seen[b] && (near[a].contains(&b) || near[b].contains(&a))));
        }
        let floating: Vec<&str> = (0..n).filter(|&i| !seen[i] && s.objs.iter().any(|o| o.0 == i)).map(|i| m.parts[i].name.as_str()).collect();
        assert!(floating.is_empty(), "{name}: floating (touch nothing that reaches the floor): {floating:?}");
        }
    }

    #[test]
    fn audit_lifted_screen_clears_the_beam() {
        for (_, m) in models() {
        for name in ["Fluorescent screen", "Screen plate"] {
            let p = part(&m, name);
            let t = screen_lift(m.hinge);
            for o in m.objs.iter().filter(|o| o.part == p) {
                for v in &m.verts[o.range.0 as usize..(o.range.0 + o.range.1) as usize] {
                    let q = t.transform_point3(v.p.into());
                    assert!(q.x.hypot(q.z) > 0.01 || q.y > 1.0, "{name} still on the axis when lifted at {q}");
                    assert!(q.x.hypot(q.z) < 0.24, "{name} hits the chamber wall when lifted at {q}");
                }
            }
        }
        }
    }

    #[test]
    fn audit_optics_sit_where_the_physics_says() {
        for (_, m) in models() {
        let y = |n: &str| m.parts[part(&m, n)].y; // the part's own reference plane
        let sc = tem::Scope::named(&m.scope).unwrap();
        let (g, im, ys) = (sc.geo, sc.img, m.specimen as f64);
        let src = ys + g.z_s;
        let near = |a: f32, b: f64, tol: f64, what: &str| assert!((a as f64 - b).abs() < tol, "{what}: model {a:.4} vs optics {b:.4}");
        near(y("C1 lens"), src - g.z_c1, 0.003, "C1");
        near(y("C2 lens"), src - g.z_c2, 0.003, "C2");
        near(y("Objective lens"), ys, 0.003, "objective");
        assert!((src as f32) < m.parts[part(&m, "Anode")].lo.y, "effective source must sit below the anode");
        let r = im.rays(false, 1e4, 1e-2, 1e-6);
        near(y("Objective aperture"), ys - r.planes[2].0, 0.0015, "objective aperture vs back focal plane");
        near(y("SA aperture"), ys - im.z_img1, 0.0015, "SA aperture vs first image plane");
        near(y("Intermediate lens 1"), ys - im.z_il, 0.003, "intermediate lens");
        near(y("Projector lens"), ys - im.z_p, 0.003, "projector");
        near(y("Fluorescent screen"), ys - im.z_scr, 0.003, "screen");
        let h = &m.parts[part(&m, "Specimen holder")];
        let on_axis = Vec3::new(0.0, m.specimen, 0.0);
        assert!(on_axis.cmpge(h.lo - 0.003).all() && on_axis.cmple(h.hi + 0.003).all() && (y("Specimen holder") - m.specimen).abs() < 0.0005, "holder tip must reach the axis at the specimen plane");
        }
    }

    #[test]
    fn audit_operator_can_see() {
        let m = model();
        let screen = Vec3::new(0.0, m.parts[part(&m, "Fluorescent screen")].hi.y, 0.0);
        let eye = Vec3::new(0.0, 1.26, 1.22);
        for (from, to, what) in [
            (eye, screen + Vec3::new(0.0, 0.0, 0.05), "seat -> screen through the window"),
            (eye, Vec3::new(-0.574, 1.08, 0.146), "seat -> FFT monitor"),
            (eye, Vec3::new(0.574, 1.08, 0.146), "seat -> camera monitor"),
        ] {
            assert!(blocked(&m, from, to, &["Fluorescent screen", "Binocular", "Eyepiece"]).is_none(), "{what}: blocked by {:?}", blocked(&m, from, to, &["Fluorescent screen"]));
        }
        for side in ["left", "right"] {
            let p = &m.parts[part(&m, &format!("Eyepiece ({side})"))];
            let b = &m.parts[part(&m, &format!("Binocular ({side})"))];
            let (top, bot) = ((p.lo + p.hi) / 2.0, (b.lo + b.hi) / 2.0);
            let d = (bot - top).normalize();
            let t = (screen.y - top.y) / d.y;
            let hit = top + d * t;
            assert!(hit.x.hypot(hit.z) < 0.08, "{side} binocular looks at {hit}, not the screen");
            let skip = ["Fluorescent screen", "Screen plate", "Binocular", "Eyepiece"];
            assert!(blocked(&m, top, hit, &skip).is_none(), "{side} binocular view blocked: {:?}", blocked(&m, top, hit, &skip));
        }
    }
}

