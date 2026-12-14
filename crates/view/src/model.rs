//! Room + instrument geometry from TOML into one non-indexed mesh. Column parts are bodies of
//! revolution about the optical axis (exact cutaways); side assemblies are rounded boxes and rods.
//! Profiles get filleted edges, smooth normals and (angle, arc length) uv so the shader can machine
//! them (turned metal, coil windings, knurls). Every object (one material) carries an id into the
//! per-frame object table (transform, colour, glow, material).
use glam::{Quat, Vec2, Vec3};
use serde::Deserialize;
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub p: [f32; 3],
    pub n: [f32; 3],
    pub uv: [f32; 2],
    pub id: u32,
    pub joints: [u32; 4],
    pub weights: [f32; 4],
}

type Tri = [(Vec3, Vec3, [f32; 2]); 3];
type Mat = glam::Mat4;

#[derive(Deserialize, Clone)]
#[serde(untagged)]
enum Col {
    Rgb([f32; 3]),
    Name(String),
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Geom {
    Ring {
        r: [f32; 2],
        h: [f32; 2],
        #[serde(default)]
        arc: Option<[f32; 2]>,
    },
    Lathe {
        pts: Vec<[f32; 2]>,
        #[serde(default)]
        arc: Option<[f32; 2]>,
    },
    Lens {
        r: f32,
        h: f32,
        bore: f32,
        gap: f32,
        /// Side-entry lens: upper and lower halves split at the pole-piece gap so the holder, cold
        /// finger and objective aperture can reach the specimen; joined by posts at these azimuths (deg).
        #[serde(default)]
        posts: Vec<f32>,
    },
    Stack {
        n: usize,
        r: [f32; 2],
        t: f32,
        span: [f32; 2],
    },
    Multipole {
        n: usize,
        r: f32,
        len: f32,
        w: f32,
    },
    Aperture {
        az: f32,
        /// Port flange sealing the notch in the column wall: [r_in, r_out, y_lo, y_hi].
        #[serde(default)]
        port: Option<[f32; 4]>,
    },
    #[serde(rename = "box")]
    Cube {
        size: [f32; 3],
        at: [f32; 3],
        #[serde(default)]
        rot: [f32; 2],
    },
    Rod {
        from: [f32; 3],
        to: [f32; 3],
        r: f32,
        /// Hollow tube with this inner radius (e.g. the goniometer the holder slides through).
        #[serde(default)]
        bore: f32,
    },
    /// Flexible cable or hose: a tube swept along a Catmull-Rom spline through `pts`.
    Cable {
        pts: Vec<[f32; 3]>,
        r: f32,
    },
    Screen {
        tex: u32,
        at: [f32; 3],
        #[serde(default)]
        size: [f32; 2],
        #[serde(default)]
        disk: f32,
        #[serde(default)]
        rot: [f32; 2],
        /// Printed plate (tex = 4): text painted into this rectangle of the ink atlas [u0, v0, u1, v1],
        /// ink and background colours (sRGB; no background = transparent).
        #[serde(default)]
        uv: Option<[f32; 4]>,
        #[serde(default)]
        text: String,
        #[serde(default)]
        ink: Option<[f32; 3]>,
        #[serde(default)]
        plate: Option<[f32; 3]>,
        /// Wrap the plate around a cylinder of this radius (labels on tanks and dewars).
        #[serde(default)]
        bend: f32,
    },
}

/// What the Multifunction knobs drive (Thermo hand panels): the dark-field beam tilt while Dark field is on, else
/// the stigmator Stigmator selected (1 objective, 2 condenser), else the beam shift.
#[cfg(test)]
pub const ACTS: [&str; 11] = ["", "multi_x", "multi_y", "stig", "df", "focus_step", "multi_step", "speed", "int_step", "ball_speed", "eucentric"];
pub fn multi_route(y: bool, df: bool, stig: u8) -> &'static str {
    let pick = |a: [&'static str; 2]| a[y as usize];
    match (df, stig) {
        (true, _) => pick(["beam.tilt_x", "beam.tilt_y"]),
        (_, 1) => pick(["obj.stig_x", "obj.stig_y"]),
        (_, 2) => pick(["cond.stig_x", "cond.stig_y"]),
        _ => pick(["beam.shift_x", "beam.shift_y"]),
    }
}

/// The control a knob drives: its pair axis, its STEM-mode control, its diffraction-mode alternate, or its own.
pub fn control_for(d: &KnobDef, pair: bool, diff: bool, stem: bool) -> &str {
    if pair && diff && !stem && !d.alt_pair.is_empty() {
        &d.alt_pair
    } else if pair {
        &d.pair
    } else if stem && !d.stem.is_empty() {
        &d.stem
    } else if diff && !d.alt.is_empty() {
        &d.alt
    } else {
        &d.ctl
    }
}

/// Text printed on an object: atlas rectangle (uv), lines, ink and background colours.
#[derive(Clone, Debug)]
pub struct Plate {
    pub uv: [f32; 4],
    pub text: String,
    pub ink: [f32; 3],
    pub bg: Option<[f32; 3]>,
}

/// Ink atlas rows reserved for the two console pads (v from 0 to this).
pub const PAD_V: f32 = 0.3375;

fn grey() -> Col {
    Col::Rgb([0.6; 3])
}
fn one() -> f32 {
    1.0
}
fn one64() -> f64 {
    1.0
}

#[derive(Deserialize)]
struct PartDef {
    name: String,
    #[serde(default)]
    group: String,
    y: Option<f32>,
    #[serde(default = "grey")]
    color: Col,
    #[serde(default = "one")]
    alpha: f32,
    #[serde(default)]
    metal: f32,
    #[serde(default)]
    ctl: String,
    #[serde(default, rename = "ref")]
    reference: f32,
    #[serde(default)]
    lit: f32,
    #[serde(default)]
    glow: Option<[f32; 3]>,
    #[serde(default)]
    info: String,
    /// Material overrides (defaults come from the palette name), edge radius (m), bolt circle [n, r, y].
    rough: Option<f32>,
    pattern: Option<String>,
    fillet: Option<f32>,
    bolts: Option<[f32; 3]>,
    #[serde(default)]
    lifts: bool,
    #[serde(flatten)]
    geom: Geom,
}

/// Surface finishes the shader knows (row 7 of the object table).
const PATTERNS: [&str; 10] = ["", "turned", "paint", "coil", "tiles", "wall", "knurl", "pcb", "wood", "rubber"];

/// Physical defaults per palette name: (metalness, roughness, finish).
fn finish(name: &str) -> (f32, f32, &'static str) {
    match name {
        "paint" => (0.0, 0.38, "paint"),
        "iron" => (1.0, 0.45, "turned"),
        "steel" | "moly" => (1.0, 0.25, "turned"),
        "copper" => (1.0, 0.3, "coil"),
        "ceramic" => (0.0, 0.12, ""),
        "epoxy" => (0.0, 0.22, ""),
        "glass" => (0.0, 0.04, ""),
        "black" | "hose" => (0.0, 0.55, "rubber"),
        "floor" => (0.0, 0.45, "tiles"),
        "wall" => (0.0, 0.85, "wall"),
        "desk" => (0.0, 0.5, ""),
        "dark" => (0.0, 0.42, "paint"),
        "pcb" => (0.0, 0.4, "pcb"),
        "wood" => (0.0, 0.55, "wood"),
        "lab6" => (0.0, 0.35, ""),
        _ => (0.0, 0.5, ""),
    }
}

#[derive(Deserialize)]
struct ColumnDef {
    specimen: f32,
    #[serde(default)]
    scope: String,
    window: Option<Window>,
    palette: HashMap<String, [f32; 3]>,
    part: Vec<PartDef>,
}

#[derive(Deserialize)]
struct Window {
    lean: [f32; 3],
    bino: [f32; 3],
    screen: [f32; 3],
}

/// Room lighting (linear): key light colour, haze towards grey with distance, sky and ground ambient, exposure.
#[derive(Deserialize)]
#[serde(default)]
struct Light {
    key: [f32; 3],
    haze: f32,
    sky: [f32; 3],
    ground: [f32; 3],
    exposure: f32,
    /// Radiance of the ceiling panels as area lights (0: the key light alone).
    panels: f32,
    /// Towards the key light (casts the shadows).
    dir: [f32; 3],
}

impl Default for Light {
    fn default() -> Self {
        Self { key: [1.35, 1.27, 1.12], haze: 0.25, sky: [0.19, 0.215, 0.23], ground: [0.075, 0.072, 0.068], exposure: 0.9, panels: 0.0, dir: [0.25, 1.0, 0.38] }
    }
}

/// A room: its own parts, and where the instrument's axis and the console stand ([x, z, yaw deg]).
#[derive(Deserialize)]
struct RoomDef {
    #[serde(default)]
    light: Light,
    instrument: Vec<f32>,
    console: Vec<f32>,
    #[serde(default)]
    palette: HashMap<String, [f32; 3]>,
    part: Vec<PartDef>,
}

#[derive(Deserialize)]
struct PadDef {
    name: String,
    at: [f32; 3],
    size: [f32; 3],
    tilt: f32,
    pitch: f32,
    /// Look (sRGB): body, inset face plate the controls sit on, trackball; corner radius (m).
    body: Option<[f32; 3]>,
    face: Option<[f32; 3]>,
    ball: Option<[f32; 3]>,
    round: Option<f32>,
    /// Hand-panel style: plain light knobs and round buttons of this colour, the body rounded off at one end
    /// ("left" / "right": a stadium half with the trackball in it).
    knob: Option<[f32; 3]>,
    end: Option<String>,
    /// Face plate: the body outline shrunk to this fraction of the depth (from the back); label ink (sRGB), size.
    face_depth: Option<f32>,
    ink: Option<[f32; 3]>,
    font: Option<f32>,
    /// Controls without a physical knob (in the instrument software): keyboard and F7 panel only.
    #[serde(default)]
    hidden: bool,
    /// Surrounds on the face: [x0, z0, x1, z1] (pitch units, stadium-shaped), optionally + rgb; [x, z, r] rings.
    #[serde(default)]
    pills: Vec<Vec<f32>>,
}

#[derive(Deserialize, Clone)]
pub struct KnobDef {
    pub name: String,
    /// Printed under the control (default: its name; "" prints nothing).
    pub label: Option<String>,
    /// Momentary button: each press steps the control by `inc` detents of `step` (e.g. -1 / +1).
    #[serde(default)]
    pub inc: f64,
    /// Hand-panel behaviour (Thermo): multi_x / multi_y (Multifunction knobs, routed by the active mode), stig
    /// (Stigmator: multifunction drives a stigmator), df (Dark field: tilted-beam DF), focus_step / multi_step
    /// (Fine-Coarse -/+), speed (stage speed -/+), with `inc` for the -/+ buttons.
    #[serde(default)]
    pub act: String,
    /// Hand-panel details (pitch units from the control): label position, status LED position; cap colour (sRGB).
    label_at: Option<[f32; 2]>,
    led: Option<[f32; 2]>,
    color: Option<[f32; 3]>,
    /// Marking on the cap: "minus", "plus", "dot"; or "joystick" for a trackball drawn as a stick.
    #[serde(default)]
    mark: String,
    /// Cap radius (m), overriding the style's.
    size: Option<f32>,
    pub ctl: String,
    #[serde(default)]
    pub pair: String,
    #[serde(default)]
    pub alt: String,
    /// Step of the diffraction-mode control `alt` (it may live in other units, e.g. intermediate-lens focus).
    #[serde(default)]
    pub alt_step: f64,
    /// Second axis of `alt` (e.g. the projector shift's y).
    #[serde(default)]
    pub alt_pair: String,
    /// Control in STEM mode (STEM has its own lens settings), with its step.
    #[serde(default)]
    pub stem: String,
    #[serde(default)]
    pub stem_step: f64,
    pub pad: String,
    at: [f32; 2],
    #[serde(default)]
    pub key: String,
    pub step: f64,
    #[serde(default)]
    pub px: bool,
    #[serde(default)]
    pub mul: bool,
    #[serde(default)]
    pub toggle: bool,
    #[serde(default)]
    pub values: Vec<f64>,
    #[serde(default = "one64")]
    pub scale: f64,
    #[serde(default)]
    pub unit: String,
    #[serde(default)]
    pub style: String,
    #[serde(default)]
    pub info: String,
}

#[derive(Deserialize)]
struct ConsoleDef {
    pad: Vec<PadDef>,
    knob: Vec<KnobDef>,
}

/// Role of an object belonging to a knob: body/pointer rotate with the knob, LED lights when on.
#[derive(Clone, Copy, PartialEq)]
pub enum Role {
    Part,
    Coil,
    Turn(usize),
    Led(usize),
    /// Headset controller visuals: 0 left hand, 1 right hand, 2 pointer beam.
    #[cfg_attr(not(feature = "vr"), allow(dead_code))]
    Hand(usize),
    Operator(usize),
}

pub struct Obj {
    pub part: usize,
    pub color: [f32; 4],
    pub metal: f32,
    pub rough: f32,
    pub pattern: u32,
    pub tex: u32,
    pub cut: bool,
    pub role: Role,
    pub range: (u32, u32),
}

pub struct Part {
    pub name: String,
    pub info: String,
    pub ctl: String,
    pub reference: f32,
    pub lit: f32,
    /// Emission colour (linear) at full excitation.
    pub glow: [f32; 3],
    /// Explode anchor height; column parts move away from the specimen plane.
    pub y: f32,
    pub column: bool,
    /// Room surface: hidden while the eye is on its far side.
    pub wall: bool,
    /// Enclosure panel: drawn only in the seat view, without cutaway or explode.
    pub cover: bool,
    pub lo: Vec3,
    pub hi: Vec3,
    /// Hinged with the viewing screen (SCREEN [7]).
    pub lifts: bool,
}

/// Viewing screen lifted: the hinged parts swing up about their common back edge, out of the beam.
pub fn screen_lift(h: Vec3) -> Mat {
    Mat::from_translation(h) * Mat::from_rotation_x(-1.2) * Mat::from_translation(-h)
}

pub struct Knob {
    pub def: KnobDef,
    /// The printed name's position and the control's centre on its console pad (ink atlas uv).
    pub uv: Vec2,
    pub cuv: Vec2,
    /// Centre at half nominal height above the pad, pad normal, radius, height, label anchor.
    pub c: Vec3,
    pub axis: Vec3,
    pub r: f32,
    pub height: f32,
    pub label: Vec3,
    /// In the instrument software only: no geometry, not picked, not printed.
    pub hidden: bool,
}

pub struct Model {
    pub verts: Vec<Vertex>,
    pub n_opaque: u32,
    pub objs: Vec<Obj>,
    pub parts: Vec<Part>,
    pub knobs: Vec<Knob>,
    pub specimen: f32,
    /// Back edge of the hinged viewing screen.
    pub hinge: Vec3,
    pub plates: Vec<Plate>,
    /// The control PC's display: part, transform, size (m). Rays hitting it become pointer input.
    pub pc: Option<(usize, Mat, [f32; 2])>,
    /// Console pad width (m), for printing scales around knobs.
    pub pad_w: f32,
    /// Physics preset named by the instrument.
    pub scope: String,
    /// Where the console (pads, seat, operator) stands in instrument coordinates, and the room's centre.
    pub console: Mat,
    /// Room coordinates to instrument coordinates.
    pub place: Mat,
    /// Room lighting for the shader (gpu::Globals::tone).
    pub tone: [[f32; 4]; 4],
    pub centre: Vec3,
    /// Viewing window: lean-in eye, binocular eye, screen centre.
    pub window: Option<[Vec3; 3]>,
    /// Lettering on the pads: light on dark pads, dark on light ones.
    pub pad_ink: [f32; 3],
    pub pad_font: f32,
    /// Backlit pad lettering (Thermo panels): the labels glow in their ink colour.
    pub pad_glow: bool,
}

impl Model {
    /// Where a ray meets the control PC's screen: (uv, distance).
    pub fn pc_hit(&self, o: Vec3, d: Vec3) -> Option<(Vec2, f32)> {
        let (_, m, [w, h]) = self.pc?;
        let inv = m.inverse();
        let (ol, dl) = (inv.transform_point3(o), inv.transform_vector3(d));
        let t = -ol.z / dl.z;
        let p = ol + dl * t;
        (t > 0.0 && p.x.abs() <= w / 2.0 && p.y.abs() <= h / 2.0).then(|| (Vec2::new(p.x / w + 0.5, 0.5 - p.y / h), t * (m.transform_vector3(dl).length() / dl.length().max(1e-9)).max(0.0)))
    }
}

/// Convex outline (x, z) extruded to height h about y = 0: flat top and bottom, vertical walls.
fn extrude(v: &[Vec2], h: f32) -> Vec<Tri> {
    let c = v.iter().sum::<Vec2>() / v.len() as f32;
    let p3 = |q: Vec2, y: f32| Vec3::new(q.x, y, q.y);
    let mut t = vec![];
    for i in 0..v.len() {
        let (a, b) = (v[i], v[(i + 1) % v.len()]);
        t.push([(p3(c, h / 2.0), Vec3::Y, [0.0; 2]), (p3(a, h / 2.0), Vec3::Y, [0.0; 2]), (p3(b, h / 2.0), Vec3::Y, [0.0; 2])]);
        t.push([(p3(c, -h / 2.0), -Vec3::Y, [0.0; 2]), (p3(b, -h / 2.0), -Vec3::Y, [0.0; 2]), (p3(a, -h / 2.0), -Vec3::Y, [0.0; 2])]);
        let e = b - a;
        let mut n = Vec3::new(e.y, 0.0, -e.x).normalize_or_zero();
        if n.dot(p3(a - c, 0.0)) < 0.0 {
            n = -n;
        }
        let (a0, a1, b0, b1) = (p3(a, -h / 2.0), p3(a, h / 2.0), p3(b, -h / 2.0), p3(b, h / 2.0));
        t.push([(a0, n, [0.0; 2]), (b0, n, [0.0; 2]), (b1, n, [0.0; 2])]);
        t.push([(a0, n, [0.0; 2]), (b1, n, [0.0; 2]), (a1, n, [0.0; 2])]);
    }
    t
}

/// Closed (r, y) profile revolved about +y over `arc` (deg), with end caps for partial arcs.
/// Normals are smoothed across profile corners under 35 deg; uv = (turn fraction, arc length).
/// Segments sized to the radius: the polygon stays within 0.25 mm of the circle (smooth normals hide the
/// facets), so a 5 mm knob gets 10 and a 0.3 m lens 77, not 96 each.
fn lathe(prof: &[[f32; 2]], arc: Option<[f32; 2]>) -> Vec<Tri> {
    let (a0, a1) = arc.map_or((0.0, TAU), |[a, b]| (a.to_radians(), b.to_radians()));
    let r = prof.iter().fold(1e-4f32, |m, p| m.max(p[0]));
    let full = (PI / (1.0 - 0.25e-3 / r).max(-1.0).acos()).clamp(8.0, 96.0);
    lathe_n(prof, arc, ((a1 - a0) / TAU * full).ceil().max(3.0) as usize)
}

fn lathe_n(prof: &[[f32; 2]], arc: Option<[f32; 2]>, segs: usize) -> Vec<Tri> {
    let mut p = prof.to_vec();
    if (0..p.len()).map(|i| p[i][0] * p[(i + 1) % p.len()][1] - p[(i + 1) % p.len()][0] * p[i][1]).sum::<f32>() < 0.0 {
        p.reverse();
    }
    let (a0, a1) = arc.map_or((0.0, TAU), |[a, b]| (a.to_radians(), b.to_radians()));
    let at = |q: [f32; 2], t: f32| Vec3::new(q[0] * t.cos(), q[1], q[0] * t.sin());
    let k = p.len();
    let sn: Vec<Vec2> = (0..k).map(|i| {
        let (a, b) = (p[i], p[(i + 1) % k]);
        Vec2::new(b[1] - a[1], a[0] - b[0]).normalize_or_zero()
    }).collect();
    // Normal at profile vertex i for segment j (i is j's start or end).
    let vn = |i: usize, j: usize| {
        let o = if i == j { (j + k - 1) % k } else { (j + 1) % k };
        if sn[o].dot(sn[j]) > 0.82 { (sn[o] + sn[j]).normalize() } else { sn[j] }
    };
    let mut out = vec![];
    let mut len = 0.0;
    for j in 0..k {
        let (a, b) = (p[j], p[(j + 1) % k]);
        let l = (b[0] - a[0]).hypot(b[1] - a[1]);
        if l == 0.0 {
            continue;
        }
        let (na, nb) = (vn(j, j), vn((j + 1) % k, j));
        let n3 = |n: Vec2, t: f32| Vec3::new(n.x * t.cos(), n.y, n.x * t.sin());
        for i in 0..segs {
            let (u0, u1) = (i as f32 / segs as f32, (i + 1) as f32 / segs as f32);
            let (t0, t1) = (a0 + (a1 - a0) * u0, a0 + (a1 - a0) * u1);
            let q = [(at(a, t0), n3(na, t0), [u0, len]), (at(b, t0), n3(nb, t0), [u0, len + l]), (at(b, t1), n3(nb, t1), [u1, len + l]), (at(a, t1), n3(na, t1), [u1, len])];
            out.push([q[0], q[1], q[2]]);
            out.push([q[0], q[2], q[3]]);
        }
        len += l;
    }
    if arc.is_some() {
        for (t, s) in [(a0, -1.0), (a1, 1.0)] {
            let n = Vec3::new(-t.sin(), 0.0, t.cos()) * s;
            for k in 1..p.len() - 1 {
                out.push([(at(p[0], t), n, [0.0; 2]), (at(p[k], t), n, [0.0; 2]), (at(p[k + 1], t), n, [0.0; 2])]);
            }
        }
    }
    out
}

/// Round every corner of a closed profile (quadratic Bezier, radius capped by the edges).
fn fillet(p: &[[f32; 2]], r: f32) -> Vec<[f32; 2]> {
    if r <= 0.0 {
        return p.to_vec();
    }
    let k = p.len();
    let v = |q: [f32; 2]| Vec2::from(q);
    let mut out = vec![];
    for i in 0..k {
        let (a, b, c) = (v(p[(i + k - 1) % k]), v(p[i]), v(p[(i + 1) % k]));
        let (u, w) = ((a - b).normalize_or_zero(), (c - b).normalize_or_zero());
        let d = r.min(0.45 * (a - b).length()).min(0.45 * (c - b).length());
        if u.dot(w) < -0.98 || d <= 0.0 || b.x <= 1e-6 {
            out.push(p[i]);
            continue;
        }
        let (p0, p1) = (b + u * d, b + w * d);
        out.extend((0..=4).map(|j| {
            let t = j as f32 / 4.0;
            (p0 * (1.0 - t).powi(2) + b * 2.0 * t * (1.0 - t) + p1 * t * t).to_array()
        }));
    }
    out
}

fn ring(r: [f32; 2], h: [f32; 2], arc: Option<[f32; 2]>, f: f32) -> Vec<Tri> {
    lathe(&fillet(&[[r[0], h[0]], [r[1], h[0]], [r[1], h[1]], [r[0], h[1]]], f), arc)
}

/// Box with rounded edges and corners: a subdivided cube pushed onto the rounded surface (smooth normals).
fn rbox(s: Vec3, r: f32) -> Vec<Tri> {
    let h = s / 2.0;
    let r = r.min(0.45 * h.min_element());
    if r <= 0.0 {
        return cuboid(s);
    }
    let ts = [-1.0, -0.7, -0.4, 0.4, 0.7, 1.0];
    let map = |q: Vec3| {
        let c = q.clamp(-h + Vec3::splat(r), h - Vec3::splat(r));
        let n = (q - c).normalize_or_zero();
        (c + n * r, n, [0.0; 2])
    };
    let mut out = vec![];
    for (n, u, v) in [(Vec3::X, Vec3::Y, Vec3::Z), (Vec3::Y, Vec3::Z, Vec3::X), (Vec3::Z, Vec3::X, Vec3::Y)] {
        for sg in [1.0, -1.0] {
            // Grid: corners of the flat face plus samples across the fillet band.
            let g = |a: f32, b: f32| {
                let f = |t: f32, e: f32| if t.abs() < 0.5 { t / 0.4 * (e - r) } else { t.signum() * (e - r + r * (t.abs() - 0.4) / 0.6) };
                n * h * sg + u * f(a, (u * h).length()) + v * f(b, (v * h).length())
            };
            for i in 0..ts.len() - 1 {
                for j in 0..ts.len() - 1 {
                    let q = [g(ts[i], ts[j]), g(ts[i + 1], ts[j]), g(ts[i + 1], ts[j + 1]), g(ts[i], ts[j + 1])].map(map);
                    out.push([q[0], q[1], q[2]]);
                    out.push([q[0], q[2], q[3]]);
                }
            }
        }
    }
    out
}

/// Hex-head bolts on a circle (head across-flats ~1.7 h).
fn bolts(n: usize, rc: f32, y: f32, hh: f32) -> Vec<Tri> {
    (0..n).flat_map(|i| {
        let a = TAU * (i as f32 + 0.5) / n as f32;
        let m = Mat::from_translation(Vec3::new(rc * a.cos(), y, rc * a.sin()));
        let mut t = lathe_n(&[[0.0, 0.0], [hh, 0.0], [hh, 0.7 * hh], [0.0, 0.7 * hh]], None, 6);
        t.extend(lathe_n(&[[0.0, 0.7 * hh], [0.75 * hh, 0.7 * hh], [0.6 * hh, 0.9 * hh], [0.0, 0.9 * hh]], None, 12));
        t.into_iter().map(move |t| t.map(|(p, nn, uv)| (m.transform_point3(p), nn, uv)))
    }).collect()
}

fn cuboid(s: Vec3) -> Vec<Tri> {
    let h = s / 2.0;
    let mut out = vec![];
    for (n, u, v) in [(Vec3::X, Vec3::Y, Vec3::Z), (Vec3::Y, Vec3::Z, Vec3::X), (Vec3::Z, Vec3::X, Vec3::Y)] {
        for sg in [1.0, -1.0] {
            let (c, u, v) = (n * h * sg, u * h, v * h);
            let q = [c - u - v, c + u - v, c + u + v, c - u + v];
            let n = n * sg;
            out.push([(q[0], n, [0.0; 2]), (q[1], n, [0.0; 2]), (q[2], n, [0.0; 2])]);
            out.push([(q[0], n, [0.0; 2]), (q[2], n, [0.0; 2]), (q[3], n, [0.0; 2])]);
        }
    }
    out
}

fn cyl(r: f32, len: f32) -> Vec<Tri> {
    lathe(&fillet(&[[0.0, 0.0], [r, 0.0], [r, len], [0.0, len]], (0.25 * r).min(0.004)), None)
}

/// Textured quad in the xy plane facing +z (u right, v down) or horizontal disk facing +y.
/// A plate bent around a vertical cylinder of radius `rb` (its centre stays at the origin, facing +z).
fn bent_uv(w: f32, h: f32, uv: [f32; 4], rb: f32) -> Vec<Tri> {
    let k = 16;
    let at = |i: usize, y: f32| {
        let a = (i as f32 / k as f32 - 0.5) * w / rb;
        let n = Vec3::new(a.sin(), 0.0, a.cos());
        (Vec3::new(rb * a.sin(), y * h / 2.0, rb * (a.cos() - 1.0)), n, [uv[0] + (uv[2] - uv[0]) * i as f32 / k as f32, uv[1] + (uv[3] - uv[1]) * (1.0 - y) / 2.0])
    };
    (0..k).flat_map(|i| [[at(i, -1.0), at(i + 1, -1.0), at(i + 1, 1.0)], [at(i, -1.0), at(i + 1, 1.0), at(i, 1.0)]]).collect()
}

fn quad_uv(w: f32, h: f32, uv: [f32; 4]) -> Vec<Tri> {
    let c = |x: f32, y: f32| (Vec3::new(x * w / 2.0, y * h / 2.0, 0.0), Vec3::Z, [uv[0] + (uv[2] - uv[0]) * (x + 1.0) / 2.0, uv[1] + (uv[3] - uv[1]) * (1.0 - y) / 2.0]);
    vec![[c(-1.0, -1.0), c(1.0, -1.0), c(1.0, 1.0)], [c(-1.0, -1.0), c(1.0, 1.0), c(-1.0, 1.0)]]
}

fn disk(r: f32) -> Vec<Tri> {
    let c = |t: f32| (Vec3::new(r * t.cos(), 0.0, r * t.sin()), Vec3::Y, [0.5 + t.cos() / 2.0, 0.5 + t.sin() / 2.0]);
    let o = (Vec3::ZERO, Vec3::Y, [0.5, 0.5]);
    (0..96).map(|i| [o, c(TAU * i as f32 / 96.0), c(TAU * (i + 1) as f32 / 96.0)]).collect()
}

fn rot(r: [f32; 2]) -> Quat {
    Quat::from_rotation_y(r[0].to_radians()) * Quat::from_rotation_x(r[1].to_radians())
}

fn rod(from: Vec3, to: Vec3, r: f32) -> (Vec<Tri>, Mat) {
    tube(from, to, r, 0.0)
}

fn tube(from: Vec3, to: Vec3, r: f32, bore: f32) -> (Vec<Tri>, Mat) {
    let (d, f) = (to - from, (0.25 * (r - bore)).min(0.004));
    let tris = if bore > 0.0 { lathe(&fillet(&[[bore, 0.0], [r, 0.0], [r, d.length()], [bore, d.length()]], f), None) } else { cyl(r, d.length()) };
    (tris, Mat::from_rotation_translation(Quat::from_rotation_arc(Vec3::Y, d.normalize()), from))
}

/// Tube of radius r along a Catmull-Rom spline (parallel-transport frames, capped ends).
fn cable(pts: &[Vec3], r: f32) -> Vec<Tri> {
    let n = pts.len();
    let at = |i: isize| pts[i.clamp(0, n as isize - 1) as usize];
    let mut c = vec![];
    for i in 0..n as isize - 1 {
        let (p0, p1, p2, p3) = (at(i - 1), at(i), at(i + 1), at(i + 2));
        let k = (((p2 - p1).length() / 0.02).ceil() as usize).clamp(2, 40);
        for j in 0..k {
            let t = j as f32 / k as f32;
            c.push(0.5 * (2.0 * p1 + (p2 - p0) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t + (3.0 * p1 - p0 - 3.0 * p2 + p3) * t * t * t));
        }
    }
    c.push(pts[n - 1]);
    let tan = |i: usize| (c[(i + 1).min(c.len() - 1)] - c[i.saturating_sub(1)]).normalize();
    let mut u = tan(0).any_orthonormal_vector();
    const S: usize = 12;
    let rings: Vec<Vec<(Vec3, Vec3)>> = (0..c.len()).map(|i| {
        let t = tan(i);
        u = (u - t * u.dot(t)).normalize();
        let v = t.cross(u);
        (0..S).map(|j| {
            let a = TAU * j as f32 / S as f32;
            let nn = u * a.cos() + v * a.sin();
            (c[i] + nn * r, nn)
        }).collect()
    }).collect();
    let mut out = vec![];
    for w in rings.windows(2) {
        for j in 0..S {
            let (a, b, c2, d) = (w[0][j], w[0][(j + 1) % S], w[1][(j + 1) % S], w[1][j]);
            out.push([(a.0, a.1, [0.0; 2]), (b.0, b.1, [0.0; 2]), (c2.0, c2.1, [0.0; 2])]);
            out.push([(a.0, a.1, [0.0; 2]), (c2.0, c2.1, [0.0; 2]), (d.0, d.1, [0.0; 2])]);
        }
    }
    for (i, s) in [(0, -1.0), (c.len() - 1, 1.0)] {
        let nn = tan(i) * s;
        for j in 0..S {
            out.push([(c[i], nn, [0.0; 2]), (rings[i][j].0, nn, [0.0; 2]), (rings[i][(j + 1) % S].0, nn, [0.0; 2])]);
        }
    }
    out
}

/// Cooling-water fittings run radially to two vertical manifolds at this radius.
const MANIFOLD_R: f32 = 0.24;

struct Builder {
    op: Vec<Vertex>,
    tr: Vec<Vertex>,
    objs: Vec<Obj>,
    world: Mat,
}

impl Builder {
    fn add(&mut self, mut o: Obj, tris: Vec<Tri>, m: Mat) {
        let id = self.objs.len() as u32;
        let buf = if o.color[3] < 1.0 { &mut self.tr } else { &mut self.op };
        let start = buf.len();
        for t in tris {
            let m = self.world * m;
            let mut t = t.map(|(p, n, uv)| (m.transform_point3(p), m.transform_vector3(n).normalize_or_zero(), uv));
            // Wind counter-clockwise about the intended normal (front_facing drives section shading).
            if (t[1].0 - t[0].0).cross(t[2].0 - t[0].0).dot(t[0].1 + t[1].1 + t[2].1) < 0.0 {
                t.swap(1, 2);
            }
            buf.extend(t.map(|(p, n, uv)| Vertex { p: p.into(), n: n.into(), uv, id, joints: [id; 4], weights: [1.0, 0.0, 0.0, 0.0] }));
        }
        o.range = (start as u32, (buf.len() - start) as u32);
        self.objs.push(o);
    }
}

/// Built-in instruments and rooms (TOML); anything else is read as a file path.
pub const INSTRUMENTS: [(&str, &str); 2] = [("jeol-2100", include_str!("../instruments/jeol-2100.toml")), ("talos-f200x", include_str!("../instruments/talos-f200x.toml"))];
pub const ROOMS: [(&str, &str); 2] = [("teaching-lab", include_str!("../rooms/teaching-lab.toml")), ("talos-lab", include_str!("../rooms/talos-lab.toml"))];
pub const CONSOLES: [(&str, &str); 2] = [("jeol", include_str!("../console.toml")), ("thermo", include_str!("../consoles/thermo.toml"))];

fn source(list: &[(&str, &str)], name: &str) -> Result<String, String> {
    list.iter().find(|b| b.0 == name).map_or_else(|| std::fs::read_to_string(name).map_err(|e| format!("{name}: {e}")), |b| Ok(b.1.into()))
}

impl Model {
    /// Instrument by name or path, in `room` (default: the instrument's own), at its own console unless given one.
    pub fn named(instrument: &str, room: Option<&str>, console: Option<&str>) -> Result<Self, String> {
        let i = source(&INSTRUMENTS, instrument)?;
        let key = |k: &str, d: &str| toml::from_str::<toml::Table>(&i).ok().and_then(|t| t.get(k)?.as_str().map(String::from)).unwrap_or(d.into());
        let k = console.map_or_else(|| source(&CONSOLES, &key("console", "jeol")), |c| Ok(c.into()))?;
        Self::load(&i, &source(&ROOMS, room.unwrap_or(&key("room", "teaching-lab")))?, &k)
    }

    pub fn load(instrument: &str, room: &str, console: &str) -> Result<Self, String> {
        let mut c: ColumnDef = toml::from_str(instrument).map_err(|e| format!("instrument: {e}"))?;
        let rm: RoomDef = toml::from_str(room).map_err(|e| format!("room: {e}"))?;
        let k: ConsoleDef = toml::from_str(console).map_err(|e| format!("console.toml: {e}"))?;
        for (n, v) in &rm.palette {
            c.palette.entry(n.clone()).or_insert(*v);
        }
        let at = |v: &[f32]| Mat::from_rotation_translation(Quat::from_rotation_y(v.get(2).unwrap_or(&0.0).to_radians()), Vec3::new(v[0], 0.0, v[1]));
        let place = at(&rm.instrument).inverse();
        let console = place * at(&rm.console);
        let n_inst = c.part.len();
        let l = &rm.light;
        let tone = [[l.key[0], l.key[1], l.key[2], l.haze], [l.sky[0], l.sky[1], l.sky[2], l.exposure], [l.ground[0], l.ground[1], l.ground[2], l.panels], [l.dir[0], l.dir[1], l.dir[2], 0.0]];
        let lin = |c: [f32; 3]| c.map(|x| x.powf(2.2));
        // Each half names colours from its own palette first.
        let col = |x: &Col, room: bool| match x {
            Col::Rgb(v) => Ok(lin(*v)),
            Col::Name(n) => room.then(|| rm.palette.get(n)).flatten().or(c.palette.get(n)).map(|v| lin(*v)).ok_or(format!("unknown colour {n}")),
        };
        let pal = |n: &str| lin(c.palette.get(n).copied().unwrap_or([0.5; 3]));
        let mut b = Builder { op: vec![], tr: vec![], objs: vec![], world: Mat::IDENTITY };
        let mut parts = vec![];
        let mut plates = vec![];
        let mut pc = None;
        let pat = |n: &str| PATTERNS.iter().position(|&p| p == n).unwrap_or(0) as u32;
        let fin = |n: &str| finish(n);
        // Material from a palette name: (rgb, metal, rough, pattern).
        let m_of = |n: &str| {
            let (m, r, f) = fin(n);
            (pal(n), m, r, pat(f))
        };
        let o = |part: usize, (rgb, metal, rough, pattern): ([f32; 3], f32, f32, u32), a: f32, cut: bool, role: Role| Obj { part, color: [rgb[0], rgb[1], rgb[2], a], metal, rough, pattern, tex: 0, cut, role, range: (0, 0) };
        for (i, d) in c.part.iter().chain(&rm.part).enumerate() {
            if i == n_inst {
                b.world = place;
            }
            let pi = parts.len();
            let column = !["room", "wall", "cover", ""].contains(&d.group.as_str());
            let rgb = col(&d.color, i >= n_inst)?;
            let (metal, rough, pattern) = match &d.color {
                Col::Name(n) => fin(n),
                Col::Rgb(_) => (d.metal, 0.4, ""),
            };
            let mat = (rgb, metal, d.rough.unwrap_or(rough), pat(d.pattern.as_deref().unwrap_or(pattern)));
            let base = o(pi, mat, d.alpha, column, if d.ctl.is_empty() && d.lit == 0.0 { Role::Part } else { Role::Coil });
            // Machined parts get softened edges; room surfaces stay sharp.
            let fl = d.fillet.unwrap_or(if d.group == "wall" { 0.0 } else { 0.003 });
            if let Some([n, rc, by]) = d.bolts {
                b.add(o(pi, m_of("steel"), 1.0, column, Role::Part), bolts(n as usize, rc, by, 0.006), Mat::IDENTITY);
            }
            let y = d.y.unwrap_or(0.0);
            let up = Mat::from_translation(Vec3::Y * y);
            let mut anchor = y;
            match &d.geom {
                Geom::Ring { r, h, arc } => b.add(base, ring(*r, *h, *arc, fl), up),
                Geom::Lathe { pts, arc } => b.add(base, lathe(&fillet(pts, fl.min(0.002)), *arc), up),
                Geom::Lens { r, h, bore, gap, posts } => {
                    let (r, h2, bo, g2) = (*r, h / 2.0, *bore, gap / 2.0);
                    let pi_ = bo + 0.025;
                    let mut poles = lathe(&[[bo, g2], [bo + 0.004, g2], [pi_, h2 - 0.004], [pi_, h2], [bo, h2]], None);
                    poles.extend(lathe(&[[bo, -h2], [pi_, -h2], [pi_, -h2 + 0.004], [bo + 0.004, -g2], [bo, -g2]], None));
                    b.add(o(pi, m_of("iron"), 1.0, true, Role::Part), poles, up);
                    if posts.is_empty() {
                        let t = (0.012f32).min(h / 4.0);
                        let yoke = [[pi_, h2 - t], [r - t, h2 - t], [r - t, -h2 + t], [pi_, -h2 + t], [pi_, -h2], [r, -h2], [r, h2], [pi_, h2]];
                        b.add(o(pi, mat, 1.0, true, Role::Part), lathe(&fillet(&yoke, 0.004), None), up);
                        let hc = h2 - t - 0.003;
                        b.add(o(pi, m_of("copper"), 1.0, true, Role::Coil), ring([bo + 0.03, r - t - 0.003], [-hc, hc], None, 0.002), up);
                    } else {
                        // Two closed C-shaped halves, each with its own coil; the gap between them is open to the side.
                        let t = 0.006;
                        for sg in [1.0f32, -1.0] {
                            let yy = |v: f32| sg * v;
                            let half = [[pi_, yy(h2)], [r, yy(h2)], [r, yy(g2)], [pi_ + 0.02, yy(g2)], [pi_ + 0.02, yy(g2 + t)], [r - t, yy(g2 + t)], [r - t, yy(h2 - t)], [pi_, yy(h2 - t)]];
                            b.add(o(pi, mat, 1.0, true, Role::Part), lathe(&fillet(&half, 0.003), None), up);
                            let (c0, c1) = (g2 + t + 0.002, h2 - t - 0.002);
                            b.add(o(pi, m_of("copper"), 1.0, true, Role::Coil), ring([pi_ + 0.004, r - t - 0.003], [yy(c0).min(yy(c1)), yy(c0).max(yy(c1))], None, 0.002), up);
                        }
                        for a in posts.iter().map(|a| a.to_radians()) {
                            let m = Mat::from_rotation_translation(Quat::from_rotation_y(-a), Vec3::new(a.cos(), 0.0, a.sin()) * ((pi_ + 0.02 + r) / 2.0) + Vec3::Y * y);
                            b.add(o(pi, mat, 1.0, true, Role::Part), cuboid(Vec3::new(r - 0.01 - pi_ - 0.02, 2.0 * g2, 0.02)), m.mul_mat4(&Mat::from_translation(Vec3::X * -0.005)));
                        }
                    }
                    // Outside: water in (upper) and out (lower) to the manifolds, a current connector.
                    for (deg, dy) in [(220.0f32, 0.35), (235.0, -0.35)] {
                        let (a, yy) = (deg.to_radians(), y + dy * h2);
                        let dir = Vec3::new(a.cos(), 0.0, a.sin());
                        let (t1, m1) = rod(dir * (r - 0.002) + Vec3::Y * yy, dir * (MANIFOLD_R - 0.0095) + Vec3::Y * yy, 0.0055);
                        b.add(o(pi, m_of("steel"), 1.0, true, Role::Part), t1, m1);
                    }
                    let a = 300f32.to_radians();
                    let cm = Mat::from_rotation_translation(Quat::from_rotation_y(-a), Vec3::new(a.cos(), 0.0, a.sin()) * (r + 0.012) + Vec3::Y * y);
                    b.add(o(pi, m_of("black"), 1.0, true, Role::Part), rbox(Vec3::new(0.024, (0.6 * h).min(0.05), 0.036), 0.004), cm);
                }
                Geom::Stack { n, r, t, span } => {
                    let tris = (0..*n).flat_map(|i| {
                        let yc = span[0] + (span[1] - span[0]) * i as f32 / (*n as f32 - 1.0).max(1.0);
                        ring(*r, [yc - t / 2.0, yc + t / 2.0], None, fl.min(t / 3.0))
                    });
                    anchor = (span[0] + span[1]) / 2.0;
                    b.add(base, tris.collect(), Mat::IDENTITY);
                }
                Geom::Multipole { n, r, len, w } => {
                    let tris = (0..*n).flat_map(|i| {
                        let a = TAU * (i as f32 + 0.5) / *n as f32;
                        let m = Mat::from_rotation_translation(Quat::from_rotation_y(-a), Vec3::new(a.cos(), 0.0, a.sin()) * (r + len / 2.0));
                        rbox(Vec3::new(*len, *w, *w), w / 6.0).into_iter().map(move |t| t.map(|(p, n, uv)| (m.transform_point3(p), m.transform_vector3(n), uv)))
                    });
                    b.add(base, tris.collect(), up);
                }
                Geom::Aperture { az, port } => {
                    let a = az.to_radians();
                    if let Some([r0, r1, y0, y1]) = port {
                        b.add(o(pi, m_of("steel"), 1.0, true, Role::Part), ring([*r0, *r1], [*y0, *y1], Some([az - 8.0, az + 8.0]), 0.0015), Mat::IDENTITY);
                    }
                    let dir = Vec3::new(a.cos(), 0.0, a.sin());
                    let at = |r: f32| dir * r + Vec3::Y * y;
                    let strip = Mat::from_rotation_translation(Quat::from_rotation_y(-a), at(0.077));
                    b.add(o(pi, m_of("moly"), 1.0, true, Role::Part), cuboid(Vec3::new(0.17, 0.0012, 0.012)), strip);
                    for (r0, r1, rr, c) in [(0.16, 0.30, 0.004, "steel"), (0.19, 0.25, 0.018, "paint"), (0.25, 0.258, 0.02, "steel"), (0.30, 0.325, 0.013, "black")] {
                        let (t, m) = rod(at(r0), at(r1), rr);
                        b.add(o(pi, m_of(c), 1.0, true, Role::Part), t, m);
                    }
                }
                Geom::Cube { size, at, rot: r } => {
                    anchor = d.y.unwrap_or(at[1]);
                    b.add(base, rbox(Vec3::from(*size), fl.max(if d.group == "wall" { 0.0 } else { 0.004 })), Mat::from_rotation_translation(rot(*r), Vec3::from(*at)));
                }
                Geom::Rod { from, to, r, bore } => {
                    anchor = d.y.unwrap_or((from[1] + to[1]) / 2.0);
                    let (t, m) = tube(Vec3::from(*from), Vec3::from(*to), *r, *bore);
                    b.add(base, t, m);
                }
                Geom::Cable { pts, r } => {
                    anchor = d.y.unwrap_or(pts[0][1]);
                    b.add(base, cable(&pts.iter().map(|p| Vec3::from(*p)).collect::<Vec<_>>(), *r), Mat::IDENTITY);
                }
                Geom::Screen { tex, at, size, disk: rd, rot: r, uv, text, ink, plate, bend } => {
                    let uvr = uv.unwrap_or([0.0, 0.0, 1.0, 1.0]);
                    let tris = if *rd > 0.0 { disk(*rd) } else if *bend > 0.0 { bent_uv(size[0], size[1], uvr, *bend) } else { quad_uv(size[0], size[1], uvr) };
                    // Printed ink is blended over its surface (transparent pass) and never cut; a display in the column is no room monitor.
                    let a = if *tex == 4 { 0.999 } else { base.color[3] };
                    let mt = Mat::from_rotation_translation(rot(*r), Vec3::from(*at));
                    b.add(Obj { tex: *tex, cut: base.cut && *tex < 4, color: [base.color[0], base.color[1], base.color[2], a], ..base }, tris, mt);
                    if *tex == 5 {
                        pc = Some((pi, b.world * mt, *size));
                    }
                    if let (4, Some(uv)) = (*tex, uv) {
                        plates.push(Plate { uv: *uv, text: text.clone(), ink: ink.unwrap_or([0.95; 3]), bg: *plate });
                    }
                }
            }
            parts.push(Part { name: d.name.clone(), info: d.info.clone(), ctl: d.ctl.clone(), reference: d.reference, lit: d.lit, glow: lin(d.glow.unwrap_or([1.0, 0.55, 0.2])), y: anchor, column, wall: d.group == "wall", cover: d.group == "cover", lo: Vec3::ZERO, hi: Vec3::ZERO, lifts: d.lifts });
        }
        b.world = Mat::IDENTITY;
        let mut pad_ink = [0.91; 3];
        let mut pad_font = 1.0;
        let mut pad_glow = false;

        // Console: sloped pads with knobs on a grid; names printed on the pad (ink atlas, one pad per half).
        let mut knobs = vec![];
        for (padi, p) in k.pad.iter().enumerate() {
            let q = Quat::from_mat4(&console) * Quat::from_rotation_x(p.tilt.to_radians());
            let pc = console.transform_point3(Vec3::from(p.at));
            let pi = parts.len();
            {
                let (w, d, f) = (p.size[0], p.size[2], 0.008);
                let u0 = padi as f32 * 0.5;
                let uvr = [u0 + 0.5 * f / w, PAD_V * f / d, u0 + 0.5 * (1.0 - f / w), PAD_V * (1.0 - f / d)];
                // Flat on the pad's top face (or its face plate), 0.4 mm above it.
                let lift = p.size[1] / 2.0 + 0.0004 + p.face.map_or(0.0, |_| 0.002);
                let top = Mat::from_rotation_translation(q, pc) * Mat::from_translation(Vec3::Y * lift) * Mat::from_rotation_x(-PI / 2.0);
                let ink = Obj { part: 0, color: [1.0, 1.0, 1.0, 0.999], metal: 0.0, rough: 0.5, pattern: 0, tex: 4, cut: false, role: Role::Part, range: (0, 0) };
                if !p.hidden {
                    b.add(Obj { part: pi, ..ink }, quad_uv(w - 2.0 * f, d - 2.0 * f, uvr), top);
                }
            }
            parts.push(Part { name: match p.name.as_str() { "L" => "Left control panel".into(), "R" => "Right control panel".into(), n => format!("{n} controls") }, info: String::new(), ctl: String::new(), reference: 0.0, lit: 0.0, glow: [0.0; 3], y: pc.y, column: false, wall: false, cover: false, lo: Vec3::ZERO, hi: Vec3::ZERO, lifts: false });
            let skin = |c: [f32; 3], rough: f32| (lin(c), 0.0, rough, 0);
            let body = p.body.map_or(m_of("dark"), |c| skin(c, 0.3));
            let pm = Mat::from_rotation_translation(q, pc);
            // Plan shape: a rounded box, or a stadium half (round outer end) for hand panels.
            // Hand panels (`end`): one D-shaped half (straight inner edge, round outer end) extruded as a solid; the face
            // is the same outline shrunk in depth from the back (so its round end becomes the curve the light band follows).
            let d_shape = |w: f32, d: f32| -> Vec<Vec2> {
                let (sg, r) = (if p.end.as_deref() == Some("left") { -1.0 } else { 1.0 }, d / 2.0);
                let c = sg * (w / 2.0 - r);
                let mut v = vec![Vec2::new(-sg * w / 2.0, r), Vec2::new(-sg * w / 2.0, -r)];
                v.extend((0..=32).map(|i| -PI / 2.0 + PI * i as f32 / 32.0).map(|t| Vec2::new(c + sg * r * t.cos(), r * t.sin())));
                v
            };
            let face_of = |v: &[Vec2]| -> Vec<Vec2> {
                let (inset, r) = (0.012, p.size[2] / 2.0);
                let (sx, sz) = ((p.size[0] - 2.0 * inset) / p.size[0], (p.size[2] - 2.0 * inset) / p.size[2] * p.face_depth.unwrap_or(1.0));
                v.iter().map(|q| Vec2::new(q.x * sx, -r + inset + (q.y + r) * sz)).collect()
            };
            let slab = |w: f32, d: f32, h: f32, y: f32, fr: f32| -> Vec<(Vec<Tri>, Mat)> {
                match p.end {
                    Some(_) => vec![(extrude(&d_shape(w, d), h), pm * Mat::from_translation(Vec3::Y * y))],
                    None => vec![(rbox(Vec3::new(w, h, d), fr), pm * Mat::from_translation(Vec3::Y * y))],
                }
            };
            for (t, mm) in if p.hidden { vec![] } else { slab(p.size[0], p.size[2], p.size[1], 0.0, p.round.unwrap_or(0.008)) } {
                b.add(o(pi, body, 1.0, false, Role::Part), t, mm);
            }
            if let (Some(f), false) = (p.face, p.hidden) {
                let y = p.size[1] / 2.0 + 0.001;
                if p.end.is_some() {
                    let fo = face_of(&d_shape(p.size[0], p.size[2]));
                    b.add(o(pi, skin(f, 0.75), 1.0, false, Role::Part), extrude(&fo, 0.002), pm * Mat::from_translation(Vec3::Y * y));
                } else {
                    let inset = p.round.unwrap_or(0.008) + 0.004;
                    b.add(o(pi, skin(f, 0.75), 1.0, false, Role::Part), rbox(Vec3::new(p.size[0] - 2.0 * inset, 0.002, p.size[2] - 2.0 * inset), 0.0008), pm * Mat::from_translation(Vec3::Y * y));
                }
                for v in p.pills.iter().filter(|v| v.len() == 3) {
                    // Recessed ring around a single button.
                    b.add(o(pi, skin(f.map(|x| x * 0.88), 0.6), 1.0, false, Role::Part), ring([v[2] * p.pitch - 0.0018, v[2] * p.pitch], [-0.0005, 0.0005], None, 0.0002), pm * Mat::from_translation(Vec3::new(v[0] * p.pitch, p.size[1] / 2.0 + 0.0025, v[1] * p.pitch)));
                }
                for v in p.pills.iter().filter(|v| v.len() >= 4) {
                    let (a, c, e, g) = (v[0], v[1], v[2], v[3]);
                    let col = if v.len() >= 7 { skin([v[4], v[5], v[6]], 0.4) } else { body };
                    let (cx, cz, pw, pd) = ((a + e) / 2.0 * p.pitch, (c + g) / 2.0 * p.pitch, (e - a).abs() * p.pitch, (g - c).abs() * p.pitch);
                    // Stadium-shaped surround: a box with half-discs at both ends.
                    let (rr, y) = (pd / 2.0, p.size[1] / 2.0 + 0.0025);
                    b.add(o(pi, col, 1.0, false, Role::Part), rbox(Vec3::new((pw - pd).max(0.001), 0.001, pd), 0.0004), pm * Mat::from_translation(Vec3::new(cx, y, cz)));
                    for (sg, arc) in [(-1.0f32, [90.0, 270.0]), (1.0, [-90.0, 90.0])] {
                        b.add(o(pi, col, 1.0, false, Role::Part), ring([0.0, rr], [-0.0005, 0.0005], Some(arc), 0.0002), pm * Mat::from_translation(Vec3::new(cx + sg * (pw - pd) / 2.0, y, cz)));
                    }
                }
            }
            if !p.hidden {
                pad_ink = p.ink.map(|c| c.map(|x| x.powf(2.2))).unwrap_or(if p.face.or(p.body).is_some_and(|c| c.iter().sum::<f32>() > 1.5) { [0.2; 3] } else { [0.91; 3] });
                pad_font = p.font.unwrap_or(1.0);
                pad_glow = p.ink.is_some();
            }
            // Flush corner fasteners anchor the removable panel in the desk.
            for x in [-1.0, 1.0] {
                if p.round.is_some() || p.hidden {
                    break;
                }
                for z in [-1.0, 1.0] {
                    let mount = Mat::from_rotation_translation(q, pc + q * Vec3::new(x * (p.size[0] / 2.0 - 0.011), p.size[1] / 2.0, z * (p.size[2] / 2.0 - 0.011)));
                    b.add(o(pi, m_of("steel"), 1.0, false, Role::Part), bolts(1, 0.0, 0.0, 0.002), mount);
                    b.add(o(pi, m_of("black"), 1.0, false, Role::Part), cuboid(Vec3::new(0.0025, 0.0003, 0.0006)), mount * Mat::from_translation(Vec3::Y * 0.002));
                }
            }
            for kd in k.knob.iter().filter(|kd| kd.pad == p.name) {
                let ki = knobs.len();
                let c = pc + q * Vec3::new(kd.at[0] * p.pitch, p.size[1] / 2.0, kd.at[1] * p.pitch);
                let m = Mat::from_rotation_translation(q, c);
                let (r, h) = match (kd.style.as_str(), p.knob.is_some()) {
                    ("big", false) => (0.023, 0.022),
                    ("ball", false) => (0.024, 0.018),
                    ("button", false) => (0.013, 0.010),
                    (_, false) => (0.016, 0.018),
                    ("big", true) => (0.015, 0.017),
                    ("ball", true) => (0.020, 0.012),
                    ("button", true) => (0.0095, 0.0055),
                    (_, true) => (0.011, 0.015),
                };
                let r = kd.size.unwrap_or(r);
                match (kd.style.as_str(), p.knob) {
                    _ if p.hidden => {}
                    ("button", Some(kc)) => {
                        let cap = kd.color.unwrap_or(kc);
                        // Domed cap with a rounded shoulder.
                        let dome: Vec<[f32; 2]> = [[0.0, 0.0], [r, 0.0], [r, 0.8 * h], [0.93 * r, 0.95 * h], [0.75 * r, h], [0.0, h]].to_vec();
                        b.add(o(pi, skin(cap, 0.3), 1.0, false, Role::Turn(ki)), lathe(&dome, None), m);
                        // Cap marking, light on dark caps and dark on light ones.
                        let ink = lin(if cap.iter().sum::<f32>() < 1.0 { [0.9; 3] } else { [0.25, 0.26, 0.28] });
                        let top = m * Mat::from_translation(Vec3::Y * (h + 0.0002));
                        let bar = |w: f32, d: f32| cuboid(Vec3::new(w, 0.0004, d));
                        match kd.mark.as_str() {
                            "minus" => b.add(o(pi, (ink, 0.0, 0.5, 0), 1.0, false, Role::Turn(ki)), bar(0.7 * r, 0.12 * r), top),
                            "plus" => {
                                b.add(o(pi, (ink, 0.0, 0.5, 0), 1.0, false, Role::Turn(ki)), bar(0.7 * r, 0.12 * r), top);
                                b.add(o(pi, (ink, 0.0, 0.5, 0), 1.0, false, Role::Turn(ki)), bar(0.12 * r, 0.7 * r), top);
                            }
                            "dot" => b.add(o(pi, (lin([0.22, 0.22, 0.23]), 0.0, 0.5, 0), 1.0, false, Role::Turn(ki)), ring([0.0, 0.26 * r], [0.0, 0.0004], None, 0.0001), top),
                            _ => {}
                        }
                        if let Some([lx, lz]) = kd.led {
                            b.add(o(pi, (lin([0.30, 0.26, 0.05]), 0.0, 0.1, 0), 1.0, false, Role::Led(ki)), ring([0.0, 0.0013], [0.0, 0.0009], None, 0.0002), m * Mat::from_translation(Vec3::new(lx * p.pitch, 0.0022, lz * p.pitch)));
                        }
                    }
                    ("ball", Some(_)) if kd.mark == "joystick" => {
                        // Stage joystick: a dark base disc and a rounded black stick.
                        b.add(o(pi, (lin([0.16, 0.16, 0.17]), 0.0, 0.4, 0), 1.0, false, Role::Part), ring([0.0, r * 1.15], [0.0, 0.004], None, 0.001), m);
                        let stick = fillet(&[[0.0, 0.0], [0.45 * r, 0.0], [0.6 * r, 0.026], [0.45 * r, 0.034], [0.0, 0.035]], 0.003);
                        b.add(o(pi, (lin(p.ball.unwrap_or([0.1; 3])), 0.0, 0.35, 0), 1.0, false, Role::Turn(ki)), lathe(&stick, None), m * Mat::from_translation(Vec3::Y * 0.004));
                        b.add(o(pi, body, 1.0, false, Role::Part), ring([r * 1.15 + 0.001, r + 0.024], [0.0, 0.003], None, 0.001), m);
                    }
                    ("ball", Some(_)) => {
                        let pts: Vec<[f32; 2]> = (0..=16).map(|i| PI * (i as f32 / 16.0 - 0.5)).map(|t| [r * t.cos(), r * t.sin() + 0.004]).collect();
                        b.add(o(pi, (lin(p.ball.unwrap_or([0.7; 3])), 0.0, 0.32, 0), 1.0, false, Role::Turn(ki)), lathe(&pts, None), m);
                        b.add(o(pi, body, 1.0, false, Role::Part), ring([r + 0.001, r + 0.024], [0.0, 0.003], None, 0.001), m);
                    }
                    (s, Some(kc)) if s != "ball" => {
                        // Smooth light-grey cylinder, slightly domed, with a dark index dot.
                        let cyl = fillet(&[[0.0, 0.0], [r, 0.0], [r, 0.92 * h], [0.85 * r, h], [0.0, h]], 0.0015);
                        b.add(o(pi, skin(kc, 0.3), 1.0, false, Role::Turn(ki)), lathe(&cyl, None), m);
                        // Darker skirt at the base, as on the Thermo knobs.
                        b.add(o(pi, skin(kc.map(|x| x * 0.7), 0.4), 1.0, false, Role::Turn(ki)), ring([0.0, r + 0.0006], [0.0, 0.25 * h], None, 0.0005), m);
                    }
                    _ => match kd.style.as_str() {
                    "button" => {
                        b.add(o(pi, (lin([0.28, 0.29, 0.31]), 0.0, 0.3, 0), 1.0, false, Role::Turn(ki)), rbox(Vec3::new(0.03, h, 0.022), 0.003), m * Mat::from_translation(Vec3::Y * h / 2.0));
                        b.add(o(pi, (lin([0.1, 0.3, 0.1]), 0.0, 0.1, 0), 1.0, false, Role::Led(ki)), rbox(Vec3::new(0.01, 0.003, 0.005), 0.001), m * Mat::from_translation(Vec3::new(0.0, h + 0.0015, -0.006)));
                    }
                    "ball" => {
                        let pts: Vec<[f32; 2]> = (0..=16).map(|i| PI * (i as f32 / 16.0 - 0.5)).map(|t| [r * t.cos(), r * t.sin() + 0.004]).collect();
                        b.add(o(pi, (lin(p.ball.unwrap_or([0.45, 0.06, 0.05])), 0.0, 0.08, 0), 1.0, false, Role::Turn(ki)), lathe(&pts, None), m);
                        b.add(o(pi, m_of("black"), 1.0, false, Role::Part), ring([r + 0.001, r + 0.006], [0.0, 0.006], None, 0.0015), m);
                    }
                    _ => {
                        b.add(o(pi, m_of("black"), 1.0, false, Role::Part), ring([r * 0.75, r + 0.0015], [-0.0005, 0.001], None, 0.0005), m);
                        // Knurled anodised skirt, brushed aluminium cap, white index line.
                        let body = fillet(&[[0.0, 0.0], [r, 0.0], [r, 0.7 * h], [0.0, 0.7 * h]], 0.0015);
                        b.add(o(pi, (lin([0.07, 0.07, 0.08]), 1.0, 0.38, pat("knurl")), 1.0, false, Role::Turn(ki)), lathe(&body, None), m);
                        let cap = fillet(&[[0.0, 0.7 * h], [0.86 * r, 0.7 * h], [0.8 * r, h], [0.0, h]], 0.001);
                        b.add(o(pi, (lin([0.62, 0.63, 0.66]), 1.0, 0.22, pat("turned")), 1.0, false, Role::Turn(ki)), lathe(&cap, None), m);
                        b.add(o(pi, (lin([0.95, 0.95, 0.9]), 0.0, 0.4, 0), 1.0, false, Role::Turn(ki)), cuboid(Vec3::new(0.0025, 0.0016, 0.7 * r)), m * Mat::from_translation(Vec3::new(0.0, h + 0.0008, -0.4 * r)));
                    }
                    },
                }
                // Name printed just below (towards the operator) the control.
                let (lx, lz) = match kd.label_at {
                    Some([dx, dz]) => ((kd.at[0] + dx) * p.pitch, (kd.at[1] + dz) * p.pitch),
                    None => (kd.at[0] * p.pitch, kd.at[1] * p.pitch + r + 0.009),
                };
                let at = |x: f32, z: f32| Vec2::new(padi as f32 * 0.5 + 0.5 * (x / p.size[0] + 0.5), PAD_V * (z / p.size[2] + 0.5));
                let (uv, cuv) = (at(lx, lz), at(kd.at[0] * p.pitch, kd.at[1] * p.pitch));
                knobs.push(Knob { def: kd.clone(), uv, cuv, c: c + q * Vec3::Y * (h / 2.0), axis: q * Vec3::Y, r, height: h, label: c + q * Vec3::new(0.0, 0.0, r + 0.006), hidden: p.hidden });
            }
        }

        #[cfg(feature = "vr")]
        {
            // Headset controllers and the pointer beam: drawn only when the headset frontend sets their pose.
            let pi = parts.len();
            parts.push(Part { name: "Controllers".into(), info: String::new(), ctl: String::new(), reference: 0.0, lit: 0.0, glow: [0.0; 3], y: 0.0, column: false, wall: false, cover: false, lo: Vec3::ZERO, hi: Vec3::ZERO, lifts: false });
            let ctrl = Obj { part: pi, color: [0.05, 0.05, 0.055, 1.0], metal: 0.0, rough: 0.35, pattern: 0, tex: 0, cut: false, role: Role::Hand(0), range: (0, 0) };
            let mut extra = Builder { op: vec![], tr: vec![], objs: vec![], world: Mat::IDENTITY };
            extra.objs.extend((0..b.objs.len()).map(|_| Obj { range: (0, 0), ..ctrl }));
            extra.add(Obj { role: Role::Hand(0), ..ctrl }, rbox(Vec3::new(0.035, 0.03, 0.11), 0.012), Mat::IDENTITY);
            extra.add(Obj { role: Role::Hand(1), ..ctrl }, rbox(Vec3::new(0.035, 0.03, 0.11), 0.012), Mat::IDENTITY);
            // Beam: 1 m along -z, scaled to the hit distance per frame.
            extra.add(Obj { role: Role::Hand(2), color: [0.3, 0.8, 1.0, 1.0], ..ctrl }, cyl(0.0012, 1.0), Mat::from_rotation_x(-std::f32::consts::FRAC_PI_2));
            let base = b.op.len() as u32;
            for mut ob in extra.objs.drain(b.objs.len()..) {
                ob.range.0 += base;
                b.objs.push(ob);
            }
            b.op.extend(extra.op);
        }
        let n_opaque = b.op.len() as u32;
        for ob in &mut b.objs {
            if ob.color[3] < 1.0 {
                ob.range.0 += n_opaque;
            }
        }
        let mut verts = b.op;
        verts.extend(b.tr);
        for (i, p) in parts.iter_mut().enumerate() {
            let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for ob in b.objs.iter().filter(|ob| ob.part == i) {
                for v in &verts[ob.range.0 as usize..(ob.range.0 + ob.range.1) as usize] {
                    lo = lo.min(v.p.into());
                    hi = hi.max(v.p.into());
                }
            }
            (p.lo, p.hi) = (lo, hi);
        }
        let hinge = parts.iter().filter(|p| p.lifts).fold(Vec3::new(0.0, f32::MAX, f32::MAX), |h, p| Vec3::new(0.0, h.y.min(p.lo.y), h.z.min(p.lo.z)));
        let pad_w = k.pad.first().map_or(0.4, |p| p.size[0]);
        let walls = parts.iter().filter(|p| p.wall);
        let centre = walls.clone().fold(Vec3::MAX, |a, p| a.min(p.lo)).lerp(walls.fold(Vec3::MIN, |a, p| a.max(p.hi)), 0.5);
        let window = c.window.map(|w| [w.lean, w.bino, w.screen].map(Vec3::from));
        Ok(Self { verts, n_opaque, objs: b.objs, parts, knobs, specimen: c.specimen, hinge, plates, pc, pad_w, scope: c.scope, console, place, tone, centre, window, pad_ink, pad_font, pad_glow })
    }

    /// Nearest opaque part hit by a ray; `dy` per-part explode offsets; `cut` removes the
    /// 90 deg wedge facing direction `cut` (same test as the shader).
    pub fn pick(&self, o: Vec3, d: Vec3, dy: &[f32], cut: Option<Vec2>) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (pi, p) in self.parts.iter().enumerate() {
            let o = o - Vec3::Y * dy[pi];
            let (t0, t1) = ((p.lo - o) / d, (p.hi - o) / d);
            let (tn, tf) = (t0.min(t1).max_element(), t0.max(t1).min_element());
            if tn > tf || tf < 0.0 || best.is_some_and(|b| tn > b.1) {
                continue;
            }
            // Knob meshes are picked by the caller's sphere test, never as their pad.
            for ob in self.objs.iter().filter(|ob| ob.part == pi && ob.color[3] >= 1.0 && matches!(ob.role, Role::Part | Role::Coil)) {
                for t in self.verts[ob.range.0 as usize..(ob.range.0 + ob.range.1) as usize].chunks_exact(3) {
                    let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(t[i].p));
                    if let Some(s) = ray_tri(o, d, a, b, c) {
                        let h = o + d * s;
                        let cut_away = cut.is_some_and(|c| ob.cut && h.x * c.x + h.z * c.y > (h.z * c.x - h.x * c.y).abs());
                        if !cut_away && best.is_none_or(|b| s < b.1) {
                            best = Some((pi, s));
                        }
                    }
                }
            }
        }
        best
    }
}

fn ray_tri(o: Vec3, d: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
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
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 1e-4).then_some(t)
}
