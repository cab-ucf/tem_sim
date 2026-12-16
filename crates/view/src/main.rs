//! TEM console: room and instrument in 3D (wgpu) under an egui overlay; simulation on its own thread
//! (browser: stepped once per frame on the page's thread, labs chosen by URL hash, e.g. `#03-au-hrtem`).
//! `tem-view [scenario.toml]`, F1 lists every control. Geometry is data: instruments/*.toml placed in rooms/*.toml, console.toml
//! (embedded; TEM_INSTRUMENT / TEM_ROOM pick a built-in by name or a file, TEM_CONSOLE a file). Headless capture:
//! TEM_SHOT=out.ppm [TEM_VIEW=inspect,cut,explode,beam,panel,live,help,overlay,lean,bino,dark] [TEM_WAIT=seconds]
//! [TEM_INPUT="at 1028,600; wheel 4; click; key M; key W; hold W 60; press; move 0,-50; up"] (one step per frame
//! from t = 2 s).
//! Instructor/agent control on stdin: "key value" lines, e.g. `fault.a1_x 3e-8`. `--attach`: the engine is elsewhere
//! (Python's `Sim.show()`): frames on stdin (`tem::frame`), knob turns out on stdout.
#[cfg(test)]
mod audit;
#[cfg(test)]
mod knob_audit;
mod ao;
mod gpu;
mod ink;
mod model;
mod operator;
#[cfg(target_arch = "wasm32")]
mod worker;
#[cfg(feature = "vr")]
mod vr;

use eframe::egui::{self, Align2, Color32, FontId, Key, Pos2, Rect, Stroke, pos2, vec2};
use glam::{Mat4, Vec2, Vec3};
use model::{Model, Role};
use std::{collections::{BTreeMap, VecDeque}, sync::mpsc, time::Duration};
use tem::frame::Frame;
use web_time::Instant;

const DT: f64 = 1.0 / 30.0;
/// Operator's eye relative to the console origin (the console stands where the room puts it).
/// Seated eye in console coordinates: leaning in over the desk, ~0.55 m from the panels so their lettering reads.
const SEAT: Vec3 = Vec3::new(0.0, 1.22, 1.0);
/// Physics preset of the instrument on show; labs restarted later keep it.
static INSTRUMENT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
/// Explode: column parts rise by explode * (y - EXPLODE_Y).
const EXPLODE_Y: f32 = 0.80;
/// Radial exaggeration of the drawn illumination envelope.
const BEAM_X: f32 = 40.0;
const ORANGE: Color32 = Color32::from_rgb(255, 160, 50);
const BLUE: Color32 = Color32::from_rgb(110, 180, 255);
const DIM: Color32 = Color32::from_gray(160);

type Pump = Option<Box<dyn FnMut() -> bool>>;

/// Lab restarts: the new simulation and the lab it was built from (a browser worker rebuilds it by name).
type Restart = (twin_core::Sim, &'static str);
type Link = (mpsc::Sender<(String, f64)>, mpsc::Sender<Restart>, mpsc::Receiver<Frame>, Pump);

/// Built-in lab by name (`n`: grid size); unknown names get a default scenario.
fn lab(name: &str, n: u32) -> Result<twin_core::Scenario, String> {
    let mut s: twin_core::Scenario = LABS.iter().find(|l| l.0 == name).map_or(Ok(Default::default()), |l| toml::from_str(l.1)).map_err(|e| e.to_string())?;
    s.extra.insert("n".into(), (n as i64).into());
    if let Some(i) = INSTRUMENT.get() {
        s.extra.entry("instrument").or_insert(i.clone().into());
    }
    Ok(s)
}

/// Simulation paced to wall-clock time (dose rate and drift are per second): its own thread natively;
/// in the browser the returned pump steps it, in a worker when the page provides one, else once per frame.
fn spawn_sim(mut sim: twin_core::Sim, notify: impl Fn() + Send + 'static) -> Link {
    let (tx, crx) = mpsc::channel::<(String, f64)>();
    let (stx, srx) = mpsc::channel::<Restart>();
    let (ftx, frx) = mpsc::sync_channel(1);
    let (mut last, mut seen) = (Instant::now(), 0);
    let mut tick = move || {
        let t0 = Instant::now();
        if let Ok((s, _)) = srx.try_recv() {
            sim = s; // lab (re)start
            last = t0;
        }
        loop {
            match crx.try_recv() {
                Ok((k, v)) => {
                    sim.input(&k, v);
                    seen += 1;
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return false,
            }
        }
        tem::step_live(&mut sim, t0.duration_since(last).as_secs_f64());
        last = t0;
        let _ = ftx.try_send(Frame::of(&sim, seen));
        notify();
        true
    };
    if cfg!(target_arch = "wasm32") {
        return (tx, stx, frx, Some(Box::new(tick)));
    }
    std::thread::spawn(move || {
        let mut t0 = Instant::now();
        while tick() {
            std::thread::sleep(Duration::from_secs_f64(DT).saturating_sub(t0.elapsed()));
            t0 = Instant::now();
        }
    });
    (tx, stx, frx, None)
}

/// The first frame of an engine elsewhere (`--attach`), waiting for the console.
#[cfg(not(target_arch = "wasm32"))]
static ATTACHED: std::sync::Mutex<Option<Frame>> = std::sync::Mutex::new(None);

/// `--attach`: the engine is elsewhere (a Python `temtwin` session): frames arrive on stdin, the console's control
/// changes leave as `key value` lines on stdout. Labs restart only an engine of the console's own.
#[cfg(not(target_arch = "wasm32"))]
fn attach(ctx: egui::Context, first: Frame) -> Link {
    use std::io::Write;
    let (tx, crx) = mpsc::channel::<(String, f64)>();
    let (ftx, frx) = mpsc::channel();
    let _ = ftx.send(first);
    std::thread::spawn(move || {
        let mut i = std::io::stdin().lock();
        while let Ok(f) = Frame::read(&mut i) {
            if ftx.send(f).is_err() {
                break;
            }
            ctx.request_repaint();
        }
    });
    std::thread::spawn(move || {
        let mut o = std::io::stdout().lock();
        for (k, v) in crx {
            if writeln!(o, "{k} {v}").and_then(|_| o.flush()).is_err() {
                break;
            }
        }
    });
    (tx, mpsc::channel().0, frx, None)
}

/// Course labs, built in so every build (and the single-file page) can start them.
macro_rules! labs { ($($f:literal),*) => { &[$(($f, include_str!(concat!("../../../scenarios/", $f, ".toml")))),*] } }
const LABS: &[(&str, &str)] = labs!("00-tutorial", "01-illumination", "02-thon-astigmatism", "03-au-hrtem", "04-si-gate-stack", "05-saed", "06-neuron", "07-cryo", "08-stem", "09-bench-stig");

#[derive(Clone, Copy, PartialEq)]
enum View {
    Seat,
    Inspect,
    /// Standing: walk the room (W A S D), look by dragging, reach any control.
    Walk,
}

#[derive(Clone, Copy, PartialEq)]
enum Hit {
    Knob(usize),
    Part(usize),
}

/// Seat: head yaw/pitch/fov. Inspect: orbit (az, el, dist) about height ty on the optical axis.
/// Walk: standing at (wx, wz), heading wyaw, looking up or down by pitch.
#[derive(Clone, Copy)]
struct Cam {
    yaw: f32,
    pitch: f32,
    fov: f32,
    az: f32,
    el: f32,
    dist: f32,
    ty: f32,
    wx: f32,
    wz: f32,
    wyaw: f32,
}

/// Standing eye height (m).
const STAND: f32 = 1.62;

impl Cam {
    fn approach(&mut self, g: &Cam, a: f32) {
        for (x, y) in [(&mut self.yaw, g.yaw), (&mut self.pitch, g.pitch), (&mut self.fov, g.fov), (&mut self.az, g.az), (&mut self.el, g.el), (&mut self.dist, g.dist), (&mut self.ty, g.ty), (&mut self.wx, g.wx), (&mut self.wz, g.wz), (&mut self.wyaw, g.wyaw)] {
            *x += (y - *x) * a;
        }
    }
    fn pose(&self, v: View, seat: Mat4) -> (Vec3, Vec3, f32) {
        match v {
            View::Seat => (seat.transform_point3(SEAT), seat.transform_vector3(Vec3::new(self.yaw.sin() * self.pitch.cos(), self.pitch.sin(), -self.yaw.cos() * self.pitch.cos())), self.fov),
            View::Inspect => {
                let off = Vec3::new(self.az.sin() * self.el.cos(), self.el.sin(), self.az.cos() * self.el.cos()) * self.dist;
                (Vec3::Y * self.ty + off, -off.normalize(), 0.75)
            }
            View::Walk => (Vec3::new(self.wx, STAND, self.wz), Vec3::new(self.wyaw.sin() * self.pitch.cos(), self.pitch.sin(), -self.wyaw.cos() * self.pitch.cos()), self.fov),
        }
    }
}

struct Proj {
    vp: Mat4,
    rect: Rect,
    /// Pixels per metre at 1 m.
    f: f32,
}

impl Proj {
    fn screen(&self, p: Vec3) -> Option<Pos2> {
        let c = self.vp * p.extend(1.0);
        (c.w > 1e-4).then(|| pos2(self.rect.left() + (c.x / c.w + 1.0) * 0.5 * self.rect.width(), self.rect.top() + (1.0 - c.y / c.w) * 0.5 * self.rect.height()))
    }
    fn ray(&self, s: Pos2) -> (Vec3, Vec3) {
        let n = Vec2::new((s.x - self.rect.left()) / self.rect.width() * 2.0 - 1.0, 1.0 - (s.y - self.rect.top()) / self.rect.height() * 2.0);
        let inv = self.vp.inverse();
        let (a, b) = (inv.project_point3(n.extend(0.0)), inv.project_point3(n.extend(1.0)));
        (a, (b - a).normalize())
    }
}

struct App {
    m: Model,
    gpu: gpu::Gpu,
    queue: wgpu::Queue,
    dev: wgpu::Device,
    ink: ink::Ink,
    /// Walking towards a tapped spot on the floor (room x, z in instrument coordinates).
    walk_to: Option<Vec2>,
    /// Last control-PC repaint (sim time) and content key.
    pc: (f64, u64),
    /// Floating help (toolbar, key letters, values, part labels, status line); off = immersive.
    overlay: bool,
    /// Leaning in (0..1), looking through the binoculars, room lights (1 on, dimmed for the phosphor).
    lean: f32,
    bino: bool,
    lights: f32,
    /// Headless captures: hold the lean.
    lean_hold: bool,
    /// Headless captures: a fixed camera (TEM_CAM = "eye x,y,z, target x,y,z, vertical fov deg[, roll deg]", room
    /// coordinates): eye, direction, fov, up.
    fixed: Option<(Vec3, Vec3, f32, Vec3)>,
    /// The control PC's screen as an egui texture (for its enlarged window).
    pc_tex: Option<egui::TextureId>,
    /// Session title on the control PC (scenario name).
    title: String,
    /// Control PC: pending pointer events, pointer on it, open tab.
    pc_ev: Vec<egui::Event>,
    pc_on: bool,
    pc_tab: usize,
    pc_release: Option<Pos2>,
    pc_down: bool,
    /// Headset controllers: left hand, right hand, pointer beam (world transforms; None = hidden).
    hands: [Option<Mat4>; 3],
    operator: operator::Operator,
    tx: mpsc::Sender<(String, f64)>,
    rx: mpsc::Receiver<Frame>,
    pump: Pump,
    /// stdin "key value" lines, applied through the same path as knobs.
    ext: mpsc::Receiver<(String, f64)>,
    script: VecDeque<String>,
    cursor: Option<Pos2>,
    vals: BTreeMap<String, f64>,
    obs: BTreeMap<String, f64>,
    t: f64,
    ang: Vec<f32>,
    /// Knob on the mouse wheel (orange) and on W/S + A/D (blue).
    wheel: Option<usize>,
    wheel_anchor: Option<(Pos2, usize)>,
    keys: Option<usize>,
    hover: Option<Hit>,
    sel: Option<usize>,
    view: View,
    cam: Cam,
    goal: Cam,
    from: (Vec3, Vec3, f32),
    blend: f32,
    pose: (Vec3, Vec3),
    cut: bool,
    explode_on: bool,
    explode: f32,
    beam: bool,
    panel: bool,
    live: bool,
    help: bool,
    specimens: bool,
    report: bool,
    /// Control changes sent to the engine: while frames have seen fewer, the knobs keep their own values.
    sent: u64,
    added: u64,
    names: Vec<String>,
    goals: Vec<(twin_core::Goal, f64, bool)>,
    ordered: bool,
    gpu_n: u32,
    lab: Option<&'static str>,
    stx: mpsc::Sender<Restart>,
    drag: Option<(usize, egui::Vec2)>,
    scroll: egui::Vec2,
    last: Option<Frame>,
    fresh: bool,
    tex: [Option<egui::TextureHandle>; 2],
    shot: Option<(String, f64, bool)>,
    start: Instant,
    fps: f32,
    last_t: f64,
    /// Fine steps (x0.1) without a keyboard; the knob last turned and when, for its value label.
    fine: bool,
    /// Eye sensitivity (1 light-adapted); the value last sent to the simulation's phosphor display.
    eye: f32,
    eye_sent: f32,
    turned: Option<(usize, f64)>,
    /// Hand-panel state: stigmator target (0 off, 1 objective, 2 condenser), dark field on with the stored
    /// bright- and dark-field beam tilts, and the focus / multifunction / stage step levels (0 = default, x2 each).
    hp: HandPanel,
}

#[derive(Default)]
struct HandPanel {
    stig: u8,
    df: bool,
    tilts: [[f64; 2]; 2],
    focus: i32,
    multi: i32,
    speed: i32,
    /// Intensity knob and trackball sensitivity levels (0 = the default step).
    int: i32,
    ball: i32,
}

fn num(v: f64) -> String {
    match v.abs() {
        a if a >= 100.0 => format!("{v:.0}"),
        a if a >= 10.0 => format!("{v:.1}"),
        a if a >= 1.0 => format!("{v:.2}"),
        _ => format!("{v:.3}"),
    }
}

fn bubble(p: &egui::Painter, at: Pos2, text: String, area: Rect) {
    let g = p.layout(text, FontId::proportional(13.0), Color32::from_gray(235), 360.0);
    let mut r = Rect::from_min_size(at + vec2(18.0, 18.0), g.size() + vec2(14.0, 10.0));
    if r.right() > area.right() {
        r = r.translate(vec2(area.right() - r.right(), 0.0));
    }
    if r.bottom() > area.bottom() {
        r = r.translate(vec2(0.0, -r.height() - 36.0));
    }
    p.rect_filled(r, 5.0, Color32::from_black_alpha(215));
    p.galley(r.min + vec2(7.0, 5.0), g, Color32::WHITE);
}

fn write_ppm(path: &str, im: &egui::ColorImage) -> std::io::Result<()> {
    let mut out = format!("P6\n{} {}\n255\n", im.size[0], im.size[1]).into_bytes();
    out.extend(im.pixels.iter().flat_map(|c| [c.r(), c.g(), c.b()]));
    std::fs::write(path, out)
}

impl App {
    fn new(cc: &eframe::CreationContext, m: Model, sim: twin_core::Sim, n: u32, names: Vec<String>) -> Result<Self, String> {
        let rs = cc.wgpu_render_state.as_ref().ok_or("wgpu renderer unavailable")?;
        cc.egui_ctx.set_theme(egui::Theme::Dark); // browsers may prefer light
        if cc.egui_ctx.content_rect().width() < 1000.0 || cc.egui_ctx.content_rect().height() < 600.0 {
            cc.egui_ctx.style_mut_of(egui::Theme::Dark, |s| {
                s.spacing.interact_size.y = 36.0;
                s.spacing.button_padding = vec2(9.0, 7.0);
            });
        }
        Ok(Self::build(&cc.egui_ctx, &rs.device, &rs.adapter, &rs.queue, m, sim, n, names))
    }

    /// Any frontend (console window or headset) with its own wgpu device.
    #[allow(clippy::too_many_arguments)]
    fn build(ctx: &egui::Context, dev: &wgpu::Device, adapter: &wgpu::Adapter, queue: &wgpu::Queue, mut m: Model, sim: twin_core::Sim, n: u32, names: Vec<String>) -> Self {
        let operator = operator::Operator::attach(&mut m);
        let (seat, ahead) = (m.console.transform_point3(SEAT), m.console.transform_vector3(Vec3::NEG_Z));
        let gpu = gpu::Gpu::new(dev, queue, adapter, &m, n);
        let mut ink = ink::Ink::new(dev);
        ink.print(dev, queue, &gpu.ink[0], &m);
        let vals = sim.bus.controls.clone();
        let repaint = ctx.clone();
        #[cfg(target_arch = "wasm32")]
        let link = worker::link(ctx.clone(), n);
        #[cfg(not(target_arch = "wasm32"))]
        let link = ATTACHED.lock().ok().and_then(|mut f| f.take()).map(|f| attach(ctx.clone(), f));
        let instructor = link.is_none();
        let (tx, stx, rx, pump) = link.unwrap_or_else(|| spawn_sim(sim, move || repaint.request_repaint()));
        let (etx, ext) = mpsc::channel::<(String, f64)>();
        let ctx = ctx.clone();
        #[cfg(target_arch = "wasm32")]
        let _ = (etx, ctx, instructor);
        #[cfg(not(target_arch = "wasm32"))]
        if instructor {
            std::thread::spawn(move || {
                for l in std::io::stdin().lines().map_while(Result::ok) {
                    let mut w = l.split_whitespace();
                    let (Some(k), Some(Ok(v))) = (w.next(), w.next().map(str::parse::<f64>).or(Some(Ok(1.0)))) else { continue };
                    if k != "quit" && let Err(e) = tem::controls::check(k) {
                        eprintln!("{e}");
                        continue;
                    }
                    if etx.send((k.to_string(), v)).is_err() {
                        break;
                    }
                    ctx.request_repaint();
                }
            });
        }
        let cam = Cam { yaw: 0.0, pitch: -0.42, fov: 64f32.to_radians(), az: 0.65, el: 0.15, dist: 2.7, ty: 1.45, wx: 0.0, wz: 0.0, wyaw: 0.0 };
        let ang = vec![0.0; m.knobs.len()];
        let mut a = Self {
            queue: queue.clone(),
            dev: dev.clone(),
            ink,
            pc: (-1.0, 0),
            walk_to: None,
            overlay: false,
            lean: 0.0,
            lean_hold: false,
            fixed: None,
            bino: false,
            lights: 1.0,
            pc_tex: None,
            title: "Free operation".into(),
            pc_ev: vec![],
            pc_on: false,
            pc_tab: 0,
            pc_release: None,
            pc_down: false,
            hands: [None; 3],
            operator,
            m,
            gpu,
            tx,
            rx,
            pump,
            ext,
            script: std::env::var("TEM_INPUT").unwrap_or_default().split(';').map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect(),
            cursor: None,
            vals,
            obs: BTreeMap::new(),
            t: 0.0,
            ang,
            wheel: None,
            wheel_anchor: None,
            keys: None,
            hover: None,
            sel: None,
            view: View::Seat,
            cam,
            goal: cam,
            from: (seat, ahead, cam.fov),
            blend: 1.0,
            pose: (seat, ahead),
            cut: false,
            explode_on: false,
            explode: 0.0,
            beam: false,
            panel: false,
            live: false,
            help: false,
            specimens: false,
            report: false,
            sent: 0,
            added: 0,
            names,
            goals: vec![],
            ordered: false,
            gpu_n: n,
            lab: None,
            stx,
            drag: None,
            scroll: egui::Vec2::ZERO,
            last: None,
            fresh: false,
            tex: [None, None],
            shot: std::env::var("TEM_SHOT").ok().map(|p| (p, std::env::var("TEM_WAIT").ok().and_then(|w| w.parse().ok()).unwrap_or(6.0), false)),
            start: Instant::now(),
            fps: 30.0,
            last_t: 0.0,
            fine: false,
            eye: 1.0,
            eye_sent: 1.0,
            turned: None,
            hp: HandPanel::default(),
        };
        let v = std::env::var("TEM_VIEW").unwrap_or_default();
        let has = |f: &str| v.split(',').any(|x| x == f);
        (a.cut, a.beam, a.panel, a.live, a.help) = (has("cut"), has("beam"), has("panel"), has("live"), has("help"));
        if has("inspect") || a.cut || has("explode") {
            (a.view, a.blend) = (View::Inspect, 0.0);
        }
        if has("explode") {
            (a.explode_on, a.explode, a.goal.ty, a.goal.dist, a.goal.el) = (true, 1.0, 2.15, 4.4, 0.08);
        }
        (a.bino, a.overlay) = (has("bino"), has("overlay"));
        a.lights = if has("dark") { 0.12 } else { 1.0 };
        a.lean_hold = has("lean");
        a.fixed = std::env::var("TEM_CAM").ok().and_then(|s| {
            let v: Vec<f32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            let (e, t) = (a.m.place.transform_point3(Vec3::new(v[0], v[1], v[2])), a.m.place.transform_point3(Vec3::new(v[3], v[4], v[5])));
            let d = (t - e).normalize();
            (v.len() >= 7).then(|| (e, d, v[6].to_radians(), glam::Quat::from_axis_angle(d, v.get(7).unwrap_or(&0.0).to_radians()) * Vec3::Y))
        });
        a.cam = a.goal;
        a
    }

    fn val(&self, k: &str) -> f64 {
        self.vals.get(k).copied().unwrap_or(0.0)
    }
    /// Start (or restart) a built-in lab: new sim on the sim thread, knobs reset to its controls.
    fn load(&mut self, name: &'static str) {
        if !LABS.iter().any(|l| l.0 == name) { return }
        let r = lab(name, self.gpu_n).and_then(|s| if cfg!(target_arch = "wasm32") { tem::sim_from(&s) } else { tem::sim_live(&s) });
        match r {
            Ok(sim) => {
                (self.lab, self.goals) = (Some(name), vec![]);
                let _ = self.stx.send((sim, name));
            }
            Err(e) => eprintln!("{name}: {e}"),
        }
    }
    fn set(&mut self, k: &str, v: f64) {
        let v=if matches!(k,"stage.a"|"stage.b") { tem::stage_angle(v) } else { v };
        self.vals.insert(k.into(), v);
        self.sent += 1;
        let _ = self.tx.send((k.into(), v));
    }
    /// Control the current tutorial step points at.
    fn hint(&self) -> Option<&str> {
        self.ordered.then(|| self.goals.iter().find(|g| !g.2)).flatten().map(|g| g.0.knob.as_str()).filter(|k| !k.is_empty())
    }
    fn on(&self, k: usize) -> bool {
        let d = &self.m.knobs[k].def;
        match d.act.as_str() {
            "stig" => self.hp.stig > 0,
            "df" => self.hp.df,
            // Fine / Coarse LEDs: which side of the default the step is on.
            "focus_step" => (d.inc < 0.0) == (self.hp.focus < 0),
            "multi_step" => (d.inc < 0.0) == (self.hp.multi < 0),
            "int_step" => (d.inc < 0.0) == (self.hp.int < 0),
            "ball_speed" | "speed" | "eucentric" => false,
            _ if d.toggle && d.values.is_empty() && d.inc == 0.0 => self.val(&d.ctl) == d.step,
            _ => self.val(&d.ctl) != 0.0,
        }
    }
    fn ctl_of(&self, k: usize, pair: bool) -> &str {
        let d = &self.m.knobs[k].def;
        let y = d.act == "multi_y";
        match d.act.as_str() {
            "multi_x" | "multi_y" => model::multi_route(y, self.hp.df, self.hp.stig),
            _ => model::control_for(d, pair, self.val("mode") != 0.0, self.val("stem") != 0.0),
        }
    }
    /// Step multiplier of a knob from the hand-panel step levels.
    fn step_scale(&self, k: usize) -> f64 {
        let d = &self.m.knobs[k].def;
        let lv = match (d.act.as_str(), d.ctl.as_str()) {
            ("multi_x" | "multi_y", _) => self.hp.multi,
            (_, "obj.focus") => self.hp.focus,
            (_, "c2") => self.hp.int,
            (_, "beam.shift_x") if d.style == "ball" => self.hp.ball,
            (_, "stage.x" | "stage.y" | "stage.z") => self.hp.speed,
            _ => 0,
        };
        2f64.powi(lv)
    }

    /// Turn knob `k` by `s` detents (fractional with Alt); `pair` = second axis.
    fn turn(&mut self, k: usize, pair: bool, s: f64) {
        let d = &self.m.knobs[k].def;
        let (step, mul, px, toggle) = (d.step, d.mul, d.px, d.toggle);
        let c = self.ctl_of(k, pair).to_string();
        if c == "focus.step" {
            // The ring under the focus knob: focus step 1 (fine) ... 9 (coarse), one step per detent.
            self.hp.focus = (self.hp.focus + s.signum() as i32).clamp(-4, 4);
            self.vals.insert(c, (self.hp.focus + 5) as f64);
            self.operator.touch(k);
            return;
        }
        if c.is_empty() || (toggle && d.inc == 0.0) || s == 0.0 {
            return;
        }
        // Mode-specific controls carry their own step (and are plain additive).
        let d = &self.m.knobs[k].def;
        let (step, mul, px) = if c == d.stem && d.stem_step > 0.0 { (d.stem_step, false, false) } else if (c == d.alt || c == d.alt_pair) && d.alt_step > 0.0 { (d.alt_step, false, false) } else { (step, mul, px) };
        // Multifunction knobs take the routed control's own step (stigmators, tilts, shifts differ by orders).
        let (step, mul, px) = match (d.act.as_str(), c.as_str()) {
            ("multi_x" | "multi_y", "obj.stig_x" | "obj.stig_y") => (2e-9, false, false),
            ("multi_x" | "multi_y", "cond.stig_x" | "cond.stig_y") => (0.02, false, false),
            ("multi_x" | "multi_y", "beam.tilt_x" | "beam.tilt_y") => (1e-4, false, false),
            ("multi_x" | "multi_y", _) => (8.0, false, true),
            _ => (step, mul, px),
        };
        let step = if mul { step.powf(self.step_scale(k)) } else { step * self.step_scale(k) };
        let v = self.val(&c);
        let dx = self.obs.get("obs.dx").copied().unwrap_or(1e-10);
        let vs = &self.m.knobs[k].def.values;
        let nv = if !vs.is_empty() {
            let i = (0..vs.len()).min_by(|&a, &b| (vs[a] - v).abs().total_cmp(&(vs[b] - v).abs())).unwrap() as i64;
            vs[(i + s.signum() as i64).clamp(0, vs.len() as i64 - 1) as usize]
        } else if mul {
            v * step.powf(s)
        } else if px {
            v + s * step * dx
        } else {
            v + s * step
        };
        self.set(&c, nv);
        self.operator.touch(k);
        self.turned = Some((k, self.last_t));
        if self.m.knobs[k].def.style == "ball" { self.operator.roll_axes[k] = if pair { self.m.knobs[k].axis.cross(self.m.console.transform_vector3(Vec3::X)) } else { self.m.console.transform_vector3(Vec3::X) }; }
        if !pair || self.m.knobs[k].def.style == "ball" {
            self.ang[k] += 0.12 * s as f32;
        }
    }
    /// Buttons toggle 0 / step, or cycle through `values`.
    fn press(&mut self, k: usize) {
        let (act, inc) = (self.m.knobs[k].def.act.clone(), self.m.knobs[k].def.inc);
        let lv = |l: &mut i32, i: f64| *l = (*l + i.signum() as i32).clamp(-4, 4);
        match act.as_str() {
            "stig" => self.hp.stig = (self.hp.stig + 1) % 3,
            "df" => {
                // Tilted-beam dark field: keep each state's beam tilt, as the dark-field channels do.
                let cur = [self.val("beam.tilt_x"), self.val("beam.tilt_y")];
                self.hp.tilts[self.hp.df as usize] = cur;
                self.hp.df ^= true;
                let t = self.hp.tilts[self.hp.df as usize];
                let t = if self.hp.df && t == [0.0; 2] { [cur[0] + 10e-3, cur[1]] } else { t };
                self.set("beam.tilt_x", t[0]);
                self.set("beam.tilt_y", t[1]);
            }
            "focus_step" => lv(&mut self.hp.focus, inc),
            "multi_step" => lv(&mut self.hp.multi, inc),
            "speed" => lv(&mut self.hp.speed, inc),
            "int_step" => self.hp.int = if inc < 0.0 { -2 } else { 0 },
            "ball_speed" => lv(&mut self.hp.ball, inc),
            "eucentric" => {
                // Objective (diffraction: diffraction lens) back to the eucentric focus value.
                let c = if self.val("mode") != 0.0 && self.val("stem") == 0.0 && !self.m.knobs[k].def.alt.is_empty() { self.m.knobs[k].def.alt.clone() } else { self.m.knobs[k].def.ctl.clone() };
                self.set(&c, 0.0);
            }
            _ => {}
        }
        if !act.is_empty() && !act.starts_with("multi_") {
            self.operator.touch(k);
            self.turned = Some((k, self.last_t));
            return;
        }
        let d = &self.m.knobs[k].def;
        if d.inc != 0.0 {
            let s = d.inc;
            return self.turn(k, false, s);
        }
        let (c, v) = (d.ctl.clone(), self.val(&d.ctl));
        let nv = match d.values.iter().position(|&x| (x - v).abs() <= 1e-9 * x.abs().max(1e-30)) {
            Some(i) => d.values[(i + 1) % d.values.len()],
            None if !d.values.is_empty() => d.values[0],
            None => if v == d.step { 0.0 } else { d.step },
        };
        self.set(&c, nv);
        self.operator.touch(k);
        self.turned = Some((k, self.last_t));
    }
    fn bind(slot: &mut Option<usize>, k: usize) {
        *slot = (*slot != Some(k)).then_some(k);
    }

    fn show(&self, k: usize) -> String {
        let d = &self.m.knobs[k].def;
        let c = self.ctl_of(k, false);
        let v = self.val(c);
        let fc = |l: i32| if l < 0 { "Fine" } else { "Coarse" };
        match d.act.as_str() {
            "int_step" => return format!("Intensity: {}", fc(self.hp.int)),
            "multi_step" => return format!("Multifunction: {}", fc(self.hp.multi)),
            "ball_speed" => return format!("speed x{}", num(2f64.powi(self.hp.ball))),
            "speed" => return format!("speed x{}", num(2f64.powi(self.hp.speed))),
            "focus_step" => return format!("focus step {}", self.hp.focus + 5),
            "stig" => return ["off (Multifunction = beam shift)", "objective", "condenser"][self.hp.stig as usize % 3].into(),
            "eucentric" => return format!("defocus {:+.0} nm", self.val("obj.focus") * 1e9),
            _ => {}
        }
        if d.pair == "focus.step" {
            return format!("{} {} · step {}", num(v * d.scale), d.unit, self.hp.focus + 5);
        }
        match c {
            "ht.wobble" => ["off", "HT", "objective", "α (stage)", "beam tilt"][(v as usize).min(4)].into(),
            "stem.det" => ["HAADF", "ADF", "BF"][(v as usize).min(2)].into(),
            "lowdose" => ["off", "SEARCH", "FOCUS", "EXPOSE"][(v as usize).min(3)].into(),
            "diff.focus" => format!("diff {:+.0} mm", v * 1e3),
            "diff.shift_x" | "diff.shift_y" => format!("{:+.1} mrad", v * 1e3),
            "stem.c2" => format!("probe {:+.0} nm", v * 1e9),
            _ if d.toggle => match (v != 0.0, d.unit.is_empty()) {
                (false, _) => "off".into(),
                (true, true) => "ON".into(),
                (true, false) => format!("{} {}", num(v * d.scale), d.unit),
            },
            "mag" if v >= 1e6 => format!("{:.2} Mx", v / 1e6),
            "mag" if v >= 1e3 => format!("{:.1} kx", v / 1e3),
            "mag" => format!("{v:.0} x"),
            "cam.l" => format!("{:.0} mm", v * 1e3),
            _ if !d.pair.is_empty() => format!("{} / {} {}", num(v * d.scale), num(self.val(&d.pair) * d.scale), d.unit),
            _ => format!("{} {}", num(v * d.scale), d.unit),
        }
    }

    fn set_view(&mut self, v: View) {
        if v == View::Walk && self.view != View::Walk {
            // Stand up where you are and step back from the chair, facing the same way.
            let d = Vec2::new(self.pose.1.x, self.pose.1.z).normalize_or(Vec2::NEG_Y);
            let at = Vec2::new(self.pose.0.x, self.pose.0.z) - d * if self.view == View::Seat { 0.65 } else { 0.0 };
            (self.goal.wx, self.goal.wz, self.goal.wyaw, self.goal.pitch) = (at.x, at.y, d.x.atan2(-d.y), -0.2);
            (self.cam.wx, self.cam.wz, self.cam.wyaw) = (self.goal.wx, self.goal.wz, self.goal.wyaw);
        }
        if v != self.view {
            self.from = (self.pose.0, self.pose.1, self.cam.pose(self.view, self.m.console).2);
            (self.view, self.blend) = (v, 0.0);
        }
        if let (View::Inspect, Some(p)) = (v, self.sel) {
            self.goal.ty = (self.m.parts[p].lo.y + self.m.parts[p].hi.y) / 2.0 + self.dy(p);
        }
    }

    fn dy(&self, p: usize) -> f32 {
        let p = &self.m.parts[p];
        if p.column { self.explode * (p.y - EXPLODE_Y).max(0.0) } else { 0.0 }
    }

    fn zoom(&mut self, s: f32) {
        match self.view {
            View::Seat | View::Walk => self.goal.fov = (self.goal.fov * 0.93f32.powf(s)).clamp(0.3, 1.3),
            View::Inspect => self.goal.dist = (self.goal.dist * 0.88f32.powf(s)).clamp(0.12, 9.0),
        }
    }
    fn look(&mut self, d: egui::Vec2) {
        match self.view {
            View::Seat => {
                self.goal.yaw += d.x * 0.004;
                self.goal.pitch = (self.goal.pitch - d.y * 0.004).clamp(-1.3, 1.0);
            }
            View::Walk => {
                self.goal.wyaw += d.x * 0.004;
                self.goal.pitch = (self.goal.pitch - d.y * 0.004).clamp(-1.3, 1.0);
            }
            View::Inspect => {
                self.goal.az -= d.x * 0.007;
                self.goal.el = (self.goal.el + d.y * 0.006).clamp(-0.4, 1.45);
            }
        }
    }
    /// W/S/A/D with no knob bound: camera.
    fn nudge(&mut self, pair: bool, s: f32) {
        match (self.view, pair) {
            (View::Seat, false) => self.goal.pitch = (self.goal.pitch + 0.05 * s).clamp(-1.3, 1.0),
            (View::Seat, true) => self.goal.yaw += 0.06 * s,
            (View::Inspect, false) => self.goal.ty = (self.goal.ty + 0.05 * s).clamp(0.0, 4.5),
            (View::Inspect, true) => self.goal.az += 0.08 * s,
            (View::Walk, _) => {} // walking is continuous (see walk)
        }
    }

    /// Standing: W/S forward and back, A/D sideways, arrows turn, shift to hurry; stops at walls and furniture
    /// (body radius 0.25 m against everything between knee and chest height), sliding along them.
    fn walk(&mut self, ui: &egui::Ui, dt: f32) {
        if self.view != View::Walk || self.keys.is_some() || ui.ctx().egui_wants_keyboard_input() {
            return;
        }
        let (f, r, turn, fast) = ui.input(|i| {
            let k = |a: Key, b: Key| (i.key_down(a) || i.key_down(b)) as u8 as f32;
            let k1 = |a: Key| i.key_down(a) as u8 as f32;
            (k(Key::W, Key::ArrowUp) - k(Key::S, Key::ArrowDown), k1(Key::D) - k1(Key::A), k1(Key::ArrowRight) - k1(Key::ArrowLeft), i.modifiers.shift)
        });
        self.goal.wyaw += turn * dt * 1.6;
        let (s, c) = self.goal.wyaw.sin_cos();
        let at = Vec2::new(self.goal.wx, self.goal.wz);
        let speed = dt * if fast { 2.4 } else { 1.2 };
        let mut step = (Vec2::new(s, -c) * f + Vec2::new(c, s) * r).normalize_or_zero() * speed;
        if step != Vec2::ZERO || turn != 0.0 {
            self.walk_to = None;
        } else if let Some(t) = self.walk_to {
            step = (t - at).clamp_length_max(speed);
            if (t - at).length() < 0.05 {
                self.walk_to = None;
            }
        }
        let free = |q: Vec2| {
            let floor = &self.m.parts[self.m.parts.iter().position(|p| p.name == "Floor").unwrap_or(0)];
            let inside = q.cmpgt(Vec2::new(floor.lo.x, floor.lo.z) + 0.35).all() && q.cmplt(Vec2::new(floor.hi.x, floor.hi.z) - 0.35).all();
            inside && !self.m.parts.iter().any(|p| {
                !p.wall && p.lo.y < 1.3 && p.hi.y > 0.35 && (p.hi.x - p.lo.x) * (p.hi.z - p.lo.z) > 0.04
                    && q.x > p.lo.x - 0.25 && q.x < p.hi.x + 0.25 && q.y > p.lo.z - 0.25 && q.y < p.hi.z + 0.25
            })
        };
        // Already inside something (just stood up): any move is allowed, so you can always step out.
        let ok = |q: Vec2| free(q) || !free(at);
        match [step, Vec2::new(step.x, 0.0), Vec2::new(0.0, step.y)].into_iter().find(|d| *d != Vec2::ZERO && ok(at + *d)) {
            Some(d) => (self.goal.wx, self.goal.wz) = (at.x + d.x, at.y + d.y),
            None => self.walk_to = None,
        }
    }

    fn key(&mut self, key: Key, repeat: bool, m: egui::Modifiers, ctx: &egui::Context) {
        let g = if m.shift { 10.0 } else if m.alt { 0.1 } else { 1.0 };
        let axis = match key {
            Key::W | Key::ArrowUp => Some((false, 1.0)),
            Key::S | Key::ArrowDown => Some((false, -1.0)),
            Key::D | Key::ArrowRight => Some((true, 1.0)),
            Key::A | Key::ArrowLeft => Some((true, -1.0)),
            _ => None,
        };
        if let Some((pair, s)) = axis {
            match self.keys {
                Some(k) => self.turn(k, pair, s * g),
                None => self.nudge(pair, s as f32),
            }
            return;
        }
        if repeat {
            return;
        }
        match key {
            Key::Escape => (self.wheel, self.keys, self.sel, self.bino, self.wheel_anchor) = (None, None, None, false, None),
            Key::F1 => self.overlay ^= true,
            Key::F13 => self.help ^= true,
            Key::F14 => self.operator.enabled ^= true,
            Key::F2 => self.set_view(if self.view == View::Seat { View::Walk } else { View::Seat }),
            Key::F3 => self.set_view(View::Inspect),
            Key::F4 => {
                self.cut ^= true;
                self.set_view(View::Inspect);
            }
            Key::F5 => {
                self.explode_on ^= true;
                self.set_view(View::Inspect);
            }
            Key::F6 => self.beam ^= true,
            Key::F7 => self.panel ^= true,
            Key::F8 => self.live ^= true,
            Key::F9 => self.specimens ^= true,
            Key::F12 => self.report ^= true,
            Key::F10 => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            Key::F11 => ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(!ctx.input(|i| i.viewport().fullscreen.unwrap_or(false)))),
            Key::Q if m.ctrl || m.command => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
            _ => {
                if let Some(k) = self.m.knobs.iter().position(|k| k.def.key.eq_ignore_ascii_case(key.name())) {
                    if self.m.knobs[k].def.toggle { self.press(k) } else { Self::bind(&mut self.keys, k) }
                }
            }
        }
    }

    fn pick(&self, p: &Proj, s: Pos2, dy: &[f32], cut: Option<Vec2>) -> Option<Hit> {
        let (o, d) = p.ray(s);
        // Knobs: within 1.25 radii or 18 px on screen (a fingertip on a phone), the nearest on screen wins.
        let mut knob: Option<(usize, f32, f32)> = None;
        for (i, k) in self.m.knobs.iter().enumerate().filter(|(_, k)| !k.hidden) {
            let t = (k.c - o).dot(d);
            let px = p.f / t.max(1e-3);
            let miss = (o + d * t - k.c).length() * px;
            if t > 0.0 && miss < (k.r * 1.25 * px).max(18.0) && knob.is_none_or(|b| miss < b.1) {
                knob = Some((i, miss, t));
            }
        }
        let mut best = knob.map(|(i, _, t)| (Hit::Knob(i), t));
        if let Some((pi, t)) = self.m.pick(o, d, dy, cut) {
            if best.is_none_or(|b| t < b.1 - 0.01) {
                best = Some((Hit::Part(pi), t));
            }
        }
        best.map(|b| b.0)
    }

    fn input(&mut self, ui: &egui::Ui, resp: &egui::Response, p: &Proj, dy: &[f32], cut: Option<Vec2>) {
        let ctx = ui.ctx().clone();
        let (events, mods, pinch) = ui.input(|i| (i.events.clone(), i.modifiers, i.multi_touch().map(|t| t.zoom_delta)));
        let gain = if mods.shift { 10.0 } else if mods.alt || self.fine { 0.1 } else { 1.0 };
        if self.drag.is_none() {
            self.hover = resp.hover_pos().filter(|_| resp.hovered()).and_then(|s| self.pick(p, s, dy, cut));
        }
        if resp.clicked() || self.wheel_anchor.is_some_and(|(p,_)| resp.hover_pos().is_none_or(|q| p.distance(q)>3.0)) { self.wheel_anchor=None; }
        for ev in &events {
            match ev {
                egui::Event::MouseWheel { unit, delta, modifiers, .. } if resp.hovered() => {
                    let (sx, sy) = match unit {
                        egui::MouseWheelUnit::Point => {
                            self.scroll += *delta / 40.0;
                            let s = vec2(self.scroll.x.trunc(), self.scroll.y.trunc());
                            self.scroll -= s;
                            (s.x, s.y)
                        }
                        egui::MouseWheelUnit::Line => (delta.x, delta.y),
                        egui::MouseWheelUnit::Page => (delta.x * 10.0, delta.y * 10.0),
                    };
                    // Browsers turn Shift + wheel into a sideways scroll: Shift is this console's coarse gear.
                    let (sx, sy) = if modifiers.shift && sy == 0.0 { (0.0, sx) } else { (sx, sy) };
                    let target = self.wheel_anchor.map(|(_,k)|k).or_else(|| match self.hover {
                        Some(Hit::Knob(k)) => Some(k),
                        _ => self.wheel,
                    });
                    match target {
                        Some(k) if !(modifiers.ctrl || modifiers.command) => {
                            self.wheel_anchor=resp.hover_pos().map(|p|(p,k));
                            if self.m.knobs[k].def.pair.is_empty() {
                                self.turn(k, false, (sy + sx) as f64 * gain);
                            } else {
                                self.turn(k, false, sy as f64 * gain);
                                self.turn(k, true, sx as f64 * gain);
                            }
                        }
                        _ => self.zoom(sy + sx),
                    }
                }
                egui::Event::Key { key, pressed: true, repeat, modifiers, .. } => self.key(*key, *repeat, *modifiers, &ctx),
                _ => {}
            }
        }
        if let Some(z) = pinch.filter(|z| *z != 1.0) {
            self.zoom(z.ln() / 0.128);
        }
        if resp.drag_started_by(egui::PointerButton::Primary) {
            // Pick where the press began: once a drag is recognised the pointer has moved, often off the knob.
            let at = ui.input(|i| i.pointer.press_origin()).or(resp.hover_pos());
            self.drag = match at.and_then(|s| self.pick(p, s, dy, cut)) {
                Some(Hit::Knob(k)) if !self.m.knobs[k].def.toggle => Some((k, egui::Vec2::ZERO)),
                _ => None,
            };
        }
        let d = resp.drag_delta();
        if resp.dragged() && d != egui::Vec2::ZERO {
            match self.drag {
                Some((k, acc)) if resp.dragged_by(egui::PointerButton::Primary) => {
                    let acc = acc + d;
                    let (sy, sx) = ((-acc.y / 10.0).trunc(), (acc.x / 10.0).trunc());
                    self.drag = Some((k, acc - vec2(sx * 10.0, -sy * 10.0)));
                    self.turn(k, false, sy as f64 * gain);
                    self.turn(k, true, sx as f64 * gain);
                }
                _ => self.look(d),
            }
        }
        if resp.drag_stopped() {
            self.drag = None;
        }
        let pc_uv = resp.hover_pos().filter(|_| self.m.pc.is_some_and(|q| self.hover == Some(Hit::Part(q.0)))).and_then(|s| {
            let (o, d) = p.ray(s);
            self.m.pc_hit(o, d).map(|h| h.0)
        });
        // A press that starts on the PC screen and is released on it clicks there (any duration).
        let (down, up) = ui.input(|i| (i.pointer.primary_pressed(), i.pointer.primary_released()));
        if down {
            self.pc_down = pc_uv.is_some();
        }
        let pc_click = up && std::mem::take(&mut self.pc_down) && pc_uv.is_some();
        self.pc_point(pc_uv, pc_click);
        if resp.clicked() && pc_uv.is_none() {
            match self.hover {
                Some(Hit::Knob(k)) if self.m.knobs[k].def.toggle => self.press(k),
                Some(Hit::Knob(k)) => { Self::bind(&mut self.wheel, k); self.operator.touch(k); }
                Some(Hit::Part(pi)) if ["Binocular", "Eyepiece"].iter().any(|n| self.m.parts[pi].name.starts_with(n)) => self.bino ^= true,
                Some(Hit::Part(pi)) if self.m.parts[pi].name.starts_with("Room light") => self.lights = if self.lights > 0.5 { 0.12 } else { 1.0 },
                Some(Hit::Part(pi)) if self.m.objs.iter().any(|o| o.part == pi && o.tex > 0 && o.tex < 4 && !o.cut) || self.m.parts[pi].name.ends_with("monitor") => self.live = true,
                Some(Hit::Part(pi)) if self.view == View::Walk && self.m.parts[pi].name == "Floor" => {
                    // Touch screens: tap the floor to walk there.
                    let (o, d) = resp.interact_pointer_pos().map(|s| p.ray(s)).unwrap_or((self.pose.0, self.pose.1));
                    let q = o + d * (-o.y / d.y.min(-1e-3));
                    self.walk_to = Some(Vec2::new(q.x, q.z));
                }
                Some(Hit::Part(pi)) => {
                    self.sel = (self.sel != Some(pi)).then_some(pi);
                    if self.view == View::Inspect {
                        self.set_view(View::Inspect);
                    }
                }
                None => self.sel = None,
            }
        }
        if resp.secondary_clicked() {
            if let Some(Hit::Knob(k)) = self.hover.filter(|h| matches!(h, Hit::Knob(k) if !self.m.knobs[*k].def.toggle)) {
                Self::bind(&mut self.keys, k);
            }
        }
    }

    /// Per-object table: transform (explode, knob rotation), colour, glow, material.
    /// Instructor commands, simulation frames into the textures. Returns true when asked to quit.
    fn poll(&mut self) -> bool {
        let mut quit = false;
        while let Ok((k, v)) = self.ext.try_recv() {
            quit |= k == "quit";
            self.set(&k, v);
        }
        if let Some(p) = &mut self.pump {
            p();
        }
        if let Some(f) = self.rx.try_iter().last() {
            self.gpu.set_image(&self.queue, 0, &f.screen);
            let blank = vec![0; (self.gpu_n * self.gpu_n) as usize];
            self.gpu.set_image(&self.queue, 1, if f.fft.is_empty() { &blank } else { &f.fft });
            self.gpu.set_image(&self.queue, 2, &f.phosphor);
            // A tutorial opens with its steps and the key of every control on show (F1).
            self.overlay |= f.meta.ordered && !self.ordered;
            (self.obs, self.t, self.fresh, self.goals, self.ordered) = (f.meta.obs.clone(), f.meta.t, true, f.meta.goals.clone(), f.meta.ordered);
            if f.meta.seen == self.sent {
                // The engine owns its controls; the console keeps its own (focus-step ring, lens glow).
                let mine: Vec<(String, f64)> = self.vals.iter().filter(|(k, _)| !tem::controls::CONTROLS.contains(&k.as_str())).map(|(k, v)| (k.clone(), *v)).collect();
                self.vals = f.meta.controls.clone();
                self.vals.extend(mine);
            }
            self.last = Some(f);
        }
        if !self.pc_ev.is_empty() || self.t - self.pc.0 > 0.25 || self.t < self.pc.0 {
            let ev = std::mem::take(&mut self.pc_ev);
            self.paint_pc(ev);
        }
        quit
    }

    /// Session report for the instructor: lab, goals, time, dose, instrument care.
    fn report_text(&self) -> String {
        let o = |k: &str| self.obs.get(k).copied().unwrap_or(0.0);
        let done = self.goals.iter().filter(|g| g.2).count();
        let mut t = format!("# TEM twin session\n\nLab: {}\nTime: {:.0} s\nGoals: {done} / {}\n", self.lab.map_or(self.title.clone(), str::to_string), self.t, self.goals.len());
        for (g, _, d) in &self.goals {
            t += &format!("- [{}] {}\n", if *d { "x" } else { " " }, g.text);
        }
        t + &format!("\nPeak specimen dose: {:.1} e/A^2\nFilament wear: {:.2}x (1 = at the knee)\nCCD burn: {:.2}\nVacuum OK: {}\n", o("obs.dose_max") * 1e-20, o("obs.fil_wear"), o("obs.ccd_burn"), o("obs.vacuum_ok") != 0.0)
    }

    /// Pointer input for the control PC from a ray: Some(uv) while it is on the screen.
    fn pc_point(&mut self, uv: Option<Vec2>, click: bool) {
        let [w, h] = gpu::INK_SCREEN;
        // A click is a press in one paint and the release in the next (egui wants them in separate frames).
        if let Some(pos) = self.pc_release.take() {
            self.pc_ev.push(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: false, modifiers: egui::Modifiers::NONE });
        }
        match uv {
            Some(uv) => {
                let pos = pos2(uv.x * w as f32, uv.y * h as f32);
                self.pc_ev.push(egui::Event::PointerMoved(pos));
                if click {
                    self.pc_ev.push(egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed: true, modifiers: egui::Modifiers::NONE });
                    self.pc_release = Some(pos);
                }
                self.pc_on = true;
            }
            None if self.pc_on => {
                self.pc_ev.push(egui::Event::PointerGone);
                self.pc_on = false;
            }
            None => {}
        }
    }

    /// The control PC: what the instrument software would show. Lab step and why, readouts, alerts.
    /// Painted into a texture on the desk monitor, so it is there in the headset too.
    fn paint_pc(&mut self, events: Vec<egui::Event>) {
        self.pc.0 = self.t;
        let o = |k: &str| self.obs.get(k).copied().unwrap_or(0.0);
        let v = |k: &str| self.val(k);
        let stem = v("stem") != 0.0;
        let mode = match (stem, v("mode") != 0.0) {
            (false, false) => "TEM image",
            (false, true) => "Diffraction",
            (true, false) => "STEM scan",
            (true, true) => "Ronchigram",
        };
        let spec = self.names.get(o("obs.specimen") as usize).cloned().unwrap_or_default();
        let ok = Color32::from_rgb(150, 220, 150);
        let rows: Vec<(&str, String)> = vec![
            ("Specimen", spec),
            ("High tension", format!("{:.0} kV", o("obs.kv") * 1e-3)),
            ("Mode", mode.into()),
            (if v("mode") != 0.0 { "Camera length" } else { "Magnification" }, if v("mode") != 0.0 { format!("{:.0} mm", v("cam.l") * 1e3) } else { format!("{:.0} x", v("mag")) }),
            ("Spot (C1)", format!("{:.0} /m", v("c1"))),
            ("Intensity (C2)", format!("{:.2} /m", v("c2"))),
            ("Defocus", format!("{:.0} nm", o("obs.defocus") * 1e9)),
            ("Acquisition", format!("{:.2} s · {:.0}%", v("exposure"), 100.0 * o("obs.camera_progress"))),
            (if stem { "Probe" } else { "Beam current" }, if stem { format!("{:.1} pA, {:.2} nm", o("obs.current") * 1e12, o("obs.probe") * 1e9) } else { format!("{:.2} nA", o("obs.current") * 1e9) }),
            ("Screen", format!("{:.1} pA/cm²", o("obs.screen_j") * 1.602e-19 * 1e-4 * 1e12)),
            ("Dose rate", format!("{:.2} e/Å²/s", o("obs.dose_rate") * 1e-20)),
            ("Peak dose", format!("{:.1} e/Å²", o("obs.dose_max") * 1e-20)),
            ("Dose here", format!("{:.1} e/Å²", o("obs.dose_here") * 1e-20)),
            ("Emission", format!("{:.0} µA (wear {:.1}x)", o("obs.emission") * 1e6, o("obs.fil_wear"))),
            ("Obj / SA aperture", format!("{} / {}", self.show(self.m.knobs.iter().position(|k| k.def.ctl == "obj.ap").unwrap_or(0)), self.show(self.m.knobs.iter().position(|k| k.def.ctl == "saed.r").unwrap_or(0)))),
            ("Stage X / Y", format!("{:.2} / {:.2} µm", v("stage.x") * 1e6, v("stage.y") * 1e6)),
            ("Stage Z, α / β", format!("{:.2} µm, {:.1} / {:.1}°", v("stage.z") * 1e6, v("stage.a").to_degrees(), v("stage.b").to_degrees())),
            ("Energy filter", if v("filter.zl") != 0.0 { format!("zero-loss, t/λ {:.2}", o("obs.t_lambda")) } else { "off".into() }),
        ];
        // Hand panels (Thermo consoles): what the Multifunction knobs drive and the step settings, as the TEM UI shows them.
        let mut rows = rows;
        if self.m.knobs.iter().any(|k| k.def.act == "multi_x") {
            let mf = match (self.hp.df, self.hp.stig) { (true, _) => "Dark-field tilt", (_, 1) => "Objective stigmator", (_, 2) => "Condenser stigmator", _ => "Beam shift" };
            let fc = |l: i32| if l < 0 { "Fine" } else { "Coarse" };
            rows.push(("Multifunction X/Y", format!("{mf} ({})", fc(self.hp.multi))));
            rows.push(("Focus step · Intensity", format!("{} · {}", self.hp.focus + 5, fc(self.hp.int))));
        }
        let alerts: Vec<String> = [
            (o("obs.exchange") > 0.0, format!("AIRLOCK: specimen exchange, {:.0} s", o("obs.exchange"))),
            (o("obs.exchange") <= 0.0 && self.obs.contains_key("obs.vacuum_ok") && o("obs.vacuum_ok") == 0.0, "VACUUM FAULT: column valves closed".into()),
            (v("beam.blank") != 0.0, "Beam blanked".into()),
            (o("obs.fil_wear") > 2.0, format!("Filament overheated: wearing {:.0}x", o("obs.fil_wear"))),
            (o("obs.saturated") > 0.001, "Camera saturated: reduce exposure or spread beam".into()),
            (o("obs.render_pending") != 0.0, "Updating specimen view…".into()),
            (v("screen.up") == 0.0 && !stem, "Viewing screen down: camera dark".into()),
        ].into_iter().filter(|a| a.0).map(|a| a.1).collect();
        let step = self.goals.iter().position(|g| !g.2);
        let (lab, ordered, goals) = (self.lab.map_or(self.title.clone(), str::to_string), self.ordered, self.goals.clone());
        let (specs, cur, ex, report, mut tab) = (self.names.clone(), o("obs.specimen") as usize, o("obs.exchange"), self.report_text(), self.pc_tab);
        let mut act: Option<(usize, usize)> = None; // (kind, index): 0 specimen, 1 lab, 2 save report
        self.ink.paint(&self.dev, &self.queue, &self.gpu.ink[1], events, |ui| {
            let r = ui.max_rect();
            let p = ui.painter().clone();
            let bg = Color32::from_rgb(16, 21, 28);
            // Window chrome around a transparent viewport where the live FFT shows through (ink::FFT_RECT).
            let fr = ink::FFT_RECT;
            let v = Rect::from_min_max(pos2(fr[0] * r.width(), fr[1] * r.height()), pos2(fr[2] * r.width(), fr[3] * r.height()));
            for b in [Rect::from_min_max(r.min, pos2(v.left(), r.bottom())), Rect::from_min_max(pos2(v.left(), r.top()), pos2(r.right(), v.top())), Rect::from_min_max(pos2(v.left(), v.bottom()), r.max), Rect::from_min_max(pos2(v.right(), v.top()), pos2(r.right(), v.bottom()))] {
                p.rect_filled(b, 0.0, bg);
            }
            p.rect_stroke(v.expand(1.0), 0.0, egui::Stroke::new(2.0, Color32::from_gray(70)), egui::StrokeKind::Outside);
            p.text(pos2(v.left(), v.bottom() + 8.0), Align2::LEFT_TOP, "Live FFT (camera)", FontId::proportional(18.0), Color32::from_gray(150));
            let bar = Rect::from_min_size(r.min, vec2(r.width(), 46.0));
            p.rect_filled(bar, 0.0, Color32::from_rgb(36, 64, 104));
            p.text(bar.left_center() + vec2(16.0, 0.0), Align2::LEFT_CENTER, format!("TEMTWIN Control   ·   {lab}"), FontId::proportional(25.0), Color32::WHITE);
            ui.style_mut().text_styles.insert(egui::TextStyle::Button, FontId::proportional(20.0));
            for (i, name) in ["Lab", "Specimen", "Labs", "Report"].iter().enumerate() {
                let b = Rect::from_min_size(pos2(v.left() + i as f32 * 108.0, 6.0), vec2(102.0, 34.0));
                if ui.put(b, egui::Button::new(*name).selected(tab == i)).clicked() {
                    tab = i;
                }
            }
            // Readouts: two columns under the instructions.
            for (i, (k, val)) in rows.iter().enumerate() {
                let (cx, y) = (16.0 + (i % 3) as f32 * 184.0, 336.0 + (i / 3) as f32 * 36.0);
                p.text(pos2(cx, y), Align2::LEFT_TOP, *k, FontId::proportional(15.0), Color32::from_gray(140));
                p.text(pos2(cx, y + 14.0), Align2::LEFT_TOP, val, FontId::monospace(15.0), Color32::from_gray(235));
            }
            // Tab content: lab step / specimen exchange / labs / report.
            ui.scope_builder(egui::UiBuilder::new().max_rect(Rect::from_min_max(pos2(16.0, 58.0), pos2(v.left() - 14.0, 322.0))), |ui| {
                ui.spacing_mut().item_spacing.y = 6.0;
                ui.style_mut().text_styles.insert(egui::TextStyle::Button, FontId::proportional(22.0));
                ui.spacing_mut().button_padding = vec2(10.0, 6.0);
                match tab {
                    1 => {
                        ui.label(egui::RichText::new(if ex > 0.0 { format!("Airlock cycling: {ex:.0} s") } else { "Specimen exchange through the airlock".into() }).size(20.0).color(Color32::from_gray(200)));
                        ui.horizontal_wrapped(|ui| {
                            for (i, n) in specs.iter().enumerate() {
                                if ui.add_enabled(ex <= 0.0, egui::Button::new(n).selected(i == cur)).clicked() {
                                    act = Some((0, i));
                                }
                            }
                        });
                        return;
                    }
                    2 => {
                        ui.label(egui::RichText::new("Start a lab (from the beginning)").size(20.0).color(Color32::from_gray(200)));
                        ui.horizontal_wrapped(|ui| {
                            for (i, (n, _)) in LABS.iter().enumerate() {
                                if ui.add(egui::Button::new(*n).selected(lab == *n)).clicked() {
                                    act = Some((1, i));
                                }
                            }
                        });
                        return;
                    }
                    3 => {
                        egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| ui.label(egui::RichText::new(&report).monospace().size(14.0).color(Color32::from_gray(210))));
                        if cfg!(not(target_arch = "wasm32")) && ui.button("Save temtwin-report.md").clicked() {
                            act = Some((2, 0));
                        }
                        return;
                    }
                    _ => {}
                }
                match (ordered, step) {
                    (true, Some(i)) => {
                        let (g, h, _) = &goals[i];
                        ui.label(egui::RichText::new(format!("Step {} of {}", i + 1, goals.len())).size(17.0).color(Color32::from_gray(160)));
                        ui.label(egui::RichText::new(&g.text).size(25.0).strong().color(ORANGE));
                        if g.hold > 0.0 && *h > 0.0 {
                            ui.label(egui::RichText::new(format!("holding {h:.0} / {:.0} s", g.hold)).size(17.0).color(ok));
                        }
                        ui.label(egui::RichText::new(&g.why).size(18.0).color(Color32::from_gray(215)));
                    }
                    (true, None) => _ = ui.label(egui::RichText::new("Lab complete").size(26.0).strong().color(ok)),
                    _ => {
                        for (g, _, d) in &goals {
                            ui.label(egui::RichText::new(format!("{} {}", if *d { "✔" } else { "○" }, g.text)).size(18.0).color(if *d { ok } else { Color32::from_gray(200) }));
                        }
                    }
                }
            });
            // Alerts strip.
            let strip = Rect::from_min_max(pos2(0.0, r.bottom() - 52.0), r.max);
            p.rect_filled(strip, 0.0, if alerts.is_empty() { Color32::from_rgb(24, 34, 30) } else { Color32::from_rgb(90, 24, 20) });
            p.text(strip.left_center() + vec2(16.0, 0.0), Align2::LEFT_CENTER, if alerts.is_empty() { "Ready".into() } else { alerts.join("    ") }, FontId::proportional(19.0), if alerts.is_empty() { ok } else { Color32::from_rgb(255, 210, 200) });
        });
        self.pc_tab = tab;
        match act {
            Some((0, i)) => self.set("specimen", i as f64),
            Some((1, i)) => self.load(LABS[i].0),
            Some((2, _)) => {
                #[cfg(not(target_arch = "wasm32"))]
                let _ = std::fs::write("temtwin-report.md", self.report_text());
            }
            _ => {}
        }
    }

    /// Explode offsets; walls the eye is behind are hidden (infinite offset: not drawn, not picked).
    fn dys(&self, eye: Vec3) -> Vec<f32> {
        let behind = |p: &model::Part| {
            let (c, e) = ((p.lo + p.hi) / 2.0, p.hi - p.lo);
            let a = if e.x < e.y.min(e.z) { 0 } else if e.y < e.z { 1 } else { 2 };
            (eye[a] - c[a]) * (self.m.centre[a] - c[a]) < 0.0
        };
        let bare = self.view == View::Inspect || self.cut || self.explode > 0.01;
        self.m.parts.iter().enumerate().map(|(i, p)| if (p.cover && bare) || p.wall && (behind(p) || (self.explode > 0.01 && p.lo.y > 2.9)) { f32::INFINITY } else { self.dy(i) }).collect()
    }

    /// Per-view uniforms; the key light (the room's `light.dir`) is orthographic over the room.
    fn globals(&self, vp: Mat4, eye: Vec3, cdir: Vec2) -> gpu::Globals {
        let (lc, ld) = (self.m.centre * Vec3::new(1.0, 0.0, 1.0) + Vec3::new(0.0, 1.2, 0.3), Vec3::from_slice(&self.m.tone[3]).normalize());
        let light = glam::camera::rh::proj::directx::orthographic(-3.4, 3.4, -3.4, 3.4, 0.1, 12.0) * glam::camera::rh::view::look_at_mat4(lc + ld * 6.0, lc, Vec3::Z);
        gpu::Globals { vp: vp.to_cols_array_2d(), eye: eye.extend(1.0).into(), cut: [cdir.x, cdir.y, self.cut as u8 as f32, self.lights], light: light.to_cols_array_2d(), tone: self.m.tone, ao: [0.0; 4], lamps: [[0.0; 4]; 2 * gpu::LAMPS] }
    }

    fn rows(&self, dy: &[f32]) -> Vec<[f32; 4]> {
        let mut out = Vec::with_capacity(self.m.objs.len() * gpu::OBJ_W as usize);
        for o in &self.m.objs {
            let p = &self.m.parts[o.part];
            let mut tr = if dy[o.part].is_finite() { Mat4::from_translation(Vec3::Y * dy[o.part]) } else { Mat4::ZERO };
            let mut glow = Vec3::ZERO;
            match o.role {
                Role::Hand(i) => tr = self.hands[i].unwrap_or(Mat4::ZERO),
                Role::Operator(i) => tr = if self.view == View::Walk { Mat4::ZERO } else { self.operator.matrices[i] },
                Role::Turn(k) | Role::Led(k) => {
                    let kn = &self.m.knobs[k];
                    let pressed = self.operator.pressed[k];
                    if let Role::Turn(_) = o.role {
                        let ball = kn.def.style == "ball";
                        let pivot = if ball { kn.c + kn.axis * (0.004 - kn.height / 2.0) } else { kn.c };
                        let rotation = if ball { Mat4::from_quat(self.operator.balls[k]) } else { Mat4::from_axis_angle(kn.axis, -self.operator.angles[k]) };
                        tr = Mat4::from_translation(pivot) * rotation * Mat4::from_translation(-pivot);
                        tr = Mat4::from_translation(-kn.axis * pressed) * tr;
                        if self.overlay {
                            glow += Vec3::splat(if self.hover == Some(Hit::Knob(k)) { 0.06 } else { 0.0 });
                            glow += Vec3::new(0.5, 0.22, 0.02) * (self.wheel == Some(k)) as u8 as f32;
                            glow += Vec3::new(0.04, 0.18, 0.55) * (self.keys == Some(k)) as u8 as f32;
                        }
                        if self.overlay && self.hint().is_some_and(|c| c == kn.def.ctl || c == kn.def.pair || c == kn.def.alt) {
                            glow += Vec3::new(0.6, 0.3, 0.0) * (0.5 + 0.5 * (6.0 * self.t as f32).sin());
                        }
                    } else if if kn.def.inc != 0.0 && kn.def.act.is_empty() { self.turned.is_some_and(|(t, at)| t == k && self.last_t - at < 0.4) } else { self.on(k) } {
                        // Lit in the LED's own colour (momentary buttons flash while pressed).
                        let c = Vec3::new(o.color[0], o.color[1], o.color[2]);
                        glow += c / c.max_element().max(1e-6) * 1.6;
                    }
                    if matches!(o.role, Role::Led(_)) { tr = Mat4::from_translation(-kn.axis * pressed); }
                }
                Role::Coil => {
                    let v = if p.ctl.is_empty() { 0.0 } else { (self.val(&p.ctl).abs() as f32 / p.reference.max(1e-30)).min(1.5) };
                    // Ceiling panels follow the room-light switch.
                    let room = if p.name == "Ceiling light" { self.lights } else if p.name.contains("cathode") || self.overlay { 1.0 } else { 0.0 };
                    glow += Vec3::from(p.glow) * (p.lit + v) * 0.5 * room;
                }
                Role::Part if ["Specimen holder", "Specimen grid", "Holder handle"].contains(&p.name.as_str()) => {
                    // The holder rotates about its own axis with alpha (and the tilt wobbler): visible in the cutaway.
                    let a = (self.val("stage.a") + self.obs.get("obs.alpha_wobble").copied().unwrap_or(0.0)) as f32;
                    let ax = Vec3::new(0.0, self.m.specimen, 0.0);
                    tr = tr * Mat4::from_translation(ax) * Mat4::from_rotation_x(a) * Mat4::from_translation(-ax);
                }
                Role::Part if o.tex == 4 && self.m.pad_glow && p.name.ends_with("control panel") => glow += Vec3::from(self.m.pad_ink) * 1.3,
                Role::Part => {}
            }
            if self.sel == Some(o.part) {
                glow += Vec3::new(0.22, 0.16, 0.02);
            } else if self.view == View::Inspect && self.hover == Some(Hit::Part(o.part)) {
                glow += Vec3::new(0.07, 0.07, 0.03);
            }
            // Phosphor texture already carries absolute luminance and persistence.
            let up = self.val("screen.up") != 0.0;
            if up && p.lifts {
                tr = tr * model::screen_lift(self.m.hinge);
            }
            out.extend(tr.to_cols_array_2d());
            out.extend([[o.color[0], o.color[1], o.color[2], o.color[3]], [glow.x, glow.y, glow.z, 0.0], [o.tex as f32, p.wall as u8 as f32, o.metal, o.cut as u8 as f32], [o.rough, o.pattern as f32, matches!(o.role, Role::Operator(_) | Role::Turn(_) | Role::Led(_) | Role::Hand(_)) as u8 as f32, 0.0]]);
        }
        out
    }

    /// Knobs as the twin sees them (view-side copy of the controls).
    fn knobs(&self) -> tem::column::Knobs {
        let v = |k: &str| self.val(k);
        let v2 = |k: &str| [v(&format!("{k}x")), v(&format!("{k}y"))];
        tem::column::Knobs { heat: v("gun.heat"), h_sat: 1.0, gun_tilt: v2("gun.tilt_"), gun_shift: v2("gun.shift_"), c1: v("c1"), c2: v("c2"), c2_stig: v2("cond.stig_"), ap_r: v("cond_ap.r"), ap_off: v2("cond_ap."), shift: v2("beam.shift_"), tilt: v2("beam.tilt_") }
    }
    /// Imaging-side ray solution for the current MAG / CAM L (the same tem-column matrices the beam path draws).
    fn imaging(&self) -> tem::column::ImageRays {
        let diff = self.val("mode") != 0.0;
        tem::Scope::named(&self.m.scope).unwrap_or_else(|_| tem::Scope::lab6_200kv()).img.rays(diff, if diff { self.val("cam.l") } else { self.val("mag") }, 10e-3, 1e-6)
    }

    /// Beam path from tem-column ray matrices, radially exaggerated. Above the specimen: gun cone (faint),
    /// aperture-limited beam (bright). Below: scattered rays (orange) focus at image planes, unscattered (blue)
    /// at diffraction planes; DIFF swaps which one reaches the screen focused.
    fn draw_beam(&self, pt: &egui::Painter, p: &Proj, right: Vec3) {
        let sc = tem::Scope::named(&self.m.scope).unwrap_or_else(|_| tem::Scope::lab6_200kv());
        let ys = self.m.specimen;
        let lift = |y: f32| y + self.explode * (y - EXPLODE_Y).max(0.0);
        let at = |y: f32, r: f32| p.screen(Vec3::Y * lift(y) + right * r);
        let quad = |y0: f32, r0: f32, y1: f32, r1: f32, c: Color32| {
            if let (Some(a), Some(b), Some(c1), Some(d)) = (at(y0, -r0), at(y0, r0), at(y1, r1), at(y1, -r1)) {
                pt.add(egui::Shape::convex_polygon(vec![a, b, c1, d], c, Stroke::NONE));
            }
        };
        let (faint, bright) = (Color32::from_rgba_unmultiplied(255, 190, 70, 30), Color32::from_rgba_unmultiplied(255, 205, 90, 95));
        let k = self.knobs();
        let rays = sc.geo.rays(&k, k.c2);
        let y_src = ys + sc.geo.z_s as f32;
        let cathode = self.m.parts.iter().find(|p| p.name.contains("cathode")).map_or(2.17, |p| p.y);
        let env = |a: [f64; 2], b: [f64; 2], d: f64| ((a[0] + d * a[1]).abs() + (b[0] + d * b[1]).abs()).min(3e-3) as f32 * BEAM_X;
        quad(cathode, 0.0005 * BEAM_X, y_src, env(rays[0].1, rays[0].3, 0.0), faint);
        for w in rays.windows(2) {
            let ((z0, g, m, f), z1) = (w[0], w[1].0);
            for i in 0..16 {
                let (a, b) = ((z1 - z0) * i as f64 / 16.0, (z1 - z0) * (i + 1) as f64 / 16.0);
                let (ya, yb) = (y_src - (z0 + a) as f32, y_src - (z0 + b) as f32);
                if z0 < sc.geo.z_c2 {
                    quad(ya, env(g, f, a), yb, env(g, f, b), faint);
                }
                quad(ya, env(m, f, a), yb, env(m, f, b), bright);
            }
        }
        // Below the specimen: two ray families, each scaled to fit the liner.
        let im = self.imaging();
        let (orange, blue) = (Color32::from_rgb(255, 170, 60), Color32::from_rgb(110, 190, 255));
        for (sel, col) in [(0usize, orange), (1, blue)] {
            let r = |pl: &(f64, [f64; 2], [f64; 2])| if sel == 0 { pl.1[0] } else { pl.2[0] };
            let big = im.planes.iter().map(|pl| r(pl).abs()).fold(1e-30, f64::max);
            let pts: Vec<(f32, f32)> = im.planes.iter().map(|pl| (ys - pl.0 as f32, (r(pl) / big * 0.035) as f32)).collect();
            for sg in [-1.0, 1.0] {
                for w in pts.windows(2) {
                    if let (Some(a), Some(b)) = (at(w[0].0, sg * w[0].1), at(w[1].0, sg * w[1].1)) {
                        pt.line_segment([a, b], Stroke::new(1.5, col));
                    }
                }
            }
        }
        let img = &sc.img;
        for (z, name) in [(im.planes[2].0, "back focal plane"), (img.z_img1, "1st image (SA aperture)"), (img.z_scr, "screen")] {
            if let (Some(a), Some(b)) = (at(ys - z as f32, -0.045), at(ys - z as f32, 0.045)) {
                pt.line_segment([a, b], Stroke::new(1.0, Color32::from_white_alpha(120)));
                pt.text(b + vec2(6.0, 0.0), Align2::LEFT_CENTER, name, FontId::proportional(12.0), Color32::from_white_alpha(200));
            }
        }
        pt.text(p.rect.left_bottom() + vec2(10.0, -26.0), Align2::LEFT_BOTTOM, format!("beam: radial x{BEAM_X:.0} above the specimen; below, orange = scattered rays (meet at image planes), blue = unscattered (meet at diffraction planes); tem-column ray matrices"), FontId::proportional(12.0), Color32::from_rgb(255, 205, 120));
    }

    fn windows(&mut self, ctx: &egui::Context) {
        let viewport = ctx.content_rect();
        let narrow = viewport.width() < 1000.0 || viewport.height() < 600.0;
        let max_w = (viewport.width() - 40.0).max(240.0);
        let max_h = (viewport.height() - 110.0).max(120.0);
        let mut acts: Vec<(usize, Option<bool>, f64)> = vec![];
        let mut open = self.help;
        egui::Window::new("Controls").open(&mut open).default_width(560.0_f32.min(max_w)).max_width(max_w).max_height(max_h).scroll([true, true]).show(ctx, |ui| {
            ui.checkbox(&mut self.operator.enabled, "Operator arms and hands");
            ui.label("Knobs: hover + scroll turns it. Drag up/down turns it (left/right: second axis). Click: keep it on the mouse wheel (orange). Its letter or right-click: bind it to W/S, A/D (blue). Same again or Esc releases. Shift x10 coarse, Alt x0.1 fine. Digits press buttons.");
            ui.label("Camera: drag (or right-drag) to look / orbit. Ctrl+scroll or pinch zooms. W/S/A/D move the camera while no knob is bound.");
            ui.label("F2 sit / stand and walk (W A S D, arrows turn, drag to look)  F3 inspect (click a part)  F4 cutaway  F5 explode  F6 beam path  F7 control panel  F8 camera image (or click a monitor)  F9 specimen exchange  F11 fullscreen  F10 / Ctrl+Q quit");
            ui.separator();
            egui::Grid::new("keys").striped(true).show(ui, |ui| {
                for k in &self.m.knobs {
                    ui.monospace(&k.def.key);
                    ui.label(&k.def.name);
                    ui.label(&k.def.info);
                    ui.end_row();
                }
            });
        });
        self.help = open;

        let mut open = self.panel;
        egui::Window::new("Control panel (F7)").open(&mut open).default_pos(pos2(10.0, 60.0)).default_width(330.0_f32.min(max_w)).max_width(max_w).max_height(max_h).show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                for (k, kn) in self.m.knobs.iter().enumerate() {
                    let d = &kn.def;
                    let c = if self.wheel == Some(k) { ORANGE } else if self.keys == Some(k) { BLUE } else { Color32::from_gray(220) };
                    ui.horizontal_wrapped(|ui| {
                        ui.colored_label(c, format!("{} [{}]", d.name, d.key)).on_hover_text(&d.info);
                        if d.toggle {
                            if ui.button(self.show(k)).clicked() {
                                acts.push((k, None, 0.0));
                            }
                            return;
                        }
                        for (pair, lab) in [(false, ["-", "+"]), (true, ["<", ">"])] {
                            if pair && d.pair.is_empty() {
                                continue;
                            }
                            for (l, s) in lab.into_iter().zip([-1.0, 1.0]) {
                                if ui.button(l).clicked() {
                                    acts.push((k, Some(pair), s));
                                }
                            }
                        }
                        ui.monospace(self.show(k));
                    });
                }
            });
        });
        self.panel = open;
        for (k, pair, s) in acts {
            match pair {
                None => self.press(k),
                Some(pair) => self.turn(k, pair, s),
            }
        }

        if self.live {
            if self.fresh {
                if let Some(f) = &self.last {
                    for (i, px) in [&f.screen, &f.fft].into_iter().enumerate().filter(|p| !p.1.is_empty()) {
                        let n = (px.len() as f64).sqrt() as usize;
                        let im = egui::ColorImage::from_gray([n, n], px);
                        match &mut self.tex[i] {
                            Some(h) => h.set(im, egui::TextureOptions::LINEAR),
                            None => self.tex[i] = Some(ctx.load_texture(["camera", "fft"][i], im, egui::TextureOptions::LINEAR)),
                        }
                    }
                }
                self.fresh = false;
            }
            let fft = self.last.as_ref().is_some_and(|f| !f.fft.is_empty());
            let mut open = true;
            let pc = self.pc_tex;
            egui::Window::new("Control PC and camera (F8)").open(&mut open).default_pos(if narrow { pos2(10.0, 60.0) } else { pos2(480.0, 64.0) }).default_size([820.0_f32.min(max_w), 580.0_f32.min(max_h)]).max_width(max_w).max_height(max_h).vscroll(true).show(ctx, |ui| {
                if let Some(id) = pc {
                    ui.collapsing("Instrument controls", |ui| {
                        let w = ui.available_width();
                        ui.image((id, vec2(w, w * 0.625)));
                    });
                }
                let progress = self.obs.get("obs.camera_progress").copied().unwrap_or(0.0) as f32;
                ui.add(egui::ProgressBar::new(progress).text(format!("Acquiring · {:.2} s · auto contrast", self.val("exposure"))));
                let w = (ui.available_width() / if fft { 2.0 } else { 1.0 } - 6.0).max(64.0).min((max_h - 86.0).max(100.0));
                ui.horizontal(|ui| {
                    for (i, t) in self.tex.iter().enumerate().take(if fft { 2 } else { 1 }) {
                        let Some(t) = t else { continue };
                        let r = ui.image((t.id(), vec2(w, w))).rect;
                        if i == 0 {
                            let dx = self.obs.get("obs.camera_dx").copied().unwrap_or(0.0);
                            if dx > 0.0 {
                                let diff = self.val("mode") != 0.0;
                                let field = if diff { 1.0 / dx * 1e-9 } else { dx * self.gpu_n as f64 * 1e9 };
                                let target = field * 0.22;
                                let base = 10f64.powf(target.log10().floor());
                                let length = [1.0, 2.0, 5.0].into_iter().map(|v| v * base).filter(|v| *v <= target).last().unwrap_or(base);
                                let a = r.left_bottom() + vec2(18.0, -18.0);
                                let b = a + vec2((length / field) as f32 * r.width(), 0.0);
                                let p = ui.painter();
                                p.line_segment([a, b], Stroke::new(6.0, Color32::BLACK));
                                p.line_segment([a, b], Stroke::new(3.0, Color32::WHITE));
                                let label = format!("{length} {}", if diff { "nm⁻¹" } else { "nm" });
                                p.text(a + vec2(1.0, -8.0), Align2::LEFT_BOTTOM, &label, FontId::monospace(14.0), Color32::BLACK);
                                p.text(a + vec2(0.0, -9.0), Align2::LEFT_BOTTOM, label, FontId::monospace(14.0), Color32::WHITE);
                            }
                        }
                    }
                });
            });
            self.live = open;
        }

        // Session report for the instructor: lab, goals with timing, dose and instrument care.
        let mut rep = self.report;
        let t = self.report_text();
        egui::Window::new("Session report").open(&mut rep).default_width(360.0).show(ctx, |ui| {
            ui.add(egui::Label::new(egui::RichText::new(&t).monospace()).wrap());
            if ui.button("Copy to clipboard").clicked() {
                ui.ctx().copy_text(t.clone());
            }
            #[cfg(not(target_arch = "wasm32"))]
            if ui.button("Save temtwin-report.md").clicked() {
                let _ = std::fs::write("temtwin-report.md", &t);
            }
        });
        self.report = rep;
        let mut open = self.specimens;
        let (mut load, mut rescan, mut lab) = (None, false, None);
        egui::Window::new("Specimen & labs (F9)").open(&mut open).default_pos(pos2((viewport.width() - 290.0).max(10.0), 60.0)).default_width(260.0).max_width(max_w).max_height(max_h).vscroll(true).show(ctx, |ui| {
            let (cur, ex) = (self.obs.get("obs.specimen").copied().unwrap_or(-1.0) as usize, self.obs.get("obs.exchange").copied().unwrap_or(0.0));
            if ex > 0.0 {
                ui.add(egui::ProgressBar::new(1.0 - (ex / tem::EXCHANGE) as f32).text(format!("airlock: {:.0} s", ex.ceil())));
            }
            for (i, name) in self.names.iter().enumerate() {
                if ui.add_enabled(ex <= 0.0, egui::Button::new(name).selected(i == cur)).clicked() {
                    load = Some(i);
                }
            }
            ui.separator();
            ui.label("Labs (restart from scratch):");
            ui.horizontal_wrapped(|ui| {
                for (name, _) in LABS {
                    if ui.add(egui::Button::new(*name).selected(self.lab == Some(*name))).clicked() {
                        lab = Some(*name);
                    }
                }
            });
            ui.separator();
            if cfg!(target_arch = "wasm32") {
                ui.label("Add a specimen: drop a sample .toml anywhere on the page.");
                return;
            }
            ui.label(format!("Add a specimen: drop a sample .toml on this window, or save it in {} and rescan.", tem::sample_dir().display()));
            if ui.button("Rescan").clicked() {
                rescan = true;
            }
        });
        self.specimens = open;
        if let Some(l) = lab {
            self.load(l);
        }
        if let Some(i) = load {
            self.set("specimen", i as f64);
        }
        // Dropped sample files: validate and register (natively also saved to the sample directory); the
        // registry's version bump triggers the rescan below. Browsers only read files asynchronously.
        for f in ctx.input(|i| i.raw.dropped_files.clone()) {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let (path, dir) = (f.path().to_path_buf(), tem::sample_dir());
                let r = f.bytes().and_then(|b| String::from_utf8(b).map_err(|e| e.to_string())).and_then(|t| tem::add_sample(&t).map(|_| t));
                match r.and_then(|t| std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(dir.join(path.file_name().unwrap_or_default()), t)).map_err(|e| e.to_string())) {
                    Ok(()) => self.specimens = true,
                    Err(e) => eprintln!("{}: {e}", path.display()),
                }
            }
            #[cfg(target_arch = "wasm32")]
            wasm_bindgen_futures::spawn_local(async move {
                if let Ok(b) = f.bytes_async().await {
                    let t = String::from_utf8_lossy(&b);
                    if tem::add_sample(&t).is_ok() { worker::add_sample(&t); }
                }
            });
        }
        if tem::added_version() != self.added {
            (self.added, rescan, self.specimens) = (tem::added_version(), true, true);
        }
        if rescan {
            let (lib, errs) = tem::library(0, &[]);
            errs.iter().for_each(|e| eprintln!("sample: {e}"));
            self.names = lib.iter().map(|x| x.name.clone()).collect();
            let r = self.val("specimen.rescan") + 1.0;
            self.set("specimen.rescan", r);
        }

        if let Some(pi) = self.sel {
            let part = &self.m.parts[pi];
            let mut open = true;
            egui::Window::new(&part.name).id(egui::Id::new("part")).open(&mut open).anchor(Align2::RIGHT_BOTTOM, vec2(-10.0, -34.0)).collapsible(false).resizable(false).show(ctx, |ui| {
                ui.set_max_width(330.0);
                ui.label(if part.info.is_empty() { "Structural part." } else { &part.info });
                if !part.ctl.is_empty() {
                    ui.monospace(format!("{} = {:.4e}", part.ctl, self.val(&part.ctl)));
                }
            });
            if !open {
                self.sel = None;
            }
        }
    }

    fn hud(&mut self, ctx: &egui::Context, area: Rect) {
        if area.width() < 1000.0 || area.height() < 600.0 {
            // Touch access without the desktop toolbar spilling outside the viewport.
            // The room still carries the primary controls; this menu is an optional aid.
            let mut hit = None;
            egui::Area::new(egui::Id::new("touch-menu")).fixed_pos(area.min + vec2(10.0, 10.0)).show(ctx, |ui| {
                ui.spacing_mut().interact_size.y = 40.0;
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.menu_button("TEM · controls", |ui| {
                        egui::ScrollArea::vertical().max_height((area.height() - 90.0).max(150.0)).show(ui, |ui| {
                            for (label, key) in [("Control panel", Key::F7), ("Camera image", Key::F8), ("Specimen & labs", Key::F9), ("Sit / stand and walk", Key::F2), ("Hands on/off", Key::F14), ("Inspect column", Key::F3), ("Cutaway", Key::F4), ("Exploded view", Key::F5), ("Beam diagram", Key::F6), ("Instructions", Key::F13), ("Labels & guidance", Key::F1)] {
                                if ui.add_sized(vec2(190.0, 40.0), egui::Button::new(label)).clicked() {
                                    hit = Some(key);
                                    ui.close();
                                }
                            }
                            if ui.add_sized(vec2(190.0, 40.0), egui::Button::new(if self.fine { "Fine steps: on" } else { "Fine steps: off" })).clicked() {
                                self.fine ^= true;
                                ui.close();
                            }
                            if ui.add_sized(vec2(190.0, 40.0), egui::Button::new(if self.lights > 0.5 { "Dim room lights" } else { "Room lights on" })).clicked() {
                                self.lights = if self.lights > 0.5 { 0.12 } else { 1.0 };
                                ui.close();
                            }
                        });
                    });
                });
            });
            if let Some(k) = hit { self.key(k, false, egui::Modifiers::NONE, ctx); }
            if self.overlay {
                egui::Area::new(egui::Id::new("touch-guidance")).anchor(Align2::LEFT_BOTTOM, vec2(10.0, -30.0)).show(ctx, |ui| {
                    ui.set_max_width((area.width() - 40.0).min(520.0));
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.label("Drag a knob to turn it. Drag the room to look; pinch to zoom.");
                        if let Some((g, _, _)) = self.goals.iter().find(|g| !g.2) { ui.label(&g.text); }
                    });
                });
            }
            return;
        }
        if !self.overlay {
            // Immersive: everything the operator needs is on the instrument and the control PC.
            let mut on = false;
            egui::Area::new(egui::Id::new("help?")).anchor(Align2::RIGHT_TOP, vec2(-10.0, 10.0)).show(ctx, |ui| {
                on = ui.add(egui::Button::new(egui::RichText::new(" ? ").strong())).on_hover_text("Help: labels, keys, values, status (F1)").clicked();
            });
            self.overlay |= on;
            return;
        }
        let chip = |ui: &mut egui::Ui, c: Color32, slot: &str, txt: String| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(slot).monospace().strong().color(Color32::BLACK).background_color(c));
                ui.label(egui::RichText::new(txt).color(c));
            });
        };
        let w = self.wheel.map_or("hover a knob and scroll; click it to keep it on the wheel".into(), |k| format!("{}  {}    click it again or Esc to release", self.m.knobs[k].def.name, self.show(k)));
        let kk = self.keys.map_or("camera; press a knob's letter (F focus, M mag, I intensity...) to bind it".into(), |k| {
            let d = &self.m.knobs[k].def;
            format!("{}  {}    [{}] again or Esc to release", d.name, self.show(k), d.key)
        });
        egui::Area::new(egui::Id::new("hud")).fixed_pos(area.min + vec2(10.0, 10.0)).show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                chip(ui, ORANGE, " WHEEL ", w);
                chip(ui, BLUE, " W/S A/D ", kk);
                if self.m.window.is_some() {
                    chip(ui, Color32::from_gray(200), " SPACE ", "hold to lean in to the window; click the binoculars to look through them (Esc); room-light switch on the desk".into());
                }
                let held = |g: &twin_core::Goal, h: f64| if g.hold > 0.0 && h > 0.0 { format!("  (holding {h:.0}/{:.0} s)", g.hold) } else { String::new() };
                if self.ordered {
                    // Tutorial: one step at a time, why it matters, the knob to use glows.
                    let (n, i) = (self.goals.len(), self.goals.iter().position(|g| !g.2));
                    ui.separator();
                    match i {
                        Some(i) => {
                            let (g, h, _) = &self.goals[i];
                            ui.label(egui::RichText::new(format!("Step {} of {n}: {}{}", i + 1, g.text, held(g, *h))).color(ORANGE).strong());
                            if !g.why.is_empty() {
                                ui.add(egui::Label::new(egui::RichText::new(&g.why).color(Color32::from_gray(210))).wrap());
                            }
                        }
                        None => _ = ui.label(egui::RichText::new("Tutorial complete. F9: pick a lab.").color(Color32::from_rgb(120, 230, 120)).strong()),
                    }
                } else {
                    for (g, h, done) in &self.goals {
                        let c = if *done { Color32::from_rgb(120, 230, 120) } else { DIM };
                        ui.label(egui::RichText::new(format!("{} {}{}", if *done { "✔" } else { "○" }, g.text, if *done { String::new() } else { held(g, *h) })).color(c));
                    }
                }
            });
        });
        let mut toggles: Vec<(bool, &str, Key)> = vec![
            (self.specimens, "Specimen & labs F9", Key::F9),
            (self.view != View::Inspect, if self.view == View::Walk { "Walking F2" } else { "Seated F2" }, Key::F2),
            (self.view == View::Inspect, "Inspect F3", Key::F3),
            (self.cut, "Cutaway F4", Key::F4),
            (self.explode_on, "Explode F5", Key::F5),
            (self.beam, "Beam F6", Key::F6),
            (self.panel, "Panel F7", Key::F7),
            (self.live, "Camera F8", Key::F8),
            (self.help, "Keys", Key::F13),
            (self.report, "Report", Key::F12),
            (true, "? F1", Key::F1),
            (false, "Quit F10", Key::F10),
        ];
        let mut hit = None;
        egui::Area::new(egui::Id::new("bar")).anchor(Align2::RIGHT_TOP, vec2(-10.0, 10.0)).show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    for (on, t, k) in toggles.drain(..) {
                        if ui.add(egui::Button::new(t).selected(on)).clicked() {
                            hit = Some(k);
                        }
                    }
                });
            });
        });
        if let Some(k) = hit {
            self.key(k, false, egui::Modifiers::NONE, ctx);
        }
    }
}

impl eframe::App for App {
    /// TEM_INPUT script: synthetic events through egui's normal input path (headless tests, demos).
    fn raw_input_hook(&mut self, _ctx: &egui::Context, raw: &mut egui::RawInput) {
        if self.start.elapsed().as_secs_f64() < 2.0 {
            return;
        }
        let Some(t) = self.script.pop_front() else { return };
        let (cmd, arg) = t.split_once(' ').unwrap_or((&t, ""));
        eprintln!("TEM_INPUT {:.2}s: {t}", self.start.elapsed().as_secs_f64());
        let m = egui::Modifiers::NONE;
        if let Some((x, y)) = arg.split_once(',').filter(|_| cmd == "at").and_then(|(x, y)| Some((x.trim().parse().ok()?, y.trim().parse().ok()?))) {
            self.cursor = Some(pos2(x, y));
        }
        // Re-assert the scripted cursor every step (a real pointer, e.g. Xvfb's, would win otherwise).
        let at = self.cursor.unwrap_or_default();
        if self.cursor.is_some() {
            raw.events.push(egui::Event::PointerMoved(at));
        }
        let button = |pressed, button| egui::Event::PointerButton { pos: at, button, pressed, modifiers: m };
        match cmd {
            "at" => {}
            "wheel" => raw.events.push(egui::Event::MouseWheel { unit: egui::MouseWheelUnit::Line, delta: vec2(0.0, arg.parse().unwrap_or(1.0)), phase: egui::TouchPhase::Move, modifiers: m }),
            "key" => {
                if let Some(key) = Key::from_name(arg) {
                    raw.events.push(egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: m });
                    raw.events.push(egui::Event::Key { key, physical_key: None, pressed: false, repeat: false, modifiers: m });
                }
            }
            "hold" => {
                // hold W 60: press, keep it down 60 frames, release (walking).
                let (k, n) = arg.split_once(' ').unwrap_or((arg, "30"));
                if let Some(key) = Key::from_name(k) {
                    raw.events.push(egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers: m });
                    self.script.push_front(format!("release {k}"));
                    (1..n.parse().unwrap_or(30)).for_each(|_| self.script.push_front("wait".into()));
                }
            }
            "release" => {
                if let Some(key) = Key::from_name(arg) {
                    raw.events.push(egui::Event::Key { key, physical_key: None, pressed: false, repeat: false, modifiers: m });
                }
            }
            "click" | "rclick" => {
                let b = if cmd == "click" { egui::PointerButton::Primary } else { egui::PointerButton::Secondary };
                raw.events.push(button(true, b));
                self.script.push_front(format!("{cmd}-up"));
            }
            "click-up" | "up" => raw.events.push(button(false, egui::PointerButton::Primary)),
            // press; move dx,dy; up: a drag, one move per frame.
            "press" => raw.events.push(button(true, egui::PointerButton::Primary)),
            "move" => if let Some((x, y)) = arg.split_once(',').and_then(|(x, y)| Some((x.trim().parse::<f32>().ok()?, y.trim().parse::<f32>().ok()?))) {
                self.cursor = Some(at + vec2(x, y));
                raw.events.push(egui::Event::PointerMoved(at + vec2(x, y)));
            },
            "rclick-up" => raw.events.push(button(false, egui::PointerButton::Secondary)),
            "wait" => (1..arg.parse().unwrap_or(1)).for_each(|_| self.script.push_front("wait".into())),
            _ => eprintln!("TEM_INPUT: unknown step {t:?}"),
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let Some(rs) = frame.wgpu_render_state() else { return };
        // Wall-clock frame interval (stable_dt is per-frame CPU time, not the display rate).
        let now = ui.input(|i| i.time);
        let dt = ((now - self.last_t) as f32).clamp(1e-3, 0.25);
        self.last_t = now;
        self.fps += (1.0 / dt - self.fps) * 0.1;
        if self.poll() {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }

        self.walk(ui, dt);
        // Camera: smooth approach to the goal, eased blend between views.
        self.cam.approach(&self.goal, 1.0 - (-dt * 14.0).exp());
        self.explode += (self.explode_on as u8 as f32 - self.explode) * (1.0 - (-dt * 4.0).exp());
        self.blend = (self.blend + dt / 0.5).min(1.0);
        let (e1, d1, f1) = self.cam.pose(self.view, self.m.console);
        let s = self.blend * self.blend * (3.0 - 2.0 * self.blend);
        let (eye, dir, fov) = (self.from.0.lerp(e1, s), self.from.1.lerp(d1, s).normalize(), self.from.2 + (f1 - self.from.2) * s);
        // Lean in (hold Space) to see the screen through the window, as you would sit up and lean forward;
        // the binoculars (click them, Esc leaves) magnify a patch of the screen about 10x.
        let space = (self.lean_hold || ui.input(|i| i.key_down(Key::Space))) && self.view == View::Seat && self.m.window.is_some();
        self.lean += (space as u8 as f32 - self.lean) * (1.0 - (-dt * 6.0).exp());
        // Dark adaptation: with the room dimmed the eye grows ~25x more sensitive over a few seconds (minutes in
        // life, compressed here), so a ~1 pA/cm^2 HRTEM screen glows faintly; light adaptation takes half a second.
        let (dark, tau) = if self.lights > 0.5 { (1.0f32, 0.5) } else { (25.0, 4.0) };
        self.eye = (self.eye.ln() + (dark.ln() - self.eye.ln()) * (1.0 - (-dt / tau).exp())).exp();
        if (self.eye / self.eye_sent).ln().abs() > 0.03 {
            self.eye_sent = self.eye;
            self.set("view.eye", self.eye as f64);
        }
        let rect = ui.max_rect();
        let aspect = rect.width() / rect.height().max(1.0);
        // Narrower than 2:1: keep the width of the view (the whole console), not its height.
        let fov = 2.0 * ((fov / 2.0).tan() * (2.0 / aspect).max(1.0)).atan();
        let l = self.lean * self.lean * (3.0 - 2.0 * self.lean);
        let (eye, dir, fov) = match self.m.window {
            Some([_, bino, scr]) if self.bino && self.view == View::Seat => (bino, (scr - bino).normalize(), 5f32.to_radians()),
            Some([lean, _, scr]) => (eye.lerp(lean, l), dir.lerp((scr - lean).normalize(), l).normalize(), fov),
            None => (eye, dir, fov),
        };
        let (eye, dir, fov, up) = self.fixed.unwrap_or((eye, dir, fov, Vec3::Y));
        self.pose = (eye, dir);
        let proj = Proj { vp: glam::camera::rh::proj::directx::perspective(fov, aspect, 0.02, 40.0) * glam::camera::rh::view::look_to_mat4(eye, dir, up), rect, f: rect.height() / (2.0 * (fov / 2.0).tan()) };
        let dy = self.dys(eye);
        let cdir = Vec2::new(eye.x, eye.z).normalize_or(Vec2::Y);

        let resp = ui.interact(rect, egui::Id::new("scene"), egui::Sense::click_and_drag());
        self.input(ui, &resp, &proj, &dy, self.cut.then_some(cdir));
        let target = self.drag.map(|d| d.0);
        self.operator.update(&self.m.knobs, target, &self.ang, dt, self.view == View::Seat && !self.bino && s > 0.98 && self.fixed.is_none());

        let ppp = ctx.pixels_per_point();
        // At most ~2.5 Mpx (a bit over 1080p) for the 3D scene: high-DPI screens would otherwise shade 4-9x
        // the pixels for no visible gain; egui scales it up, its own text and panels stay sharp.
        let ppp = ppp.min((2.5e6 / (rect.width() * rect.height()).max(1.0)).sqrt());
        let size = [(rect.width() * ppp).round().max(1.0) as u32, (rect.height() * ppp).round().max(1.0) as u32];
        let g = self.globals(proj.vp, eye, cdir);
        let im = self.imaging();
        self.vals.insert("lens.il".into(), im.p_il.abs());
        self.vals.insert("lens.p".into(), im.p_p.abs());
        let tex = self.gpu.draw(rs, size, &g, &self.rows(&dy));
        if self.pc_tex.is_none() {
            let v = self.gpu.ink[1].create_view(&Default::default());
            self.pc_tex = Some(rs.renderer.write().register_native_texture(&rs.device, &v, wgpu::FilterMode::Linear));
        }
        let pt = ui.painter();
        pt.image(tex, rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);

        // Help overlay: keyboard letter and current value under each control (its name is printed on the pad).
        for (i, k) in self.m.knobs.iter().enumerate().filter(|(_, k)| self.overlay && !k.hidden) {
            let Some(s) = proj.screen(k.label + k.axis * 0.001 + (k.label - k.c).normalize_or_zero() * 0.012).filter(|s| rect.contains(*s)) else { continue };
            let size = (proj.f / (k.label - eye).length() * 0.015).min(17.0);
            if size < 6.5 {
                continue;
            }
            let bound = if self.wheel == Some(i) { Some(ORANGE) } else if self.keys == Some(i) { Some(BLUE) } else { None };
            let r = Rect::from_min_size(s, vec2(0.0, 0.0));
            let l2 = match k.def.key.as_str() {
                "" => String::new(),
                "Minus" => "[-]".into(),
                key => format!("[{key}]"),
            };
            let r2 = pt.text(pos2(s.x, r.bottom()), Align2::CENTER_TOP, l2, FontId::monospace(size * 0.85), bound.unwrap_or(DIM));
            // Value on its own line so neighbouring buttons never overprint each other.
            if bound.is_some() || k.def.toggle || self.hover == Some(Hit::Knob(i)) {
                let on = k.def.toggle && self.on(i);
                pt.text(pos2(s.x, r2.bottom()), Align2::CENTER_TOP, self.show(i), FontId::monospace(size * 0.8), bound.unwrap_or(if on { Color32::from_rgb(120, 220, 120) } else { DIM }));
            }
        }

        // Cutaway / explode: leader-line labels for documented column parts, split left/right.
        let right = dir.cross(Vec3::Y).normalize_or(Vec3::X);
        if self.overlay && self.view == View::Inspect && (self.cut || self.explode > 0.05) {
            let mut doc: Vec<usize> = (0..self.m.parts.len()).filter(|&i| self.m.parts[i].column && !self.m.parts[i].info.is_empty()).collect();
            doc.sort_by(|&a, &b| (self.m.parts[b].lo.y + self.m.parts[b].hi.y).total_cmp(&(self.m.parts[a].lo.y + self.m.parts[a].hi.y)));
            let ax = Vec3::Y * self.cam.ty;
            let mut sides: [Vec<(Pos2, &str)>; 2] = [vec![], vec![]];
            for (n, &i) in doc.iter().enumerate() {
                let part = &self.m.parts[i];
                let c = (part.lo + part.hi) / 2.0 + Vec3::Y * dy[i];
                let half = (part.hi - part.lo).x.max((part.hi - part.lo).z) * 0.5;
                let (side, a) = if c.x.hypot(c.z) < 0.03 { (n % 2, c + right * half * 0.85 * if n % 2 == 1 { 1.0 } else { -1.0 }) } else { (((c - ax).dot(right) > 0.0) as usize, c) };
                if let Some(s) = proj.screen(a).filter(|s| rect.contains(*s)) {
                    sides[side].push((s, &part.name));
                }
            }
            for (side, items) in sides.iter_mut().enumerate() {
                let sg = if side == 1 { 1.0 } else { -1.0 };
                let x = proj.screen(ax + right * 0.42 * sg).map_or(rect.center().x + 300.0 * sg, |s| s.x).clamp(rect.left() + 190.0, rect.right() - 190.0);
                items.sort_by(|a, b| a.0.y.total_cmp(&b.0.y));
                let mut last = f32::MIN;
                for (s, name) in items.iter() {
                    let y = s.y.max(last + 15.0);
                    last = y;
                    pt.line_segment([*s, pos2(x - 4.0 * sg, y)], Stroke::new(1.0, Color32::from_white_alpha(90)));
                    pt.circle_filled(*s, 2.0, Color32::WHITE);
                    pt.text(pos2(x, y), if side == 1 { Align2::LEFT_CENTER } else { Align2::RIGHT_CENTER }, *name, FontId::proportional(13.0), Color32::WHITE);
                }
            }
        }
        if self.beam {
            self.draw_beam(pt, &proj, right);
        }
        if self.bino && self.view == View::Seat {
            // Looking through the eyepieces: a round field, black outside.
            let (c, r) = (rect.center(), rect.height().min(rect.width()) * 0.42);
            let big = rect.width().max(rect.height()) * 2.0;
            let mut mesh = egui::Mesh::default();
            for i in 0..=96 {
                let a = std::f32::consts::TAU * i as f32 / 96.0;
                let d = vec2(a.cos(), a.sin());
                mesh.colored_vertex(c + d * r, Color32::BLACK);
                mesh.colored_vertex(c + d * big, Color32::BLACK);
                if i > 0 {
                    let k = 2 * i as u32;
                    mesh.add_triangle(k - 2, k - 1, k);
                    mesh.add_triangle(k - 1, k + 1, k);
                }
            }
            pt.add(mesh);
            pt.circle_stroke(c, r, Stroke::new(r * 0.08, Color32::from_black_alpha(160)));
        }

        // Hover card and status line.
        if let (true, Some(h), Some(at)) = (self.overlay, self.hover, resp.hover_pos()) {
            let txt = match h {
                Hit::Knob(k) => {
                    let d = &self.m.knobs[k].def;
                    let how = if d.toggle { format!("click or [{}]: toggle", d.key) } else { format!("scroll / drag: turn   click: keep on wheel   [{}] or right-click: W/S", d.key) };
                    Some(format!("{}   {}\n{}\n{how}", d.name, self.show(k), d.info))
                }
                Hit::Part(p) if self.view == View::Inspect || !self.m.parts[p].info.is_empty() => Some(format!("{}\n{}", self.m.parts[p].name, self.m.parts[p].info)),
                _ => None,
            };
            if let Some(t) = txt.filter(|_| self.drag.is_none()) {
                bubble(pt, at, t, rect);
            }
        }
        // Without the overlay, the control under the pointer still names itself and its reading: the printed
        // lettering is as small as on the real panels.
        if let (false, Some(Hit::Knob(k)), Some(at)) = (self.overlay, self.hover, resp.hover_pos()) {
            if self.drag.is_none() && self.turned.is_none_or(|t| t.0 != k || self.last_t - t.1 >= 1.5) {
                bubble(pt, at, format!("{}   {}", self.m.knobs[k].def.name, self.show(k)), rect);
            }
        }
        // The knob being turned shows its reading beside it for a moment, aids on or off.
        if let Some(at) = self.turned.filter(|t| self.last_t - t.1 < 1.5).and_then(|(k, _)| proj.screen(self.m.knobs[k].c).map(|s| (k, s))) {
            let (k, s) = at;
            bubble(pt, s - vec2(0.0, 60.0), format!("{}   {}{}", self.m.knobs[k].def.name, self.show(k), if self.fine { "   (fine)" } else { "" }), rect);
        }
        let o = |k: &str| self.obs.get(k).copied().unwrap_or(0.0);
        let mag = if self.val("mode") != 0.0 { format!("CAM L {:.0} mm", self.val("cam.l") * 1e3) } else { format!("MAG {:.1} kx", self.val("mag") / 1e3) };
        let status = format!(
            "t {:6.1} s   {:.0} kV   {mag}   px {:.3} nm   beam {:.2} nA   screen {:.1} pA/cm²   {:.2} e/Å²/s   {}   {:3.0} fps{}",
            self.t,
            o("obs.kv") * 1e-3,
            o("obs.dx") * 1e9,
            o("obs.current") * 1e9,
            o("obs.screen_j") * 1.602e-19 * 1e-4 * 1e12,
            o("obs.dose_rate") * 1e-20,
            if o("obs.level") > 0.5 { "multislice" } else { "projection" },
            self.fps,
            [
                (o("obs.exchange") > 0.0, "   AIRLOCK: specimen exchange".to_string()),
                (o("obs.exchange") <= 0.0 && self.obs.contains_key("obs.vacuum_ok") && o("obs.vacuum_ok") == 0.0, "   VACUUM FAULT: valves closed".into()),
                (self.val("beam.blank") != 0.0, "   BLANKED".into()),
                (o("obs.fil_wear") > 2.0, format!("   FILAMENT OVERHEATED: wearing {:.0}x", o("obs.fil_wear"))),
                (o("obs.ccd_burn") > 0.05, "   CCD BURN: lower the beam on the camera".into()),
                (self.val("filter.zl") != 0.0, format!("   ZL filter, t/λ {:.2}", o("obs.t_lambda"))),
                (self.val("stem") != 0.0, format!("   STEM {} α {:.0} mrad, probe {:.2} nm rms, {:.1} pA", ["HAADF", "ADF", "BF"][(self.val("stem.det") as usize).min(2)], o("obs.probe_alpha") * 1e3, o("obs.probe") * 1e9, o("obs.current") * 1e12)),
            ].into_iter().filter(|x| x.0).map(|x| x.1).collect::<String>()
        );
        if self.overlay {
            pt.text(rect.left_bottom() + vec2(10.0, -8.0), Align2::LEFT_BOTTOM, status, FontId::monospace(12.0), DIM);
        }

        self.hud(&ctx, rect);
        self.windows(&ctx);

        if let Some((path, at, sent)) = &mut self.shot {
            if !*sent && self.start.elapsed().as_secs_f64() > *at {
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
                *sent = true;
            }
            let shots: Vec<_> = ui.input(|i| i.raw.events.iter().filter_map(|e| if let egui::Event::Screenshot { image, .. } = e { Some(image.clone()) } else { None }).collect());
            for im in shots {
                if let Err(e) = write_ppm(path, &im) {
                    eprintln!("{path}: {e}");
                }
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            ctx.request_repaint();
        }
        if self.blend < 1.0 || (self.explode - self.explode_on as u8 as f32).abs() > 1e-3 || (self.cam.az - self.goal.az).abs() + (self.cam.dist - self.goal.dist).abs() + (self.cam.yaw - self.goal.yaw).abs() + (self.cam.ty - self.goal.ty).abs() > 1e-4 {
            ctx.request_repaint();
        }
    }
}

/// Scenario -> (geometry, sim, resolution, specimen names).
fn setup(mut s: twin_core::Scenario, live: bool, n: u32) -> Result<(Model, twin_core::Sim, u32, Vec<String>), String> {
    let n: u32 = s.get("n", n);
    s.extra.insert("n".into(), (n as i64).into());
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let inst = env("TEM_INSTRUMENT").or(INSTRUMENT.get().cloned()).unwrap_or_else(|| s.get("instrument", "jeol-2100".to_string()));
    let console = env("TEM_CONSOLE").map(|c| std::fs::read_to_string(&c).map_err(|e| format!("{c}: {e}"))).transpose()?;
    let m = Model::named(&inst, env("TEM_ROOM").as_deref(), console.as_deref())?;
    let _ = INSTRUMENT.set(m.scope.clone());
    s.extra.insert("instrument".into(), m.scope.clone().into());
    let sim = if live { tem::sim_live(&s)? } else { tem::sim_from(&s)? };
    let names = tem::library(s.seed, &[]).0.iter().map(|x| x.name.clone()).collect();
    Ok((m, sim, n, names))
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let vr = args.iter().any(|a| a == "--vr");
    let attach = args.iter().any(|a| a == "--attach");
    let first = attach.then(|| Frame::read(&mut std::io::stdin().lock())).transpose().map_err(|e| format!("--attach: no frame on stdin ({e})"))?;
    let title = args.iter().find(|a| !a.starts_with("--")).and_then(|p| std::path::Path::new(p).file_stem()).map_or(if attach { "attached" } else { "00-tutorial" }.into(), |s| s.to_string_lossy().into_owned());
    let mut s = match args.iter().find(|a| !a.starts_with("--")) {
        Some(p) => twin_core::Scenario::load(p)?,
        None => toml::from_str(LABS[0].1).map_err(|e| e.to_string())?, // first run: the tutorial
    };
    if let Some(f) = first {
        s.extra.insert("n".into(), ((f.screen.len() as f64).sqrt() as i64).into());
        *ATTACHED.lock().map_err(|e| e.to_string())? = Some(f);
    }
    let (m, sim, n, names) = setup(s, true, 512)?;
    if vr {
        #[cfg(feature = "vr")]
        return vr::run(m, sim, n, names, title);
        #[cfg(not(feature = "vr"))]
        return Err("built without headset support: cargo build --release -p tem-view --features vr".into());
    }
    let opts = eframe::NativeOptions { viewport: egui::ViewportBuilder::default().with_title("TEM twin").with_inner_size([1440.0, 900.0]), renderer: eframe::Renderer::Wgpu, ..Default::default() };
    eframe::run_native("tem-view", opts, Box::new(move |cc| {
        let mut a = App::new(cc, m, sim, n, names)?;
        a.title = title;
        Ok(Box::new(a))
    }))
        .map_err(|e| format!("{e}\nNo usable GPU or window. NixOS: run inside `nix develop`. Force a backend: WGPU_BACKEND=vulkan|metal|dx12|gl."))
}

/// Browser: `index.html#03-au-hrtem` opens a lab; no hash = tutorial. 256^2 sim (one thread).
#[cfg(target_arch = "wasm32")]
fn main() {
    use eframe::wasm_bindgen::JsCast;
    let Some(win) = eframe::web_sys::window() else { return }; // a simulation worker
    let title = worker::lab_name();
    if let Some(i) = worker::instrument_name() {
        let _ = INSTRUMENT.set(i);
    }
    let s = lab(&title, 256).expect("scenario");
    let (m, sim, n, names) = setup(s, false, 256).expect("setup");
    let canvas = win.document().and_then(|d| d.get_element_by_id("tem")).expect("#tem canvas").dyn_into::<eframe::web_sys::HtmlCanvasElement>().expect("canvas");
    wasm_bindgen_futures::spawn_local(async move {
        let ready = canvas.clone();
        let options = eframe::WebOptions { max_fps: Some(30), ..Default::default() };
        let result = eframe::WebRunner::new().start(canvas, options, Box::new(move |cc| {
            let mut app = App::new(cc, m, sim, n, names)?;
            app.title = title;
            Ok(Box::new(app))
        })).await;
        let loading = win.document().and_then(|d| d.get_element_by_id("loading"));
        match result {
            Ok(()) => {
                let _ = ready.set_attribute("data-ready", "true");
                if let Some(el) = loading { el.remove(); }
            }
            Err(err) => {
                if let Some(el) = loading { el.set_text_content(Some(&format!("TEM could not start: {err:?}. Open this file in a browser with WebGL 2 enabled."))); }
            }
        }
    });
}
