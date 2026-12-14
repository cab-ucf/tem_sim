//! Instrument-agnostic engine core: FMI-style signal bus, observable-driven fidelity
//! scheduler, events (faults are events), deterministic RNG, append-only replay log.
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, io::Write, sync::Arc};

/// Image observable (screen, detector frame), row-major.
#[derive(Clone, Debug, Default)]
pub struct Image {
    pub w: usize,
    pub h: usize,
    pub px: Vec<f32>,
}

/// Three typed channels. Keys are dotted paths, values SI.
#[derive(Clone, Debug, Default)]
pub struct Bus {
    /// Operator inputs. Same key space for twin and real instrument.
    pub controls: BTreeMap<String, f64>,
    /// Instrument state, including injected `fault.*`.
    pub state: BTreeMap<String, f64>,
    /// Scalar readouts (gauges).
    pub obs: BTreeMap<String, f64>,
    /// Image readouts (screen, live FFT).
    pub screens: BTreeMap<String, Arc<Image>>,
    /// Scenario goals and how long each has held (s); `done` latches. `ordered`: tutorial, one step at a time.
    pub goals: Vec<(Goal, f64, bool)>,
    pub ordered: bool,
}

impl Bus {
    pub fn st(&self, k: &str) -> f64 {
        self.state.get(k).copied().unwrap_or(0.0)
    }
    pub fn apply(&mut self, e: &Event) {
        let m = if e.key.starts_with("fault.") { &mut self.state } else { &mut self.controls };
        m.insert(e.key.clone(), e.value);
    }
}

/// Anything entering the bus from outside a module: knob, fault, scenario cue, agent.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct Event {
    pub t: f64,
    pub key: String,
    pub value: f64,
}

/// One fidelity level; `err` is the module's current estimate on what is being observed.
#[derive(Clone, Debug)]
pub struct Fidelity {
    pub name: &'static str,
    pub cost: f64,
    pub err: f64,
}

/// Lab objective: `key` (obs, control or state) inside [min, max] for `hold` seconds.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Goal {
    pub key: String,
    #[serde(default = "neg_inf")]
    pub min: f64,
    #[serde(default = "pos_inf")]
    pub max: f64,
    #[serde(default)]
    pub hold: f64,
    pub text: String,
    /// Tutorial: why this step matters, and the control to highlight.
    #[serde(default)]
    pub why: String,
    #[serde(default)]
    pub knob: String,
}
fn neg_inf() -> f64 {
    f64::NEG_INFINITY
}
fn pos_inf() -> f64 {
    f64::INFINITY
}

pub trait Module {
    /// Called before level selection so fidelity errors reflect this step's controls.
    fn observe(&mut self, _bus: &Bus) {}
    fn step(&mut self, t: f64, dt: f64, bus: &mut Bus) -> Option<Event>;
    /// Ordered cheap -> expensive.
    fn levels(&self) -> &[Fidelity];
    fn set_level(&mut self, l: usize);
}

pub struct Sim {
    pub t: f64,
    pub bus: Bus,
    /// Max tolerated error on observed quantities.
    pub budget: f64,
    modules: Vec<Box<dyn Module + Send>>,
    queue: Vec<Event>,
    log: Option<Box<dyn Write + Send>>,
}

impl Sim {
    pub fn new(budget: f64) -> Self {
        Self { t: 0.0, bus: Bus::default(), budget, modules: vec![], queue: vec![], log: None }
    }
    pub fn add(mut self, m: impl Module + Send + 'static) -> Self {
        self.modules.push(Box::new(m));
        self
    }
    /// Every applied event is logged as `t<TAB>key<TAB>value`; see [`read_log`].
    pub fn log_to(mut self, w: impl Write + Send + 'static) -> Self {
        self.log = Some(Box::new(w));
        self
    }
    pub fn schedule(&mut self, ev: impl IntoIterator<Item = Event>) {
        self.queue.extend(ev);
        self.queue.sort_by(|a, b| a.t.total_cmp(&b.t)); // stable: FIFO on ties
    }
    /// Live input (UI, instructor, agent); applied at the start of the next step.
    pub fn input(&mut self, key: &str, value: f64) {
        self.schedule([Event { t: self.t, key: key.into(), value }]);
    }
    /// The value the next step will apply for `key`, if an input is waiting.
    pub fn pending(&self, key: &str) -> Option<f64> {
        self.queue.iter().rfind(|e| e.t <= self.t && e.key == key).map(|e| e.value)
    }
    pub fn step(&mut self, dt: f64) {
        let due = self.queue.partition_point(|e| e.t <= self.t);
        for e in self.queue.drain(..due).collect::<Vec<_>>() {
            if let Some(w) = &mut self.log {
                let _ = writeln!(w, "{}\t{}\t{}", e.t, e.key, e.value);
            }
            self.bus.apply(&e);
        }
        let mut out = vec![];
        for m in &mut self.modules {
            m.observe(&self.bus);
            let lv = m.levels();
            let l = lv.iter().position(|f| f.err <= self.budget).unwrap_or(lv.len().saturating_sub(1));
            m.set_level(l);
            out.extend(m.step(self.t, dt, &mut self.bus));
        }
        self.schedule(out);
        let b = &mut self.bus;
        let first = b.goals.iter().position(|g| !g.2).unwrap_or(b.goals.len());
        for i in 0..b.goals.len() {
            if b.ordered && i != first {
                continue;
            }
            let k = b.goals[i].0.key.as_str();
            let v = b.obs.get(k).or(b.controls.get(k)).or(b.state.get(k)).copied().unwrap_or(0.0);
            let g = &mut b.goals[i];
            let ok = v >= g.0.min && v <= g.0.max;
            g.1 = if ok { g.1 + dt } else { 0.0 };
            g.2 |= ok && g.1 >= g.0.hold;
        }
        self.t += dt;
    }
}

pub fn read_log(s: &str) -> Vec<Event> {
    s.lines()
        .filter_map(|l| {
            let mut f = l.split('\t');
            Some(Event { t: f.next()?.parse().ok()?, key: f.next()?.into(), value: f.next()?.parse().ok()? })
        })
        .collect()
}

/// Scenario file: seed, initial controls, timed events/faults; instrument-specific keys in `extra`.
/// `spread`: events with that key are moved by up to ± that much, drawn from the seed (benchmark faults).
#[derive(Deserialize, Default)]
pub struct Scenario {
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub controls: BTreeMap<String, f64>,
    #[serde(default)]
    pub event: Vec<Event>,
    #[serde(default)]
    pub goal: Vec<Goal>,
    #[serde(default)]
    pub spread: BTreeMap<String, f64>,
    #[serde(flatten)]
    pub extra: toml::Table,
}

impl Scenario {
    pub fn load(path: &str) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        toml::from_str(&s).map_err(|e| format!("{path}: {e}"))
    }
    pub fn get<T: serde::de::DeserializeOwned>(&self, k: &str, d: T) -> T {
        self.extra.get(k).and_then(|v| v.clone().try_into().ok()).unwrap_or(d)
    }
    pub fn apply(&self, sim: &mut Sim) {
        sim.bus.controls.extend(self.controls.clone());
        sim.bus.goals = self.goal.iter().map(|g| (g.clone(), 0.0, false)).collect();
        sim.bus.ordered = self.get("tutorial", false);
        let mut r = Rng::hash(self.seed, 0, 29);
        let mut draw = |e: &Event| e.value + self.spread.get(&e.key).map_or(0.0, |s| s * (2.0 * r.f64() - 1.0));
        sim.schedule(self.event.iter().map(|e| Event { value: draw(e), ..e.clone() }).collect::<Vec<_>>());
    }
}

/// SplitMix64: tiny, deterministic, seedable per tile/row.
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    /// A stream per (seed, a, b): SplitMix steps chained through each key, so no two tiles share one. (An XOR of
    /// the keys' products did: 1 tile in 5 of a 60 um nanotube field was a translated copy of another.)
    pub fn hash(seed: u64, a: i64, b: i64) -> Self {
        let mut r = Rng(seed);
        r.0 = r.u64() ^ a as u64;
        r.0 = r.u64() ^ b as u64;
        r.u64();
        r
    }
    pub fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn f64(&mut self) -> f64 {
        (self.u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let u = self.f64().max(1e-300);
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * self.f64()).cos()
    }
    pub fn poisson(&mut self, l: f64) -> f64 {
        if l > 30.0 {
            return (l + l.sqrt() * self.normal()).round().max(0.0);
        }
        let (e, mut k, mut p) = ((-l).exp(), 0.0, self.f64());
        while p > e {
            k += 1.0;
            p *= self.f64();
        }
        k
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_two_tiles_share_a_stream() {
        let mut seen = std::collections::HashSet::new();
        assert!((-500..500).all(|a| (-500..500).all(|b| seen.insert(Rng::hash(3, a, b).u64()))));
    }

    struct Probe(Vec<Fidelity>, usize);
    impl Module for Probe {
        fn step(&mut self, _: f64, _: f64, b: &mut Bus) -> Option<Event> {
            b.obs.insert("level".into(), self.1 as f64);
            None
        }
        fn levels(&self) -> &[Fidelity] {
            &self.0
        }
        fn set_level(&mut self, l: usize) {
            self.1 = l
        }
    }

    #[test]
    fn scheduler_picks_cheapest_within_budget_and_events_apply_in_order() {
        let lv = vec![
            Fidelity { name: "l0", cost: 1.0, err: 0.5 },
            Fidelity { name: "l1", cost: 10.0, err: 0.01 },
        ];
        let mut s = Sim::new(0.1).add(Probe(lv, 0));
        s.schedule([
            Event { t: 0.2, key: "fault.x".into(), value: 1.0 },
            Event { t: 0.0, key: "a".into(), value: 2.0 },
        ]);
        s.step(0.1);
        assert_eq!(s.bus.obs["level"], 1.0);
        assert_eq!(s.bus.controls["a"], 2.0);
        assert!(s.bus.state.get("fault.x").is_none());
        s.step(0.1);
        s.step(0.1);
        assert_eq!(s.bus.st("fault.x"), 1.0);
    }

    #[test]
    fn seeded_spread_moves_only_its_events() {
        let mut s: Scenario = toml::from_str("[[event]]\nt = 0\nkey = \"f\"\nvalue = 1\n[[event]]\nt = 0\nkey = \"g\"\nvalue = 1\n[spread]\nf = 0.5").unwrap();
        let run = |s: &Scenario| {
            let mut sim = Sim::new(0.1);
            s.apply(&mut sim);
            sim.step(0.1);
            (sim.bus.controls["f"], sim.bus.controls["g"])
        };
        let a = run(&s);
        assert!(a.0 != 1.0 && (a.0 - 1.0).abs() <= 0.5 && a.1 == 1.0 && run(&s) == a);
        s.seed = 1;
        assert!(run(&s).0 != a.0);
    }

    #[test]
    fn log_roundtrip() {
        let e = read_log("0.5\tobj.focus\t-6e-8\nbad\n");
        assert_eq!(e, vec![Event { t: 0.5, key: "obj.focus".into(), value: -6e-8 }]);
    }
}
