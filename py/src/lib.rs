//! Python API to the TEM twin, low level: build a simulation from a scenario, drive its controls, step it, and
//! read frames (numpy), readouts and, for experimenters, ground truth (faults, nanotubes, knock-on cross
//! sections); or watch and work it in the 3D console. `temtwin.open` (python/temtwin) builds the operator's
//! microscope on top.
use numpy::{PyArray1, PyArrayMethods};
use pyo3::{exceptions::{PyKeyError, PyValueError}, prelude::*, types::PyDict};
use std::{collections::BTreeMap, io::{BufRead, BufReader}, process::{Child, ChildStdin, Command, Stdio}, sync::{Arc, Mutex, mpsc}, time::{Duration, Instant}};
use tem::frame::Frame;
use twin_core::Scenario;

fn err(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn known(key: &str) -> PyResult<&str> {
    tem::controls::check(key).map_err(PyKeyError::new_err)
}

/// The 3D console attached to a simulation (`tem-view --attach`): frames down its stdin, knob turns back up.
struct View {
    child: Child,
    pipe: ChildStdin,
    knobs: mpsc::Receiver<(String, f64)>,
    seen: u64,
    shown: Instant,
}

impl View {
    /// The console's knob turns, for the next step.
    fn turns(&mut self, sim: &mut twin_core::Sim) {
        for (k, v) in self.knobs.try_iter() {
            sim.input(&k, v);
            self.seen += 1;
        }
    }
    /// Show the state, at most 30 times a second unless `now`. False once the console is closed.
    fn show(&mut self, sim: &twin_core::Sim, now: bool) -> bool {
        if !now && self.shown.elapsed() < Duration::from_secs_f64(1.0 / 30.0) {
            return true;
        }
        self.shown = Instant::now();
        Frame::of(sim, self.seen).write(&mut self.pipe).is_ok()
    }
}

impl Drop for View {
    fn drop(&mut self) {
        let _ = (self.child.kill(), self.child.wait());
    }
}

/// A running microscope. `scenario`: path to a scenario TOML; `toml`: its text instead; keyword overrides
/// (`scene`, `n`, `seed`, `exchange`, `stage_speed`, `budget`, `samples`: sample-file TOML texts for this
/// microscope's library, ...) replace scenario keys. Control changes apply at the start of the next `step` and are
/// logged, like knob turns.
#[pyclass]
struct Sim {
    sim: Mutex<twin_core::Sim>,
    seed: u64,
    samples: Vec<String>,
    library: Vec<Arc<tem_specimen::Scene>>,
    instrument: String,
    view: Mutex<Option<View>>,
}

#[pymethods]
impl Sim {
    #[new]
    #[pyo3(signature = (scenario = None, *, toml = None, live = false, **overrides))]
    fn new(scenario: Option<&str>, toml: Option<&str>, live: bool, overrides: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut s: Scenario = match (scenario, toml) {
            (Some(p), _) => Scenario::load(p).map_err(err)?,
            (None, Some(t)) => toml::from_str(t).map_err(err)?,
            (None, None) => Scenario::default(),
        };
        for (k, v) in overrides.map(|d| d.iter().collect::<Vec<_>>()).unwrap_or_default() {
            let k: String = k.extract()?;
            if k == "seed" {
                s.seed = v.extract()?;
            } else if let Ok(i) = v.extract::<i64>() {
                s.extra.insert(k, i.into());
            } else if let Ok(f) = v.extract::<f64>() {
                s.extra.insert(k, f.into());
            } else if let Ok(l) = v.extract::<Vec<String>>() {
                s.extra.insert(k, l.into());
            } else {
                s.extra.insert(k, v.extract::<String>()?.into());
            }
        }
        let sim = if live { tem::sim_live(&s) } else { tem::sim_from(&s) }.map_err(err)?;
        let samples: Vec<String> = s.get("samples", vec![]);
        Ok(Self { sim: Mutex::new(sim), seed: s.seed, library: tem::library(s.seed, &samples).0, samples, instrument: s.get("instrument", String::new()), view: Mutex::default() })
    }

    /// Set a control (or, for experimenters, a `fault.*` state); an unknown key is a KeyError.
    fn set(&mut self, key: &str, value: f64) -> PyResult<()> {
        self.sim.get_mut().unwrap().input(known(key)?, value);
        Ok(())
    }

    /// Several controls at once: `sim.update({"mag": 2e5, "obj.focus": -5e-7})`.
    fn update(&mut self, values: BTreeMap<String, f64>) -> PyResult<()> {
        values.keys().try_for_each(|k| known(k).map(drop))?;
        let sim = self.sim.get_mut().unwrap();
        values.iter().for_each(|(k, v)| sim.input(k, *v));
        Ok(())
    }

    /// A control's value (defaults and inputs not yet stepped included) or a `fault.*` state.
    fn get(&self, key: &str) -> PyResult<f64> {
        let (sim, key) = (self.sim.lock().unwrap(), known(key)?);
        Ok(sim.pending(key).unwrap_or_else(|| if key.starts_with("fault.") { sim.bus.st(key) } else { tem::ctl(&sim.bus, key) }))
    }

    /// Advance `steps` steps of `dt` seconds of instrument time.
    #[pyo3(signature = (dt = 0.1, steps = 1))]
    fn step(&mut self, py: Python<'_>, dt: f64, steps: usize) {
        let (sim, view) = (self.sim.get_mut().unwrap(), self.view.get_mut().unwrap());
        py.allow_threads(|| {
            for _ in 0..steps {
                if let Some(v) = view.as_mut() {
                    v.turns(sim);
                }
                sim.step(dt);
                if view.as_mut().is_some_and(|v| !v.show(sim, false)) {
                    *view = None;
                }
            }
        });
    }

    /// Open the 3D console on this simulation (`tem-view` on PATH, or `$TEM_VIEWER`): it shows what this simulation
    /// computes as it steps, and its knobs drive it too.
    fn show(&mut self) -> PyResult<()> {
        let exe = std::env::var("TEM_VIEWER").unwrap_or("tem-view".into());
        let mut child = Command::new(&exe).arg("--attach").env("TEM_INSTRUMENT", &self.instrument).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()
            .map_err(|e| err(format!("{exe}: {e}; install it (cargo install --path crates/view) or set TEM_VIEWER")))?;
        let (tx, knobs) = mpsc::channel();
        let out = BufReader::new(child.stdout.take().unwrap());
        std::thread::spawn(move || {
            for l in out.lines().map_while(Result::ok) {
                let mut w = l.split_whitespace();
                if let (Some(k), Some(Ok(v))) = (w.next(), w.next().map(str::parse)) && tx.send((k.to_string(), v)).is_err() {
                    break;
                }
            }
        });
        let mut v = View { pipe: child.stdin.take().unwrap(), child, knobs, seen: 0, shown: Instant::now() };
        v.show(self.sim.get_mut().unwrap(), true);
        *self.view.get_mut().unwrap() = Some(v);
        Ok(())
    }

    /// Run in real time while the console is open (at most `seconds` of wall-clock time): the 3D game, on this
    /// simulation. Ctrl-C stops it.
    #[pyo3(signature = (seconds = f64::INFINITY))]
    fn live(&mut self, py: Python<'_>, seconds: f64) -> PyResult<()> {
        let (sim, view) = (self.sim.get_mut().unwrap(), self.view.get_mut().unwrap());
        if view.is_none() {
            return Err(err("no console: show() first"));
        }
        py.allow_threads(|| {
            let (t0, mut last) = (Instant::now(), Instant::now());
            while let Some(v) = view.as_mut().filter(|_| t0.elapsed().as_secs_f64() < seconds) {
                Python::with_gil(|py| py.check_signals())?;
                std::thread::sleep(Duration::from_secs_f64(1.0 / 30.0).saturating_sub(last.elapsed()));
                v.turns(sim);
                let now = Instant::now();
                tem::step_live(sim, (now - last).as_secs_f64());
                last = now;
                if !v.show(sim, true) {
                    *view = None;
                }
            }
            Ok(())
        })
    }

    /// Instrument time (s).
    #[getter]
    fn t(&self) -> f64 {
        self.sim.lock().unwrap().t
    }

    /// Every readout, ground truth included.
    fn obs(&self) -> BTreeMap<String, f64> {
        self.sim.lock().unwrap().bus.obs.clone()
    }

    /// What the console shows an operator.
    fn console(&self) -> BTreeMap<String, f64> {
        self.sim.lock().unwrap().bus.obs.iter().filter(|(k, _)| tem::CONSOLE.contains(&k.as_str())).map(|(k, v)| (k.clone(), *v)).collect()
    }

    /// A screen as float32 [h, w]: "screen" (camera, e/pixel), "fft" (live power spectrum), "phosphor" (e/s).
    #[pyo3(signature = (name = "screen"))]
    fn image<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let im = self.sim.lock().unwrap().bus.screens.get(name).cloned().ok_or_else(|| err(format!("no screen {name}; have {:?}", self.screens())))?;
        Ok(PyArray1::from_slice(py, &im.px).reshape([im.h, im.w])?.into_any())
    }

    fn screens(&self) -> Vec<String> {
        self.sim.lock().unwrap().bus.screens.keys().cloned().collect()
    }

    /// Scenario goals: (key, passed, text).
    fn goals(&self) -> Vec<(String, bool, String)> {
        self.sim.lock().unwrap().bus.goals.iter().map(|(g, _, done)| (g.key.clone(), *done, g.text.clone())).collect()
    }

    /// Specimens in the exchange library, by index (`set("specimen", i)` swaps through the airlock).
    fn scenes(&self) -> Vec<String> {
        self.library.iter().map(|s| s.name.clone()).collect()
    }

    /// Reload the library after `add_sample` (the microscope rescans its samples too).
    fn rescan(&mut self) {
        self.library = tem::library(self.seed, &self.samples).0;
        let sim = self.sim.get_mut().unwrap();
        let r = tem::ctl(&sim.bus, "specimen.rescan");
        sim.input("specimen.rescan", r + 1.0);
    }

    /// Ground truth: nanotubes of specimen `specimen` (default: the one loaded) whose extent meets the
    /// specimen-plane rectangle (m). Each: id, ends a and b (m), walls [(n, m), ...] outermost first, outer and
    /// inner diameter (m), bundle id (0: single), the whole tube it is a segment of (`strand`) and its length (m).
    #[pyo3(signature = (x0, y0, x1, y1, specimen = None))]
    fn tubes<'py>(&self, py: Python<'py>, x0: f64, y0: f64, x1: f64, y1: f64, specimen: Option<usize>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let i = specimen.unwrap_or(tem::ctl(&self.sim.lock().unwrap().bus, "specimen").max(0.0) as usize);
        let scene = self.library.get(i).ok_or_else(|| err(format!("no specimen {i}")))?;
        scene.tubes_in([x0, y0], [x1, y1]).iter().map(|t| {
            let d = PyDict::new(py);
            d.set_item("id", t.id)?;
            d.set_item("a", t.a.to_vec())?;
            d.set_item("b", t.b.to_vec())?;
            d.set_item("walls", t.walls.clone())?;
            d.set_item("outer", t.outer())?;
            d.set_item("inner", t.inner())?;
            d.set_item("bundle", t.bundle)?;
            d.set_item("strand", t.strand)?;
            d.set_item("length", t.length)?;
            Ok(d)
        }).collect()
    }
}

/// Add a sample (sample-file TOML text) to the library; returns its name. Call before `Sim(...)`, or `rescan()`.
#[pyfunction]
fn add_sample(toml: &str) -> PyResult<String> {
    tem::add_sample(toml).map_err(err)
}

/// Knock-on displacement cross section (m^2), and its outward (sputtering) part. Default: carbon in an sp2
/// sheet (`cos` beam . outward normal, `delta` the beam's in-plane azimuth from the nearest bond, rad 0..pi/3,
/// which faces are free, threshold shift in eV). With `es`: element `z` behind that surface barrier (eV),
/// vibrating as a Debye solid (`debye` K) at `temperature` K; `excited`: (barrier eV, probability at 80 kV).
#[pyfunction]
#[pyo3(signature = (kv, cos = 1.0, delta = 0.5, out_free = true, in_free = true, shift = 0.0, z = 6, es = None, debye = 400.0, temperature = 293.0, excited = None))]
#[allow(clippy::too_many_arguments)]
fn knock_on(kv: f64, cos: f64, delta: f64, out_free: bool, in_free: bool, shift: f64, z: u8, es: Option<f64>, debye: f64, temperature: f64, excited: Option<(f64, f64)>) -> (f64, f64) {
    use tem_specimen::knockon::*;
    let sp = es.map_or(Species::SP2, |es| Species { excited: excited.map(|x| [x.0, x.1]), ..Species::surface(z, es, debye, temperature) });
    table(kv, sp).sigma(Site { cos, delta, out_free, in_free, shift })
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Sim>()?;
    m.add_function(wrap_pyfunction!(add_sample, m)?)?;
    m.add_function(wrap_pyfunction!(knock_on, m)?)?;
    m.add("CONSOLE", tem::CONSOLE.to_vec())?;
    // Every control: (unit, default, meaning).
    let controls: BTreeMap<&str, (&str, f64, &str)> = tem::controls::CONTROLS.iter().map(|&k| {
        let (unit, doc) = tem::controls::describe(k).unwrap_or(("", ""));
        (k, (unit, tem::DEFAULTS.iter().find(|d| d.0 == k).map_or(0.0, |d| d.1), doc))
    }).collect();
    m.add("CONTROLS", controls)?;
    m.add("FAULTS", tem::controls::FAULTS.to_vec())?;
    Ok(())
}
