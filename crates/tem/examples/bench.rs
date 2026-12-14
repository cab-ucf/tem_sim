//! Per-step cost under typical interaction: `cargo run --release -p tem --example bench -- <scenario.toml> [--live | --realtime]`
//! (`--realtime`: as the browser runs it, 256 pixels on one thread: `RAYON_NUM_THREADS=1`). Mean and worst step of
//! ten changes of each control and the half second of rest after them.
use std::time::Instant;
fn main() {
    let p = std::env::args().nth(1).expect("scenario");
    let mut s = twin_core::Scenario::load(&p).unwrap();
    let (live, realtime) = (std::env::args().any(|a| a == "--live"), std::env::args().any(|a| a == "--realtime"));
    if realtime {
        s.extra.extend([("realtime".into(), true.into()), ("n".into(), 256.into())]);
    }
    let mut sim = if live { tem::sim_live(&s) } else { tem::sim_from(&s) }.unwrap();
    let dt = 0.05;
    (0..20).for_each(|_| sim.step(dt));
    for (what, key, step) in [("idle", "", 0.0), ("focus", "obj.focus", 2e-9), ("pan", "stage.x", 2e-9), ("intensity", "c2", 0.05), ("cond ap", "cond_ap.r", -5e-6), ("beam tilt", "beam.tilt_x", 1e-4), ("mag", "mag", 0.0)] {
        let (mut sum, mut worst) = (0.0, 0f64);
        for i in 0..20 {
            if !key.is_empty() && i < 10 {
                let v = if key == "mag" { tem::ctl(&sim.bus, key) * 1.1 } else { tem::ctl(&sim.bus, key) + step };
                sim.input(key, v);
            }
            let t0 = Instant::now();
            sim.step(dt);
            let t = t0.elapsed().as_secs_f64() * 1e3;
            (sum, worst) = (sum + t, worst.max(t));
        }
        println!("{what:10} {:6.1} ms/step, worst {worst:6.1}", sum / 20.0);
    }
}
