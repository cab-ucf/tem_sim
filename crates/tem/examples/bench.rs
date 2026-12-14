//! Per-step cost under typical interaction: `cargo run --release -p tem --example bench -- <scenario.toml>`
use std::time::Instant;
fn main() {
    let p = std::env::args().nth(1).expect("scenario");
    let s = twin_core::Scenario::load(&p).unwrap();
    let live = std::env::args().any(|a| a == "--live");
    let mut sim = if live { tem::sim_live(&s) } else { tem::sim_from(&s) }.unwrap();
    sim.step(1.0 / 30.0);
    for (what, key, step) in [("idle", "", 0.0), ("focus", "obj.focus", 2e-9), ("pan", "stage.x", 0.3e-9), ("beam tilt", "beam.tilt_x", 1e-4), ("mag", "mag", 0.0)] {
        let t0 = Instant::now();
        for _ in 0..10 {
            if !key.is_empty() {
                let v = if key == "mag" { tem::ctl(&sim.bus, key) * 1.1 } else { tem::ctl(&sim.bus, key) + step };
                sim.input(key, v);
            }
            sim.step(1.0 / 30.0);
        }
        println!("{what:10} {:7.1} ms/step{}", t0.elapsed().as_secs_f64() * 100.0, if live { " (live)" } else { "" });
    }
}
