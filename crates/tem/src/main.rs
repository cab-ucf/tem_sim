//! Headless runner: `tem <scenario.toml> <outdir> [replay.tsv | -]`; `SEED=n` overrides the scenario's seed.
//! Writes <outdir>/log.tsv (every applied event), frame PGMs, observables TSV on stdout, goal results on stderr.
//! `-`: an agent drives the run. Each frame line carries only the console's readouts (the PGMs are written
//! first); the agent answers with one line of `key value` pairs (empty: no change) and ends
//! the run with EOF. Unknown keys, values and faults are reported on stderr.
//! Score on stderr: each goal's time to PASS and final value, then peak specimen dose and run time.
use std::{fs, io::BufRead, path::Path};
use twin_core::{Scenario, read_log};

fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let [_, scn, out, rest @ ..] = a.as_slice() else { return Err("usage: tem <scenario.toml> <outdir> [replay.tsv | -]".into()) };
    let mut s = Scenario::load(scn)?;
    s.seed = std::env::var("SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(s.seed);
    let agent = rest.first().is_some_and(|r| r == "-");
    if let Some(r) = rest.first().filter(|_| !agent) {
        (s.event, s.spread) = (read_log(&fs::read_to_string(r).map_err(|e| e.to_string())?), Default::default());
    }
    let out = Path::new(out);
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let (steps, every, dt): (usize, usize, f64) = (s.get("steps", 10), s.get("every", 1), s.get("dt", 0.1));
    let mut sim = tem::sim_from(&s)?.log_to(fs::File::create(out.join("log.tsv")).map_err(|e| e.to_string())?);
    let (mut input, mut passed) = (std::io::stdin().lock().lines(), vec![f64::NAN; sim.bus.goals.len()]);
    for i in 1..=steps {
        sim.step(dt);
        passed.iter_mut().zip(&sim.bus.goals).filter(|(p, g)| g.2 && p.is_nan()).for_each(|(p, _)| *p = sim.t);
        if i % every == 0 {
            let log = tem::ctl(&sim.bus, "mode") != 0.0;
            let up = tem::ctl(&sim.bus, "screen.up") != 0.0;
            for (name, img) in sim.bus.screens.iter().filter(|(k, _)| *k != if up { "phosphor" } else { "screen" }) {
                tem::write_pgm(&out.join(format!("{name}_{i:05}.pgm")), img, log || name == "fft").map_err(|e| e.to_string())?;
            }
            let obs: Vec<_> = sim.bus.obs.iter().filter(|(k, _)| !agent || tem::CONSOLE.contains(&k.as_str())).collect();
            if i == every {
                println!("step\tt\t{}", obs.iter().map(|o| o.0.as_str()).collect::<Vec<_>>().join("\t"));
            }
            println!("{i}\t{:.3}\t{}", sim.t, obs.iter().map(|o| format!("{:.4e}", o.1)).collect::<Vec<_>>().join("\t"));
            if agent {
                let Some(Ok(l)) = input.next() else { break };
                for p in l.split_whitespace().collect::<Vec<_>>().chunks(2) {
                    match (tem::controls::check(p[0]), p.get(1).and_then(|v| v.parse().ok())) {
                        (Ok(k), Some(v)) if !k.starts_with("fault.") => sim.input(k, v),
                        (Err(e), _) => eprintln!("{e}"),
                        _ => eprintln!("ignored: {}", p.join(" ")),
                    }
                }
            }
        }
    }
    let b = &sim.bus;
    for ((g, _, done), t) in b.goals.iter().zip(&passed) {
        let v = b.obs.get(&g.key).or(b.controls.get(&g.key)).or(b.state.get(&g.key)).copied().unwrap_or(0.0);
        eprintln!("{}\t{t:.2}\t{} {v:.4e}\t{}", if *done { "PASS" } else { "open" }, g.key, g.text);
    }
    eprintln!("dose\t{:.2} e/A^2\ttime\t{:.2} s", b.obs.get("obs.dose_max").unwrap_or(&0.0) * 1e-20, sim.t);
    Ok(())
}
