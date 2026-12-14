fn blur(a: &[f32], n: usize) -> Vec<f32> {
    let r = 6i64;
    (0..n * n).map(|i| { let (x, y) = ((i % n) as i64, (i / n) as i64); let mut s = 0.0; let mut c = 0.0;
        for dy in (-r..=r).step_by(3) { for dx in (-r..=r).step_by(3) { let (u, v) = (x + dx, y + dy); if u >= 0 && v >= 0 && u < n as i64 && v < n as i64 { s += a[v as usize * n + u as usize]; c += 1.0; } } } s / c }).collect()
}
fn shift(a: &[f32], b: &[f32]) -> (i64, i64) {
    let n = (a.len() as f64).sqrt() as usize;
    let (a, b) = (blur(a, n), blur(b, n));
    let mut best = (f64::MAX, 0i64, 0i64);
    for dy in (-240..=240i64).step_by(2) { for dx in (-240..=240i64).step_by(2) {
        let (mut e, mut c) = (0.0, 0);
        for y in (0..n).step_by(6) { for x in (0..n).step_by(6) {
            let (x2, y2) = (x as i64 - dx, y as i64 - dy);
            if x2 < 0 || y2 < 0 || x2 >= n as i64 || y2 >= n as i64 { continue; }
            e += (a[y2 as usize * n + x2 as usize] as f64 - b[y * n + x] as f64).powi(2); c += 1;
        }}
        if c > 400 && e / (c as f64) < best.0 { best = (e / c as f64, dx, dy); }
    }}
    (best.1, best.2)
}
/// The basic thing: move the stage and the specimen moves, at once (the stale view slides while the new one bakes)
/// and then exactly (the rebaked view is the view of a microscope that started there). Talos, Au particle at HRTEM
/// magnification, the Talos's 2 nm play (a console has none unless the scenario asks).
#[test]
fn the_specimen_follows_the_stage_at_once() {
    let live = |play: bool, x: f64| {
        let mut s = twin_core::Scenario::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenarios/03-au-hrtem.toml")).unwrap();
        s.extra.insert("instrument".into(), "talos-f200x".into());
        s.extra.insert("n".into(), 256i64.into());
        s.extra.insert("backlash".into(), if play { 2e-9 } else { 0.0 }.into());
        let mut sim = tem::sim_live(&s).unwrap();
        // Focus near the particles' exit plane (focus is measured from the specimen's z = 0 plane, the particles
        // lie 10-26 nm below), the cold trap in: what changes is where the specimen is.
        for (k, v) in [("exposure", 0.5), ("obj.focus", 25e-9), ("cold_trap", 1.0), ("stage.x", x)] {
            sim.input(k, v);
        }
        sim
    };
    let img = |sim: &twin_core::Sim| sim.bus.screens.get("screen").map(|i| i.px.clone()).unwrap_or_default();
    // A single noisy frame can mislead the match: the most common shift over five frames, six steps apart.
    let settled = |sim: &mut twin_core::Sim, a: &dyn Fn() -> Vec<f32>| {
        let mut v: Vec<(i64, i64)> = (0..5).map(|_| { for _ in 0..6 { sim.step(1.0 / 30.0); } shift(&a(), &img(sim)) }).collect();
        v.sort();
        *v.iter().max_by_key(|x| v.iter().filter(|y| y == x).count()).unwrap()
    };
    // Baked and refined (live: a quick bake, oversampled behind it), with the bake in flight given a few seconds.
    let rest = |sim: &mut twin_core::Sim| for _ in 0..2 {
        for _ in 0..60 { sim.step(1.0 / 30.0); }
        for _ in 0..150 {
            if sim.bus.obs.get("obs.baking") != Some(&1.0) { break; }
            sim.step(1.0 / 30.0);
            std::thread::sleep(std::time::Duration::from_millis(30));
        }
    };
    let mut sim = live(true, 0.0);
    for _ in 0..30 { sim.step(1.0 / 30.0); }
    rest(&mut sim);
    let a = img(&sim);
    sim.input("stage.x", 5e-9);
    // 5 nm commanded, 1 nm of it play: 4 nm = 143 px at 0.028 nm/px, the window moves +x so the image moves -x.
    let px = -4e-9 / sim.bus.obs["obs.dx"];
    let (sx, sy) = settled(&mut sim, &|| a.clone());
    assert!((sx as f64 - px).abs() < 6.0 && sy.abs() < 6, "right after the move the view slid by {sx}, {sy}, not {px:.0}, 0");
    rest(&mut sim);
    let mut there = live(false, 4e-9);
    for _ in 0..30 { there.step(1.0 / 30.0); }
    rest(&mut there);
    let (sx, sy) = settled(&mut sim, &|| img(&there));
    assert!(sx.abs() < 6 && sy.abs() < 6, "the rebaked view is {sx}, {sy} from the view of a microscope that started there");
}
