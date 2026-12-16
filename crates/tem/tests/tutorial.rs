//! The tutorial, as the browser runs it, can be finished with the console's own detents.
use tem::{ctl, step_live};

#[test]
fn the_tutorial_completes_step_by_step() {
    let mut s = twin_core::Scenario::load(concat!(env!("CARGO_MANIFEST_DIR"), "/../../scenarios/00-tutorial.toml")).unwrap();
    s.extra.extend([("realtime".into(), true.into()), ("n".into(), 64.into())]);
    let mut sim = tem::sim_from(&s).unwrap();
    let rest = |sim: &mut twin_core::Sim, n: usize| (0..n).for_each(|_| step_live(sim, 0.1));
    // Control, detent (mag: a ratio), detents, goals done once it rests.
    let moves = [
        ("specimen", 1.0, 1, 1),
        ("gun.heat", 0.01, 25, 3),
        ("cond_ap.x", -2e-6, 15, 5),
        ("screen.up", 1.0, 1, 6),
        ("mag", 1.1, 17, 7),
        ("ht.wobble", 3.0, 1, 7),
        ("stage.z", 1e-7, 15, 8),
        ("mag", 1.1, 23, 9),
        ("obj.stig_x", -2e-9, 40, 10),
        ("obj.focus", -5e-9, 10, 11),
        ("obj.ap", 0.0025, 1, 12),
        ("mode", 1.0, 1, 13),
        ("obj.ap", -0.0025, 1, 14),
        ("saed.r", 1e-7, 1, 15),
    ];
    for (k, step, n, done) in moves {
        for _ in 0..n {
            let v = ctl(&sim.bus, k);
            sim.input(k, if k == "mag" { v * step } else { v + step });
            rest(&mut sim, 1);
        }
        rest(&mut sim, if k == "specimen" { 100 } else { 30 });
        assert_eq!(sim.bus.goals.iter().filter(|g| g.2).count(), done, "after {k}");
        // The tilt wobbler swings the image off eucentric height; real time still draws every frame.
        assert_eq!(sim.bus.obs["obs.render_pending"], 0.0, "after {k}");
    }
}
