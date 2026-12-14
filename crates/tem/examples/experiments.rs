//! Experiments from the literature, end to end through the engine, in both of its modes: physics-accurate
//! (`sim_from`'s: every view baked at full sampling before it is shown) and interactive (`sim_live`'s: quick
//! previews, bakes in the background behind what is on screen), the interactive one read once it has caught up
//! and, for damage, also at once (what the console shows before the background bake lands).
//! `cargo run --release -p tem --example experiments` writes validation/experiments.md.
use std::{fmt::Write as _, sync::Arc, thread::sleep, time::Duration};
use tem::*;
use tem_specimen::{Material, Part, Scene, Shape, cubic, sample};
use twin_core::Sim;

fn microscope(scene: Scene, scope: Scope, n: usize, ctl: &[(&str, f64)], live: bool) -> Sim {
    let mut t = Tem::new(Scope { wander: 0.0, backlash: 0.0, ..scope }, vec![Arc::new(scene)], 0, n, 7);
    (t.async_bake, t.interactive) = (live, live);
    let mut s = Sim::new(0.5).add(t);
    s.bus.controls.extend(DEFAULTS.iter().map(|&(k, v)| (k.to_string(), v)));
    s.bus.controls.extend(ctl.iter().map(|&(k, v)| (k.to_string(), v)));
    rest(&mut s);
    s
}

/// Two seconds without touching anything, and what is still baking (interactive) in.
fn rest(s: &mut Sim) {
    for _ in 0..40 {
        s.step(0.05);
    }
    while s.bus.obs.get("obs.baking") == Some(&1.0) || s.bus.obs.get("obs.render_pending") == Some(&1.0) {
        sleep(Duration::from_millis(20));
        s.step(0.05);
    }
}

fn o(s: &Sim, k: &str) -> f64 {
    s.bus.obs[k]
}

/// Atoms in view: the ground truth's projected density.
fn atoms(s: &Sim) -> f64 {
    let dx = o(s, "obs.dx");
    s.bus.screens["truth"].px.iter().map(|&v| v as f64).sum::<f64>() * dx * dx
}

/// Fraction of the view's (removable) atoms lost to `dose` (e/m^2) and the dose it took: (at once, caught up).
fn lose(s: &mut Sim, dose: f64, removable: f64) -> ([f64; 2], f64) {
    let (n0, d0) = (atoms(s), o(s, "obs.dose_here"));
    s.step(dose / o(s, "obs.dose_rate"));
    let now = (n0 - atoms(s)) / (removable * n0);
    rest(s);
    ([now, (n0 - atoms(s)) / (removable * n0)], o(s, "obs.dose_here") - d0)
}

/// Holes nucleated between two ground-truth density maps: clusters of atoms newly gone (an atom is spread over a
/// pixel rms, ~0.16 of it in its brightest pixel; within 0.3 nm, one cluster) that touch nothing gone before. `gone`
/// collects what has gone.
fn nucleated(gone: &mut [bool], before: &[f32], after: &[f32], n: usize, dx: f64) -> f64 {
    let new: Vec<bool> = before.iter().zip(after).map(|(a, b)| ((a - b) as f64) * dx * dx > 0.05).collect();
    let r = (0.3e-9 / dx).ceil() as i64;
    let near = |j: usize| { let (x, y) = ((j % n) as i64, (j / n) as i64); (-r..=r).flat_map(move |a| (-r..=r).map(move |b| (x + a, y + b))).filter(|&(u, v)| (0..n as i64).contains(&u) && (0..n as i64).contains(&v)).map(|(u, v)| v as usize * n + u as usize) };
    let (mut seen, mut count) = (vec![false; n * n], 0.0);
    for i in 0..n * n {
        if !new[i] || seen[i] {
            continue;
        }
        let (mut stack, mut old) = (vec![i], false);
        seen[i] = true;
        while let Some(j) = stack.pop() {
            for k in near(j) {
                old |= gone[k];
                if new[k] && !seen[k] {
                    seen[k] = true;
                    stack.push(k);
                }
            }
        }
        count += if old { 0.0 } else { 1.0 };
    }
    gone.iter_mut().zip(&new).for_each(|(g, &x)| *g |= x);
    count
}

/// A sample file's layer of interest alone (its support's own damage would count too).
fn layer(src: &str, keep: impl Fn(&Part) -> bool) -> Scene {
    let mut s = sample::parse_seeded(src, 5).unwrap();
    s.parts.retain(keep);
    s
}

const B: f64 = 1e-28;

fn main() {
    let mut md = String::from("# Experiments from the literature\n\nEnd to end through the engine (`cargo run --release -p tem --example experiments`), in both modes: accurate (deterministic) and interactive (background bakes), the interactive one read once caught up; for damage also at once, before its bake lands.\n\n");
    let row = |md: &mut String, what: &str, lit: &str, acc: &str, int: &str, ok: bool| {
        let _ = writeln!(md, "| {what} | {lit} | {acc} | {int} | {} |", if ok { "yes" } else { "**no**" });
        eprintln!("{what}: lit {lit} | accurate {acc} | interactive {int} | {}", if ok { "match" } else { "MISS" });
    };
    md.push_str("| Experiment | Literature | Accurate | Interactive | Match |\n|---|---|---|---|---|\n");

    // 1. Graphene knock-on (Meyer et al. 2012; Susi et al. 2016); Dyck, Jesse, Kalinin et al.: vacancies at 100 kV,
    //    none at 60 kV. As measured: vacancies nucleated in pristine lattice per atom and dose (a vacancy's neighbours
    //    then go far more easily and holes grow, which counting atoms lost would mix in). At 60 and 80 kV, 1e29 e/m^2.
    let graphene = layer(include_str!("../../../samples/graphene.toml"), |p| p.mat.lattice.is_some());
    for (kv, dose, lit, lo, hi) in [(60e3, 1e29, "none (Dyck et al. 2018)", 0.0, 1e-4), (80e3, 1e29, "none (Meyer et al. 2012)", 0.0, 1e-3), (90e3, 3e28, "11 (+10/-5) mb (Susi et al. 2016)", 6e-3, 20e-3 * 1.5), (100e3, 1e27, "328 (+119/-87) mb (Susi et al. 2016)", 0.241 / 1.5, 0.447 * 1.5)] {
        let sig: Vec<(f64, f64)> = [false, true].map(|live| {
            let mut s = microscope(graphene.clone(), Scope::lab6_200kv(), 256, &[("ht", kv), ("mag", 2e5)], live);
            let (n0, dx) = (atoms(&s), o(&s, "obs.dx"));
            let (mut prev, mut gone, mut events, mut at_once, mut exposed) = (s.bus.screens["truth"].px.clone(), vec![false; 256 * 256], 0.0, 0.0, 0.0);
            // The dose in 25 % steps (the engine's damage epochs), a new hole being one that touches none before,
            // per atom still there and while the lattice is nearly whole (holes grow: their edges go easily).
            let mut d = 1e25;
            while d < dose && atoms(&s) > 0.99 * n0 {
                let (n, d1) = (atoms(&s), o(&s, "obs.dose_here"));
                s.step(d * 0.25 / o(&s, "obs.dose_rate"));
                at_once += nucleated(&mut gone.clone(), &prev, &s.bus.screens["truth"].px, 256, dx);
                rest(&mut s);
                let now = s.bus.screens["truth"].px.clone();
                events += nucleated(&mut gone, &prev, &now, 256, dx);
                exposed += n * (o(&s, "obs.dose_here") - d1);
                prev = now;
                d *= 1.25;
            }
            (at_once / exposed / B, events / exposed / B)
        }).to_vec();
        let ok = sig.iter().all(|&(_, x)| (lo..=hi).contains(&x));
        row(&mut md, &format!("graphene knock-on, {} kV (b)", kv / 1e3), lit, &format!("{:.3}", sig[0].1), &format!("{:.3} (at once {:.3})", sig[1].1, sig[1].0), ok);
    }

    // 2. MoS2: S sputtering per S atom (Speckmann et al. 2023: nearly constant 55-80 kV, rising above 80 kV, from an
    //    electronic-excitation channel on top of knock-on).
    let mos2 = layer(include_str!("../../../samples/mos2.toml"), |p| p.mat.lattice.is_some());
    let per_s = |kv: f64, live: bool| {
        let mut s = microscope(mos2.clone(), Scope::lab6_200kv(), 128, &[("ht", kv), ("mag", 2e5)], live);
        let ([_, f], d) = lose(&mut s, 2e26, 2.0 / 3.0);
        -(1.0 - f).ln() / d / B
    };
    for live in [false, true] {
        let s: Vec<f64> = [60e3, 70e3, 80e3, 90e3].iter().map(|&kv| per_s(kv, live)).collect();
        let ok = s[0] > 0.0 && (s[2] / s[0] - 1.0).abs() < 0.5 && s[3] > 1.3 * s[2];
        let txt = format!("{:.2} / {:.2} / {:.2} / {:.2}", s[0], s[1], s[2], s[3]);
        if live {
            row(&mut md, "MoS2 S sputtering 60/70/80/90 kV (b), interactive", "flat 55-80 kV, rising above (Speckmann et al. 2023)", "", &txt, ok);
        } else {
            row(&mut md, "MoS2 S sputtering 60/70/80/90 kV (b), accurate", "flat 55-80 kV, rising above (Speckmann et al. 2023)", &txt, "", ok);
        }
    }

    // 3. A single-walled nanotube (Smith & Luzzi 2001): its beam-facing walls go from 86 kV; 1e28 e/m^2.
    let tubes = sample::parse_seeded(include_str!("../../../samples/cnt-mix.toml"), 5).unwrap();
    let tube = tubes.tubes_in([-4e-6; 2], [4e-6; 2]).into_iter().find(|t| t.walls.len() == 1 && t.bundle == 0 && (t.b[0] - t.a[0]).hypot(t.b[1] - t.a[1]) > 400e-9).expect("an isolated SWCNT");
    let mid = [0, 1].map(|d| (tube.a[d] + tube.b[d]) / 2.0);
    let mut only = tubes.clone();
    only.parts.retain(|p| p.mat.tube.is_some());
    let lost: Vec<[f64; 2]> = [80e3, 90e3, 100e3, 140e3].iter().map(|&kv| [false, true].map(|live| {
        let mut s = microscope(only.clone(), Scope::lab6_200kv(), 128, &[("ht", kv), ("mag", 1e6), ("stage.x", mid[0]), ("stage.y", mid[1])], live);
        lose(&mut s, 1e28, 1.0).0[1]
    })).collect();
    let ok = lost[0].iter().all(|&x| x < 2e-3) && lost[1].iter().all(|&x| x > 2e-3);
    let txt = |m: usize| lost.iter().map(|l| format!("{:.3}", l[m])).collect::<Vec<_>>().join(" / ");
    row(&mut md, "SWCNT atoms lost at 80/90/100/140 kV, 1e28 e/m2", "onset between 80 and 90 kV (86 kV, Smith & Luzzi 2001)", &txt(0), &txt(1), ok);

    // 4. HAADF Z contrast of single atoms (Krivanek et al. 2010, Nature 464, 571: I ~ Z^1.64 for B, C, N, O at 60 kV,
    //    58-200 mrad, corrected probe; a power the authors note their deconvolution influences, against "about
    //    Z^1.7" for Rutherford scattering). Here 70-200 mrad, Cs 0, 30 mrad probe from a field emitter; the
    //    incoherent model and multislice (PRISM, frozen phonons).
    let zs = [5u8, 6, 7, 8];
    // One atom per part: a 1 nm lattice point boxed in (the lattice turns with its frame; a square grid stays put).
    let single = Scene { parts: zs.iter().enumerate().map(|(i, &z)| {
        let c = [(i % 2) as f64 * 1e-9, (i / 2) as f64 * 1e-9];
        Part { shape: Shape::Box([c[0] - 0.3e-9, c[1] - 0.3e-9, -0.05e-9], [c[0] + 0.3e-9, c[1] + 0.3e-9, 0.05e-9]), mat: Material::crystal(cubic(1e-9), vec![(z, [0.0; 3])]) }
    }).collect(), ..Default::default() };
    let exponent = |live: bool, ms: f64| {
        let mut s = microscope(single.clone(), Scope { cs: 0.0, ..Scope::talos_f200x() }, 128, &[("ht", 60e3), ("stem", 1.0), ("stem.det", 0.0), ("stem.ms", ms), ("cond_ap.r", 30e-6), ("mag", 7e5), ("stage.x", 0.5e-9), ("stage.y", 0.5e-9), ("exposure", 20.0)], live);
        for _ in 0..3 {
            s.step(20.0);
        }
        rest(&mut s);
        let (p, n, dx) = (&s.bus.screens["ideal"].px, 128usize, o(&s, "obs.dx"));
        let bg = { let mut c: Vec<f32> = (0..n * n).filter(|i| (i % n < 8 || i % n > n - 8) && (i / n < 8 || i / n > n - 8)).map(|i| p[i]).collect(); c.sort_by(f32::total_cmp); c[c.len() / 2] as f64 };
        let at = |x: f64, y: f64| {
            let (u, v) = (((x - 0.5e-9) / dx + n as f64 / 2.0) as i64, ((y - 0.5e-9) / dx + n as f64 / 2.0) as i64);
            (-3..=3i64).flat_map(|a| (-3..=3i64).map(move |b| (a, b))).map(|(a, b)| p[((v + b) as usize) * n + (u + a) as usize] as f64).sum::<f64>() / 49.0 - bg
        };
        let pts: Vec<(f64, f64)> = zs.iter().enumerate().map(|(i, &z)| ((z as f64).ln(), at((i % 2) as f64 * 1e-9, (i / 2) as f64 * 1e-9).max(1e-9).ln())).collect();
        let (mx, my) = (pts.iter().map(|p| p.0).sum::<f64>() / 4.0, pts.iter().map(|p| p.1).sum::<f64>() / 4.0);
        pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>() / pts.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>()
    };
    for (ms, how) in [(0.0, "incoherent"), (1.0, "multislice")] {
        let (a, i) = (exponent(false, ms), exponent(true, ms));
        row(&mut md, &format!("HAADF Z exponent, single B, C, N, O, 60 kV ({how})"), "1.64 (Krivanek et al. 2010)", &format!("{a:.2}"), &format!("{i:.2}"), (a - 1.64).abs() < 0.15 && (i - 1.64).abs() < 0.15);
    }

    // 5. The modes' images, against the accurate one: the interactive one settled, and what it shows at the end of a
    //    knob drag (10 steps, 20 per second), as rms difference over the accurate image's contrast (the detector's
    //    expected counts, before its noise).
    md.push_str("\n| Image, knob dragged | Interactive settled | Interactive at the drag's end |\n|---|---|---|\n");
    let pt = sample::parse_seeded(include_str!("../../../samples/pt-on-carbon.toml"), 5).unwrap();
    let film = layer(include_str!("../../../samples/pt-on-carbon.toml"), |p| p.mat.lattice.is_none());
    let contrast = |a: &[f32], b: &[f32]| {
        let m = b.iter().map(|&v| v as f64).sum::<f64>() / b.len() as f64;
        (a.iter().zip(b).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>() / b.iter().map(|&b| (b as f64 - m).powi(2)).sum::<f64>()).sqrt()
    };
    for (what, scene, ctl, (key, a, z)) in [
        ("HRTEM, Pt particle on a-C, 200 kV, 800 kx: focus -160 to -60 nm (Scherzer)", &pt, vec![("mag", 8e5)], ("obj.focus", -160e-9, -60e-9)),
        ("HRTEM, the same at Scherzer: magnification 400 to 800 kx", &pt, vec![("obj.focus", -60e-9)], ("mag", 4e5, 8e5)),
        ("Thon rings, 5 nm a-C, 200 kV, 200 kx: focus -600 to -500 nm", &film, vec![("mag", 2e5)], ("obj.focus", -600e-9, -500e-9)),
        ("SAED, Pt particles on a-C, 200 kV: specimen tilt 0 to 20 mrad", &pt, vec![("mode", 1.0), ("mag", 2e5)], ("stage.a", 0.0, 20e-3)),
    ] {
        let ideal = |live: bool, settle: bool| {
            let ctl: Vec<(&str, f64)> = ctl.iter().copied().chain([("screen.up", 1.0), (key, a)]).collect();
            let mut s = microscope(scene.clone(), Scope::lab6_200kv(), 256, &ctl, live);
            for k in 1..=10 {
                s.bus.controls.insert(key.into(), a + (z - a) * k as f64 / 10.0);
                s.step(0.05);
            }
            if settle {
                rest(&mut s);
            }
            s.bus.screens["ideal"].px.clone()
        };
        let acc = ideal(false, true);
        let (settled, preview) = (contrast(&ideal(true, true), &acc), contrast(&ideal(true, false), &acc));
        let _ = writeln!(md, "| {what} | {settled:.3} | {preview:.3} |");
        eprintln!("{what}: interactive settled {settled:.3}, at the drag's end {preview:.3} of the accurate image's contrast");
    }

    md.push_str("
## Notes

- Graphene: holes nucleated in intact lattice (atoms newly gone, touching none gone before), per atom still there and per dose, until 1 % of the atoms are gone, as vacancy creation in pristine areas was counted. Holes then grow (their edge atoms go far more easily): at 90 kV, 1e28 e/m^2 empties the 26 nm field.
- HAADF: elastic scattering alone gives Z^2.03-2.09 for B-O at these angles (Lobato and Cromer-Mann factors agree); the atoms' electrons add 18-30 % and bring it to ~1.85. Krivanek et al. measured 1.64 after deconvolving probe tails with a negative skirt, a power they note the deconvolution influences, and quote about Z^1.7 for Rutherford scattering.
- Interactive, at once: what the console shows before the background bake for the new dose lands (damage appears with it, about a second later).
- Magnification: the accurate mode serves a view from a bake up to 4/3 coarser than it wants, so after this drag it keeps the bake made at 760 kx; the interactive one rebakes once the knob rests. Against an 800 kx view set directly, the accurate image is 0.008 off and the interactive one 0.000.

Sources: Meyer et al., PRL 108, 196102 (2012); Susi et al., Nat. Commun. 7, 13040 (2016); Dyck et al., Nano Res. 11, 6217 (2018); Speckmann et al., arXiv:2302.10529 (2023); Smith & Luzzi, J. Appl. Phys. 90, 3509 (2001); Krivanek et al., Nature 464, 571 (2010).
");
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation/experiments.md");
    std::fs::write(path, md).unwrap();
    eprintln!("wrote {path}");
}
