//! Every console control changes the experiment. For each knob and each control it drives (its own, the pair
//! axis, the diffraction-mode and STEM-mode alternates) one console action is applied with the console's own
//! semantics, in the context where the control is used, and the camera, phosphor or FFT image must change.
use crate::model::Model;
use std::sync::Arc;
use tem::*;
use twin_core::*;

/// Images the operator sees, after `t` seconds.
fn look(scene: &tem_specimen::Scene, ctl: &[(String, f64)], t: f64) -> (Vec<f32>, Vec<f32>, Vec<f32>, Bus) {
    let mut s = Sim::new(0.5).add(Tem::new(Scope::lab6_200kv(), vec![Arc::new(scene.clone())], 0, 64, 7));
    s.bus.controls.extend(ctl.iter().cloned());
    let step = 0.25;
    for _ in 0..(t / step).round() as usize {
        s.step(step);
    }
    let px = |k: &str| s.bus.screens.get(k).map_or(vec![], |p| p.px.clone());
    (px("screen"), px("phosphor"), px("fft"), s.bus.clone())
}

fn differs(a: &[f32], b: &[f32]) -> bool {
    if a.len() != b.len() {
        return true;
    }
    let s = a.iter().map(|x| x.abs() as f64).sum::<f64>().max(1e-9);
    a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / s > 1e-4
}

/// `k` console detents on control `c` of knob `d` (or one press), as tem-view does it.
fn act(d: &crate::model::KnobDef, c: &str, v: f64, dx: f64, k: f64) -> f64 {
    let (step, mul, px) = if c == d.stem && d.stem_step > 0.0 { (d.stem_step, false, false) } else if (c == d.alt || c == d.alt_pair) && d.alt_step > 0.0 { (d.alt_step, false, false) } else { (d.step, d.mul, d.px) };
    let vs = &d.values;
    if !vs.is_empty() {
        let i = (0..vs.len()).min_by(|&a, &b| (vs[a] - v).abs().total_cmp(&(vs[b] - v).abs())).unwrap();
        // Toggles cycle; turning knobs with stops step (3 detents where there is room).
        return vs[if d.toggle { (i + 1) % vs.len() } else if i + 1 < vs.len() { i + 1 } else { i - 1 }];
    }
    if d.toggle {
        return if v == 0.0 { d.step } else { 0.0 };
    }
    if mul {
        v * step.powf(k)
    } else if px {
        v + k * step * dx
    } else {
        v + k * step
    }
}

#[test]
fn every_control_changes_the_experiment_in_every_mode() {
    let m = Model::named("jeol-2100", None, None).unwrap();
    let au = presets::au_np(1);
    let mut contaminating = presets::carbon_film(10e-9);
    contaminating.contam = 1e-28;
    let mut checked = 0;
    let mut inert_seen = vec![];
    let mut failures: Vec<String> = vec![];
    for md in tem::controls::Mode::ALL {
        let (fm, fs) = md.flags();
        let (flags, mode) = ([fm, fs], format!("{md:?}"));
        let (diff, stem) = (fm != 0.0, fs != 0.0);
        for k in &m.knobs {
            let d = &k.def;
            // What the console drives in this mode (main axis and pair axis).
            for c in [crate::model::control_for(d, false, diff, stem), crate::model::control_for(d, true, diff, stem)].into_iter().filter(|c| !c.is_empty()) {
                // The mode switches themselves.
                if ["mode", "stem"].contains(&c) {
                    continue;
                }
                let mut base: Vec<(String, f64)> = vec![("mode".into(), flags[0]), ("stem".into(), flags[1]), ("mag".into(), 1e5), ("exposure".into(), 0.25), ("obj.focus".into(), -200e-9)];
                if diff && !stem {
                    base.push(("saed.r".into(), 500e-9));
                }
                if stem {
                    base.extend([("cond_ap.r".into(), 10e-6), ("c1".into(), 300.0), ("cam.l".into(), 0.06)]);
                }
                if stem && diff {
                    // A Ronchigram is viewed with short exposures: longer ones saturate the camera.
                    base.push(("exposure".into(), 1e-3));
                }
                let (mut scene, mut t) = (&au, 0.5);
                match c {
                    // Beam position and shape: watch the converged beam on the phosphor (image), or how much of it a
                    // smaller SA aperture selects (diffraction; a beam inside the aperture is selected whole wherever it sits).
                    "gun.shift_x" | "gun.shift_y" | "cond_ap.x" | "cond_ap.y" | "beam.shift_x" | "beam.shift_y" | "cond.stig_x" | "cond.stig_y" if !stem => {
                        base.extend([("mag".into(), 2e3), ("screen.up".into(), 0.0), ("c2".into(), 21.2)]);
                        if diff {
                            base.push(("saed.r".into(), 250e-9));
                        }
                    }
                    "cold_trap" => (scene, t) = (&contaminating, 10.0),
                    "obj_ap.x" | "obj_ap.y" => base.push(("obj.ap".into(), 3e-3)),
                    // Sample where the swing is at its extreme (1 Hz focus wobblers peak a quarter period in).
                    "ht.wobble" => t = 0.5,
                    "saed.r" if !diff => base.push(("mag".into(), 5e3)),
                    "saed.r" => base.push(("saed.r".into(), 250e-9)),
                    _ => {}
                }
                let b0 = Bus { controls: base.iter().cloned().collect(), ..Default::default() };
                let v0 = ctl(&b0, c);
                // "No effect" means none over the knob's travel: 3, then 30, then 300 detents (stage tilt stays in range).
                let a = look(scene, &base, t);
                let (mut moved, mut v1) = (false, v0);
                for k in [3.0, 30.0, 300.0] {
                    v1 = act(d, c, v0, 2e-10, k);
                    if c.starts_with("stage.a") || c.starts_with("stage.b") {
                        v1 = v1.clamp(-1.2, 1.2);
                    }
                    assert!(v1 != v0, "{mode}: {} ({c}): console action does not change the value {v0}", d.name);
                    let mut changed = base.clone();
                    changed.retain(|b| b.0 != c);
                    changed.push((c.to_string(), v1));
                    let b = look(scene, &changed, t);
                    moved = differs(&a.0, &b.0) || differs(&a.1, &b.1) || differs(&a.2, &b.2);
                    if moved || !d.values.is_empty() || d.toggle {
                        break;
                    }
                }
                assert!(tem::controls::CONTROLS.contains(&c), "{mode}: {} drives {c}, which the twin does not know", d.name);
                match (moved, tem::controls::ignored(md, c)) {
                    (false, None) => failures.push(format!("{mode}: {} ({c} {v0} -> {v1}): nothing the operator sees changes", d.name)),
                    (false, Some(why)) => inert_seen.push(format!("{mode}: {c} ({why})")),
                    (true, Some(why)) => failures.push(format!("{mode}: {} ({c}) acts, but the twin declares it ignored ({why})", d.name)),
                    _ => {}
                }
                checked += 1;
            }
        }
    }
    assert!(failures.is_empty(), "controls with no visible effect:\n{}", failures.join("\n"));
    assert!(checked >= 160, "only {checked} control/mode pairs checked");
    eprintln!("{checked} control/mode pairs; inert by design: {}", inert_seen.len());
    for l in &inert_seen {
        eprintln!("  {l}");
    }
}
