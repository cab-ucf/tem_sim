//! Two-way check of the control registry (src/controls.rs): in every mode each control changes what the operator
//! sees unless the twin declares it ignored, and a declared-ignored control changes nothing.
use std::sync::Arc;
use tem::controls::{CONTROLS, Mode, ignored};
use tem::*;
use twin_core::*;

fn look(scene: &tem_specimen::Scene, ctl: &[(String, f64)], t: f64) -> Vec<Vec<f32>> {
    let mut s = Sim::new(0.5).add(Tem::new(Scope::lab6_200kv(), vec![Arc::new(scene.clone()), Arc::new(presets::carbon_film(30e-9))], 0, 64, 7));
    s.bus.controls.extend(ctl.iter().cloned());
    for _ in 0..(t / 0.25).round() as usize {
        s.step(0.25);
    }
    ["screen", "phosphor", "fft", "eds", "eels"].iter().map(|k| s.bus.screens.get(*k).map_or(vec![], |p| p.px.clone())).collect()
}

#[test]
fn every_control_has_a_unit_and_a_meaning() {
    let missing: Vec<_> = CONTROLS.iter().filter(|c| tem::controls::describe(c).is_none()).collect();
    assert!(missing.is_empty(), "{missing:?}");
}

fn differs(a: &[f32], b: &[f32]) -> bool {
    a.len() != b.len() || a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).sum::<f64>() / a.iter().map(|x| x.abs() as f64).sum::<f64>().max(1e-9) > 1e-4
}

#[test]
fn every_control_acts_unless_declared_ignored_in_every_mode() {
    let au = presets::au_np(1);
    let mut dirty = presets::carbon_film(10e-9);
    dirty.contam = 1e-28;
    let mut failures = vec![];
    for mode in Mode::ALL {
        let (fm, fs) = mode.flags();
        let stem = fs != 0.0;
        for &c in CONTROLS {
            if ["mode", "stem"].contains(&c) {
                continue; // the mode switches
            }
            let mut base: Vec<(String, f64)> = vec![("mode".into(), fm), ("stem".into(), fs), ("mag".into(), 1e5), ("exposure".into(), 0.25), ("obj.focus".into(), -200e-9)];
            if mode == Mode::Diffraction {
                base.push(("saed.r".into(), 500e-9));
            }
            if stem {
                base.extend([("cond_ap.r".into(), 10e-6), ("c1".into(), 300.0), ("cam.l".into(), 0.06)]);
            }
            if mode == Mode::Ronchigram {
                base.push(("exposure".into(), 1e-3)); // short, as Ronchigrams are viewed
            }
            let (mut scene, mut t) = (&au, 0.5);
            let beam_position = ["gun.shift_x", "gun.shift_y", "cond_ap.x", "cond_ap.y", "beam.shift_x", "beam.shift_y", "cond.stig_x", "cond.stig_y"].contains(&c);
            if beam_position && !stem {
                // A converged beam on the phosphor (image); a selected area smaller than that beam (diffraction).
                base.extend([("mag".into(), 2e3), ("screen.up".into(), 0.0), ("c2".into(), 21.2)]);
                if mode == Mode::Diffraction {
                    base.push(("saed.r".into(), 250e-9));
                }
            }
            match c {
                "eels.offset" | "eels.disp" => base.push(("eels".into(), 1.0)),
                // A 1 nm field: multislice STEM needs atomic sampling; a 10 mrad probe keeps its S-matrix small.
                "stem.ms" => base.extend([("mag".into(), 1.28e6), ("cond_ap.r".into(), 10e-6)]),
                "cold_trap" => (scene, t) = (&dirty, 10.0),
                "obj_ap.x" | "obj_ap.y" => base.push(("obj.ap".into(), 3e-3)),
                "ht.wobble" => t = 0.5,
                // The SA aperture's edge is seen in image mode at magnifications where it fits in the field.
                "saed.r" if mode == Mode::Image => base.push(("mag".into(), 5e3)),
                _ => {}
            }
            let b0 = Bus { controls: base.iter().cloned().collect(), ..Default::default() };
            let v0 = ctl(&b0, c);
            let v1 = match c {
                "gun.heat" => 0.8,
                "ht" => 120e3,
                "c1" => v0 * 1.6,
                "c2" => v0 + if stem { 1.0 } else { 0.5 },
                "cond_ap.r" => if v0 > 20e-6 { 10e-6 } else { 25e-6 },
                "gun.tilt_x" | "gun.tilt_y" => 2e-3,
                "gun.shift_x" | "gun.shift_y" => 2e-6,
                "cond_ap.x" | "cond_ap.y" => 20e-6,
                "cond.stig_x" | "cond.stig_y" => 2.0,
                "beam.shift_x" | "beam.shift_y" => 0.3e-6,
                "beam.tilt_x" | "beam.tilt_y" => 5e-3,
                "stem.c2" => 500e-9,
                "stem.det" => 2.0,
                "mag" | "cam.l" | "exposure" => v0 * 2.0,
                "obj.focus" => -600e-9,
                "diff.focus" => 0.05,
                "obj.stig_x" | "obj.stig_y" => 100e-9,
                "image.shift_x" | "image.shift_y" | "stage.x" | "stage.y" => 2e-9,
                "diff.shift_x" | "diff.shift_y" => 2e-3,
                "obj.ap" => if mode == Mode::Diffraction { 2.5e-3 } else { 10e-3 },
                "obj_ap.x" | "obj_ap.y" => 2e-3,
                "saed.r" => 100e-9,
                "stage.z" => 1e-6,
                "stage.a" | "stage.b" => 0.1,
                "ht.wobble" => 1.0,
                "specimen" => 1.0,
                "eels.offset" => 250.0,
                "eels.disp" => 0.1,
                _ => if v0 == 0.0 { 1.0 } else { 0.0 }, // switches
            };
            let mut changed = base.clone();
            changed.retain(|b| b.0 != c);
            changed.push((c.to_string(), v1));
            let (a, b) = (look(scene, &base, t), look(scene, &changed, t));
            let moved = (0..5).any(|k| differs(&a[k], &b[k]));
            match (moved, ignored(mode, c)) {
                (false, None) => failures.push(format!("{mode:?}: {c} {v0} -> {v1} changes nothing")),
                (true, Some(why)) => failures.push(format!("{mode:?}: {c} {v0} -> {v1} acts, but is declared ignored ({why})")),
                _ => {}
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}
