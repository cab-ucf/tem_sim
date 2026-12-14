//! Console controls act on the experiment the way they do on a real instrument: direction and size.
use std::sync::Arc;
use tem::*;
use twin_core::*;

fn run(scene: &tem_specimen::Scene, n: usize, ctl: &[(&str, f64)], t: f64) -> Sim {
    let mut s = Sim::new(0.5).add(Tem::new(Scope::lab6_200kv(), vec![Arc::new(scene.clone())], 0, n, 7));
    s.bus.controls.extend(ctl.iter().map(|&(k, v)| (k.to_string(), v)));
    for _ in 0..(t / 0.25).round().max(1.0) as usize {
        s.step(0.25);
    }
    s
}
fn o(s: &Sim, k: &str) -> f64 {
    s.bus.obs[k]
}
fn px(s: &Sim, k: &str) -> Vec<f64> {
    s.bus.screens[k].px.iter().map(|&x| x as f64).collect()
}
fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}
fn centroid(p: &[f64], n: usize, w: impl Fn(f64) -> f64) -> (f64, f64) {
    let (mut sx, mut sy, mut sw) = (0.0, 0.0, 0.0);
    for (i, &v) in p.iter().enumerate() {
        let v = w(v);
        sx += v * (i % n) as f64;
        sy += v * (i / n) as f64;
        sw += v;
    }
    (sx / sw, sy / sw)
}
fn rel(a: f64, b: f64) -> f64 {
    (a / b - 1.0).abs()
}

#[test]
fn illumination_controls() {
    let c = presets::carbon_film(20e-9);
    let at = |e: &[(&str, f64)]| run(&c, 64, &[&[("exposure", 0.25)][..], e].concat(), 0.25);
    let base = at(&[]);
    assert!(o(&at(&[("gun.heat", 0.8)]), "obs.current") < 0.2 * o(&base, "obs.current"), "FILAMENT under-saturated: less current");
    assert!(o(&at(&[("gun.heat", 1.4)]), "obs.fil_wear") > 10.0 * o(&base, "obs.fil_wear"), "FILAMENT over-heated: wears");
    let spot = at(&[("c1", 160.0)]);
    assert!(o(&spot, "obs.current") < 0.5 * o(&base, "obs.current"), "SPOT stronger: less current");
    let c2 = at(&[("c2", 21.0)]);
    assert!(o(&c2, "obs.radius") < 0.5 * o(&base, "obs.radius") && o(&c2, "obs.screen_j") > 5.0 * o(&base, "obs.screen_j"), "INTENSITY towards crossover: smaller, brighter beam");
    let ap = at(&[("cond_ap.r", 10e-6)]);
    assert!(o(&ap, "obs.current") < 0.1 * o(&base, "obs.current") && o(&ap, "obs.alpha") < o(&base, "obs.alpha"), "C2 AP smaller: less current, more parallel");
    assert!(o(&at(&[("gun.tilt_x", 2e-3)]), "obs.current") < o(&base, "obs.current"), "GUN TILT off-axis: less current");
    let st = at(&[("cond.stig_x", 0.5)]);
    assert!(o(&st, "obs.c2_stig") == 0.5 && o(&st, "obs.radius") != o(&base, "obs.radius"), "COND STIG distorts the beam");
    let blank = at(&[("beam.blank", 1.0)]);
    assert!(o(&blank, "obs.current") == 0.0 && mean(&px(&blank, "screen")) < 0.05, "BLANK: no beam");
    let down = at(&[("screen.up", 0.0)]);
    assert!(mean(&px(&down, "screen")) < 0.05 && mean(&px(&down, "phosphor")) > 0.5, "SCREEN down: camera dark, phosphor lit");
    let e4 = run(&c, 64, &[("exposure", 1.0)], 1.0);
    assert!(rel(mean(&px(&e4, "screen")), 4.0 * mean(&px(&base, "screen"))) < 0.1, "EXPOSURE x4: counts x4");
}

#[test]
fn beam_position_controls_walk_the_beam_on_the_phosphor() {
    // 128 px at 10 nm: the 0.45 um converged beam sits inside the field, so its centroid tracks it.
    let c = presets::carbon_film(20e-9);
    let n = 128;
    let at = |e: &[(&str, f64)]| {
        let s = run(&c, n, &[&[("mag", 2e3), ("screen.up", 0.0), ("c2", 21.2), ("exposure", 0.25)][..], e].concat(), 0.25);
        centroid(&px(&s, "phosphor"), n, |v| v)
    };
    let c0 = at(&[]);
    for (name, e, axis) in [("GUN SHIFT", ("gun.shift_x", 2e-6), 0), ("COND AP", ("cond_ap.x", 20e-6), 0), ("BEAM SHIFT x", ("beam.shift_x", 0.2e-6), 0), ("BEAM SHIFT y", ("beam.shift_y", 0.2e-6), 1)] {
        let c1 = at(&[e]);
        let d = if axis == 0 { c1.0 - c0.0 } else { c1.1 - c0.1 };
        assert!(d.abs() > 2.0, "{name}: beam moved {d:.2} px");
    }
}

#[test]
fn imaging_controls() {
    // One Au particle with an aperture for contrast, 0.2 nm pixels.
    let mut sc = presets::carbon_film(5e-9);
    sc.parts.push(tem_specimen::Part { shape: tem_specimen::Shape::Ball([0.0, 0.0, 10e-9], 4e-9), mat: tem_specimen::fcc(79, 0.4078e-9).zone([0.0, 0.0, 1.0]) });
    let n = 128;
    let at = |e: &[(&str, f64)]| run(&sc, n, &[&[("mag", 1e5), ("exposure", 1.0), ("c2", 21.0), ("obj.ap", 5e-3)][..], e].concat(), 1.0);
    let particle = |s: &Sim| {
        let p = px(s, "screen");
        let m = mean(&p);
        centroid(&p, n, |v| (m - v).max(0.0).powi(3))
    };
    let base = at(&[]);
    let p0 = particle(&base);
    for (name, e, want) in [
        ("STAGE X +2 nm", vec![("stage.x", 2e-9)], (-10.0, 0.0)),
        ("STAGE Y +2 nm", vec![("stage.y", 2e-9)], (0.0, -10.0)),
        ("IMAGE SHIFT x +2 nm", vec![("image.shift_x", 2e-9)], (-10.0, 0.0)),
        ("BEAM TILT 2 mrad x 1 um defocus", vec![("beam.tilt_x", 2e-3), ("obj.focus", -1e-6)], (-10.0, 0.0)),
        ("defocus alone", vec![("obj.focus", -1e-6)], (0.0, 0.0)),
    ] {
        let p = particle(&at(&e));
        assert!((p.0 - p0.0 - want.0).abs() < 1.5 && (p.1 - p0.1 - want.1).abs() < 1.5, "{name}: moved ({:.1}, {:.1}), expected {want:?}", p.0 - p0.0, p.1 - p0.1);
    }
    assert!((o(&at(&[("obj.focus", -200e-9)]), "obs.defocus") + 200e-9).abs() < 1e-12, "FOCUS sets defocus");
    let z = at(&[("stage.z", 1e-6)]);
    assert!((o(&z, "obs.euc") - 1e-6).abs() < 1e-12 && (o(&z, "obs.defocus") - 1e-6).abs() < 1e-12, "STAGE Z: height and focus");
    assert!((o(&at(&[("obj.stig_x", 50e-9)]), "obs.a1") - 50e-9).abs() < 1e-12, "STIG sets two-fold astigmatism");
    assert!((o(&at(&[("mag", 2e5)]), "obs.dx") - 0.5 * o(&base, "obs.dx")).abs() < 1e-15, "MAG x2: half the pixel size");
}

#[test]
fn diffraction_controls() {
    let au = presets::au_np(1);
    let n = 128;
    let at = |e: &[(&str, f64)]| run(&au, n, &[&[("mode", 1.0), ("saed.r", 500e-9), ("exposure", 0.25), ("cam.l", 0.06)][..], e].concat(), 0.25);
    let base = at(&[]);
    let ring = |s: &Sim| {
        let p = px(s, "screen");
        let (mut prof, mut cnt) = (vec![0.0; n / 2], vec![0.0; n / 2]);
        for (i, v) in p.iter().enumerate() {
            let r = ((i % n) as f64 - (n / 2) as f64).hypot((i / n) as f64 - (n / 2) as f64) as usize;
            if r < n / 2 {
                prof[r] += v;
                cnt[r] += 1.0;
            }
        }
        (14..n / 2).max_by(|&a, &b| (prof[a] / cnt[a]).total_cmp(&(prof[b] / cnt[b]))).unwrap() as f64
    };
    let lam = |kv: f64| tem_optics::wavelength(kv);
    let r120 = ring(&at(&[("ht", 120e3)]));
    assert!(rel(r120 / ring(&base), lam(120e3) / lam(200e3)) < 0.12, "HT: rings scale with wavelength ({r120} vs {})", ring(&base));
    assert!(rel(o(&at(&[("cam.l", 0.12)]), "obs.camera_dx"), 2.0 * o(&base, "obs.camera_dx")) < 1e-9, "CAM L x2");
    assert!(mean(&px(&at(&[("saed.r", 100e-9)]), "screen")) < 0.5 * mean(&px(&base, "screen")), "SA AP smaller: fewer electrons");
    // Moving a converged beam off the selected area dims the pattern.
    let conv = |e: &[(&str, f64)]| mean(&px(&run(&au, n, &[&[("mode", 1.0), ("saed.r", 250e-9), ("c2", 21.2), ("exposure", 0.25)][..], e].concat(), 0.25), "screen"));
    assert!(conv(&[("beam.shift_x", 0.6e-6)]) < 0.5 * conv(&[]), "BEAM SHIFT off the SA aperture: pattern dims");
    let c = n / 2 * n + n / 2;
    assert!(px(&at(&[("beam_stop", 1.0)]), "screen")[c] < 0.01 * px(&base, "screen")[c].max(1.0), "STOP blocks the direct beam");
    // Projector (diffraction) shift: the pattern moves across the camera; the beam stop stays put.
    let sh = at(&[("diff.shift_x", 2e-3)]);
    let dk_ang = o(&base, "obs.camera_dx");
    let (cx0, cx1) = (centroid(&px(&base, "screen"), n, |v| v.powi(2)).0, centroid(&px(&sh, "screen"), n, |v| v.powi(2)).0);
    let want = 2e-3 / (tem_optics::wavelength(200e3) / (n as f64 * dk_ang));
    assert!((cx1 - cx0 - want).abs() < 2.0, "diffraction shift moved the pattern {:.1} px, expected {want:.1}", cx1 - cx0);
    // Diffraction focus: out of focus the direct spot spreads into a disk (lower peak, same electrons).
    let df = at(&[("diff.focus", 0.05)]);
    let (p0, p1) = (px(&base, "screen"), px(&df, "screen"));
    let peak = |p: &[f64]| (0..9).map(|d| p[c - n - 1 + d % 3 + d / 3 * n]).sum::<f64>();
    assert!(peak(&p1) < 0.5 * peak(&p0), "FOCUS (diffraction) defocuses the pattern");
}

#[test]
fn dark_field_wobblers_filter_trap_and_stem() {
    // Dark field on Au 200.
    let mut sc = presets::carbon_film(10e-9);
    sc.parts.push(tem_specimen::Part { shape: tem_specimen::Shape::Ball([0.0, 0.0, 20e-9], 10e-9), mat: tem_specimen::fcc(79, 0.4078e-9).zone([0.0, 0.0, 1.0]) });
    let bf = run(&sc, 64, &[("mag", 5e4), ("obj.ap", 3e-3), ("exposure", 1.0)], 1.0);
    let df = run(&sc, 64, &[("mag", 5e4), ("obj.ap", 3e-3), ("obj_ap.x", 12.3e-3), ("exposure", 1.0)], 1.0);
    assert!(o(&df, "obs.df") == 1.0 && mean(&px(&df, "screen")) < 0.2 * mean(&px(&bf, "screen")), "OBJ AP POS on a reflection: dark field");
    // Wobblers modulate in time.
    let wob = |w: f64, k: &str| {
        let mut s = Sim::new(0.5).add(Tem::new(Scope::lab6_200kv(), vec![Arc::new(sc.clone())], 0, 64, 7));
        s.bus.controls.extend([("ht.wobble", w), ("obj.focus", -500e-9)].map(|(a, b)| (a.to_string(), b)));
        (0..8).map(|_| { s.step(0.15); o(&s, k) }).fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(v), b.max(v)))
    };
    let (h, ob, ti) = (wob(1.0, "obs.defocus"), wob(2.0, "obs.defocus"), wob(3.0, "obs.alpha_wobble"));
    assert!(h.1 - h.0 > 1e-7 && ob.1 - ob.0 > 1e-7 && ti.1 - ti.0 > 0.1, "WOBBLE HT {h:?}, OBJ {ob:?}, TILT {ti:?}");
    // Zero-loss filter removes inelastic electrons; the cold trap slows contamination.
    let thick = presets::carbon_film(60e-9);
    let (off, on) = (run(&thick, 64, &[("exposure", 0.5)], 0.5), run(&thick, 64, &[("exposure", 0.5), ("filter.zl", 1.0)], 0.5));
    assert!(mean(&px(&on, "screen")) < 0.95 * mean(&px(&off, "screen")), "ZL filter removes the energy-loss electrons");
    let mut dirty = presets::carbon_film(10e-9);
    dirty.contam = 1e-28;
    let trap = |t: f64| {
        let s0 = run(&dirty, 32, &[("cold_trap", t), ("c2", 21.2), ("mag", 2e4), ("exposure", 0.25)], 0.25);
        let s1 = run(&dirty, 32, &[("cold_trap", t), ("c2", 21.2), ("mag", 2e4), ("exposure", 0.25)], 20.0);
        mean(&px(&s1, "screen")) / mean(&px(&s0, "screen"))
    };
    assert!(trap(0.0) < 0.5 * trap(1.0), "LN2 TRAP off: contamination builds faster");
    // STEM: detectors and probe focus.
    let c = presets::carbon_film(20e-9);
    let stem = |e: &[(&str, f64)]| run(&c, 64, &[&[("stem", 1.0), ("mag", 2e5), ("cond_ap.r", 10e-6), ("c1", 300.0), ("exposure", 0.25)][..], e].concat(), 0.25);
    let (haadf, bfd) = (stem(&[]), stem(&[("stem.det", 2.0)]));
    assert!(mean(&px(&bfd, "screen")) > 20.0 * mean(&px(&haadf, "screen")), "DET: bright field collects the unscattered beam, HAADF only high angles");
    assert!(o(&stem(&[("stem.c2", 500e-9)]), "obs.probe") > 1.5 * o(&haadf, "obs.probe"), "INTENSITY (STEM) defocuses the probe");
    // The condenser stigmator is the probe stigmator: 2 units act like 100 nm of objective stigmation. (A LaB6
    // probe at a few pA is source-size limited, ~1.4 nm rms, so small astigmatism hardly shows.)
    let (cs, os) = (o(&stem(&[("cond.stig_x", 2.0)]), "obs.probe"), o(&stem(&[("obj.stig_x", 100e-9)]), "obs.probe"));
    assert!(cs > 1.1 * o(&haadf, "obs.probe") && (cs / os - 1.0).abs() < 1e-6, "COND STIG (STEM) is the probe stigmator: {cs:e} vs {os:e}");
    assert!(mean(&px(&stem(&[("obj.ap", 20e-3)]), "screen")) < 0.05 * mean(&px(&haadf, "screen")), "OBJ AP in STEM cuts off the HAADF signal");
    let tilted = stem(&[("stem.det", 2.0), ("beam.tilt_x", 6e-3)]);
    assert!(mean(&px(&tilted, "screen")) < 0.8 * mean(&px(&bfd, "screen")), "BEAM TILT moves the bright-field disk off the BF detector");
}

/// Radially averaged |FFT|^2 of the camera image (smoothed over 3 px).
fn radial_psd(s: &Sim, n: usize) -> Vec<f64> {
    let p = px(s, "screen");
    let m = mean(&p);
    let fft = tem_optics::Fft2::new(n);
    let mut c: Vec<tem_optics::C32> = p.iter().map(|&v| tem_optics::C32::new((v - m) as f32, 0.0)).collect();
    fft.forward(&mut c);
    let (mut prof, mut cnt) = (vec![0.0; n / 2], vec![0.0; n / 2]);
    for (i, v) in c.iter().enumerate() {
        let f = |j: usize| if j < n / 2 { j as f64 } else { j as f64 - n as f64 };
        let r = f(i % n).hypot(f(i / n)).round() as usize;
        if r < n / 2 {
            prof[r] += v.norm_sqr() as f64;
            cnt[r] += 1.0;
        }
    }
    let p: Vec<f64> = prof.iter().zip(&cnt).map(|(a, b): (&f64, &f64)| a / b.max(1.0)).collect();
    (0..n / 2).map(|i| (i.saturating_sub(1)..(i + 2).min(n / 2)).map(|j| p[j]).sum::<f64>() / 3.0).collect()
}

#[test]
fn responses_follow_the_physics() {
    let lam = tem_optics::wavelength;
    // C2 aperture: current ~ aperture area (it is uniformly lit by the gun cone).
    let c = presets::carbon_film(20e-9);
    let cur = |r: f64| o(&run(&c, 32, &[("cond_ap.r", r)], 0.25), "obs.current");
    assert!(rel(cur(50e-6) / cur(10e-6), 25.0) < 0.02, "current vs C2 aperture area");
    // C2 through crossover: smallest beam at the crossover, growing linearly either side.
    let rad = |c2: f64| o(&run(&c, 32, &[("c2", c2)], 0.25), "obs.radius");
    let (r0, rl, rh) = (rad(21.2), rad(20.8), rad(21.6));
    assert!(r0 < 0.5 * rl.min(rh) && rel(rl, rh) < 0.2, "C2 crossover: {r0:e} {rl:e} {rh:e}");
    // SA aperture: electrons in the pattern ~ selected area (exposure short enough not to saturate).
    let au = presets::au_np(1);
    let sa = |r: f64| px(&run(&au, 128, &[("mode", 1.0), ("saed.r", r), ("exposure", 1e-3)], 0.25), "screen").iter().sum::<f64>();
    assert!(rel(sa(500e-9) / sa(250e-9), 4.0) < 0.1, "SA selected electrons ~ area");
    // Zero-loss filter: transmitted fraction = exp(-t / lambda_inelastic).
    let thick = presets::carbon_film(60e-9);
    let (off, on) = (run(&thick, 64, &[("exposure", 1.0)], 1.0), run(&thick, 64, &[("exposure", 1.0), ("filter.zl", 1.0)], 1.0));
    assert!(rel(mean(&px(&on, "screen")) / mean(&px(&off, "screen")), (-o(&on, "obs.t_lambda")).exp()) < 0.02, "zero-loss fraction");
    // Thon rings: first zero at sqrt(1 / (lambda |df|)) in the full pipeline, for HT and defocus.
    let n = 256;
    let thin = presets::carbon_film(10e-9);
    for (kv, df) in [(200e3, -500e-9), (120e3, -500e-9), (200e3, -1e-6)] {
        let s = run(&thin, n, &[("mag", 2e5), ("exposure", 4.0), ("c2", 21.0), ("obj.focus", df), ("ht", kv)], 4.0);
        let p = radial_psd(&s, n);
        let k1 = (1.0 / (lam(kv) * df.abs())).sqrt() * n as f64 * o(&s, "obs.dx");
        let (a, b) = ((0.8 * k1) as usize, (1.2 * k1) as usize + 1);
        let rmin = (a..b).min_by(|&x, &y| p[x].total_cmp(&p[y])).unwrap() as f64;
        assert!((rmin - k1).abs() <= 1.5, "Thon zero at {kv} V, {df} m: {rmin} px vs {k1:.1}");
    }
    // Objective aperture: beyond the incoherent cutoff 2 beta / lambda the image keeps no specimen detail, only the
    // detector's noise floor (measured on vacuum through the same aperture at the same dose).
    let mut vacuum = presets::carbon_film(1e-9);
    vacuum.parts[0].mat = tem_specimen::Material::continuum(&[]);
    let ap = |s: &tem_specimen::Scene, a: f64| radial_psd(&run(s, n, &[("mag", 2e5), ("exposure", 4.0), ("c2", 21.0), ("obj.focus", -300e-9), ("obj.ap", a)], 4.0), n);
    let (open, cut, floor) = (ap(&c, 0.0), ap(&c, 2.5e-3), ap(&vacuum, 2.5e-3));
    let kc = 2.5e-3 / lam(200e3) * n as f64 * 0.1e-9;
    let band = |p: &[f64]| ((2.3 * kc) as usize..(3.0 * kc) as usize).map(|i| p[i]).sum::<f64>();
    assert!(band(&cut) - band(&floor) < 0.3 * (band(&open) - band(&floor)), "aperture-limited spectrum: {:.3e} vs open {:.3e}, noise {:.3e}", band(&cut), band(&open), band(&floor));
    // Tilting off the eucentric height walks the image by dz sin(alpha), the way a particle that much higher in
    // the specimen walks (STAGE Z > 0 lifts toward the gun; lab z runs down the column).
    let ball = |z: f64| {
        let mut sc = presets::carbon_film(5e-9);
        sc.parts.push(tem_specimen::Part { shape: tem_specimen::Shape::Ball([0.0, 0.0, z], 4e-9), mat: tem_specimen::fcc(79, 0.4078e-9).zone([0.0, 0.0, 1.0]) });
        sc
    };
    let y = |sc: &tem_specimen::Scene, dz: f64, a: f64| {
        let s = run(sc, 128, &[("mag", 1e5), ("exposure", 1.0), ("c2", 21.0), ("obj.ap", 5e-3), ("stage.z", dz), ("obj.focus", -dz), ("stage.a", a)], 1.0);
        let p = px(&s, "screen");
        let m = mean(&p);
        centroid(&p, 128, |v| (m - v).max(0.0).powi(3)).1
    };
    let (dz, a, sc, high) = (20e-9, 0.05, ball(10e-9), ball(-10e-9));
    let walk = (y(&sc, dz, a) - y(&sc, dz, 0.0)) - (y(&sc, 0.0, a) - y(&sc, 0.0, 0.0));
    let lifted = (y(&high, 0.0, a) - y(&high, 0.0, 0.0)) - (y(&sc, 0.0, a) - y(&sc, 0.0, 0.0));
    assert!((walk.abs() - dz * a.sin() / 0.2e-9).abs() < 1.0, "off-eucentric walk {walk:.2} px vs {:.2}", dz * a.sin() / 0.2e-9);
    assert!((walk - lifted).abs() < 1.0, "STAGE Z walks {walk:.2} px, a particle as much higher {lifted:.2} px");
}

#[test]
fn stigmators_act_on_their_axes() {
    // Elliptical Thon rings: the x stigmator moves the first zero along 0 / 90 degrees, the y stigmator along the diagonals.
    let n = 256;
    let c = presets::carbon_film(10e-9);
    let zeros = |sx: f64, sy: f64| {
        let s = run(&c, n, &[("mag", 2e5), ("exposure", 4.0), ("c2", 21.0), ("obj.focus", -500e-9), ("obj.stig_x", sx), ("obj.stig_y", sy)], 4.0);
        let p = px(&s, "screen");
        let m = mean(&p);
        let fft = tem_optics::Fft2::new(n);
        let mut cc: Vec<tem_optics::C32> = p.iter().map(|&v| tem_optics::C32::new((v - m) as f32, 0.0)).collect();
        fft.forward(&mut cc);
        [0.0f64, 45.0, 90.0, 135.0].map(|a0| {
            let (mut prof, mut cnt) = (vec![0.0; n / 2], vec![0.0; n / 2]);
            for (i, v) in cc.iter().enumerate() {
                let f = |j: usize| if j < n / 2 { j as f64 } else { j as f64 - n as f64 };
                let (x, y) = (f(i % n), f(i / n));
                let d = ((y.atan2(x).to_degrees() - a0).rem_euclid(180.0) + 90.0).rem_euclid(180.0) - 90.0;
                let r = x.hypot(y).round() as usize;
                if d.abs() < 20.0 && r < n / 2 {
                    prof[r] += v.norm_sqr() as f64;
                    cnt[r] += 1.0;
                }
            }
            let p: Vec<f64> = (0..n / 2).map(|i| (i.saturating_sub(2)..(i + 3).min(n / 2)).map(|j| prof[j]).sum::<f64>() / (i.saturating_sub(2)..(i + 3).min(n / 2)).map(|j| cnt[j]).sum::<f64>().max(1.0)).collect();
            let i = (16..27).min_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
            i as f64 + 0.5 * (p[i - 1] - p[i + 1]) / (p[i - 1] - 2.0 * p[i] + p[i + 1])
        })
    };
    let (z0, zx, zy) = (zeros(0.0, 0.0), zeros(120e-9, 0.0), zeros(0.0, 120e-9));
    // Against the same field unstigmated (its speckle tilts each axis a little): defocus -500 -/+ 120 nm moves the
    // first zero by r (sqrt(500 / 380) - sqrt(500 / 620)) ~ 5.7 px between the stigmator's axes (5.2 over the wedge);
    // one 256^2 spectrum measures each to ~0.5 px.
    let d = |z: [f64; 4], i: usize| (z[i] - z[i + 2]) - (z0[i] - z0[i + 2]);
    assert!(z0.iter().all(|&r| (r - z0[0]).abs() < 1.5), "round rings without astigmatism: {z0:?}");
    assert!(d(zx, 0) > 3.5 && d(zx, 1).abs() < 2.0, "x stigmator acts on 0/90 degrees: {zx:?}");
    assert!(d(zy, 1) > 3.5 && d(zy, 0).abs() < 2.0, "y stigmator acts on the diagonals: {zy:?}");
}

#[test]
fn low_dose_keeps_the_target_dark_until_exposure() {
    // Exposure optics: 50 kx, converged beam. FOCUS moves beam and image together beside the target; the operator
    // sees a lit focus area while the target gets no dose; EXPOSE returns exactly to the exposure optics.
    let exposure = [("mag", 5e4), ("c2", 21.0), ("exposure", 0.25), ("obj.focus", -1e-6)];
    let mut s = run(&presets::carbon_film(20e-9), 64, &exposure, 0.25);
    let (radius, target0) = (o(&s, "obs.radius"), o(&s, "obs.dose_here"));
    let go = |s: &mut Sim, to: f64| {
        s.input("lowdose", to);
        s.step(0.25);
    };
    let c = |s: &Sim, k: &str| ctl(&s.bus, k);
    go(&mut s, 2.0);
    assert!(c(&s, "beam.shift_x") > 2.0 * radius && c(&s, "beam.shift_x") == c(&s, "image.shift_x"), "focus area: beam and image moved together beyond the beam");
    let d0 = o(&s, "obs.dose_here");
    for _ in 0..20 {
        s.step(0.25);
    }
    let focus_dose = o(&s, "obs.dose_here") - d0;
    assert!(mean(&px(&s, "screen")) > 0.0 && focus_dose > 0.0, "the focus area is seen and irradiated");
    // EXPOSE with the beam blanked: read the target's dose record. Focusing beside it added nothing.
    s.input("beam.blank", 1.0);
    go(&mut s, 3.0);
    for (k, v) in exposure {
        assert_eq!(c(&s, k), v, "EXPOSE restores {k}");
    }
    let added = o(&s, "obs.dose_here") - target0;
    assert!(added.abs() < 0.01 * focus_dose, "dose added to the target while focusing {added:e} (focus area {focus_dose:e})");
    // Search: 2 kx image; leaving and re-entering recalls each state's own optics.
    go(&mut s, 1.0);
    assert!(c(&s, "mag") == 2000.0 && c(&s, "mode") == 0.0);
    s.input("obj.focus", -50e-6);
    go(&mut s, 3.0);
    assert_eq!(c(&s, "obj.focus"), -1e-6);
    go(&mut s, 1.0);
    assert_eq!(c(&s, "obj.focus"), -50e-6, "search keeps its own (defocused) setting");
}
