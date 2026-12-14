//! Control registry: every control the twin reads, and per operating mode the ones it deliberately ignores (with the
//! physical reason). A two-way test (tests/registry.rs) runs each control in each mode: it must change what the
//! operator sees unless declared ignored here, and must not change it if declared ignored. New modes or controls
//! cannot silently fall through.

/// Operating modes: TEM image, selected-area diffraction, scanned STEM image, Ronchigram (STEM, camera).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Image,
    Diffraction,
    StemImage,
    Ronchigram,
}

impl Mode {
    pub const ALL: [Mode; 4] = [Mode::Image, Mode::Diffraction, Mode::StemImage, Mode::Ronchigram];
    /// (mode, stem) control values selecting it.
    pub fn flags(self) -> (f64, f64) {
        match self {
            Mode::Image => (0.0, 0.0),
            Mode::Diffraction => (1.0, 0.0),
            Mode::StemImage => (0.0, 1.0),
            Mode::Ronchigram => (1.0, 1.0),
        }
    }
    fn stem(self) -> bool {
        matches!(self, Mode::StemImage | Mode::Ronchigram)
    }
    fn far_field(self) -> bool {
        matches!(self, Mode::Diffraction | Mode::Ronchigram)
    }
}

/// Every operator control the twin reads (SI units; see the console for ranges).
pub const CONTROLS: &[&str] = &[
    "gun.heat", "ht", "c1", "gun.tilt_x", "gun.tilt_y", "gun.shift_x", "gun.shift_y", "c2", "cond_ap.r", "cond_ap.x", "cond_ap.y",
    "cond.stig_x", "cond.stig_y", "beam.shift_x", "beam.shift_y", "beam.tilt_x", "beam.tilt_y", "beam.blank", "mode", "stem", "stem.det",
    "stem.c2", "mag", "cam.l", "obj.focus", "diff.focus", "obj.stig_x", "obj.stig_y", "image.shift_x", "image.shift_y", "diff.shift_x",
    "diff.shift_y", "obj.ap", "obj_ap.x", "obj_ap.y", "saed.r", "beam_stop", "filter.zl", "ht.wobble", "stage.x", "stage.y", "stage.z",
    "stage.a", "stage.b", "exposure", "screen.up", "cold_trap", "view.fft", "specimen", "eds", "eels", "eels.offset", "eels.disp", "lorentz", "stem.ms",
    "lowdose", "view.eye", "specimen.rescan",
];

/// Unit and meaning of a control ("dial": a lens or stigmator excitation in console units), or None if unknown.
pub fn describe(control: &str) -> Option<(&'static str, &'static str)> {
    Some(match control {
        "gun.heat" => ("", "filament heating, 1 at saturation"),
        "ht" => ("V", "accelerating voltage"),
        "c1" => ("dial", "spot size (C1 excitation)"),
        "gun.tilt_x" | "gun.tilt_y" => ("rad", "gun tilt"),
        "gun.shift_x" | "gun.shift_y" => ("m", "gun shift"),
        "c2" => ("dial", "intensity (C2 excitation): converges or spreads the beam"),
        "cond_ap.r" => ("m", "condenser aperture radius"),
        "cond_ap.x" | "cond_ap.y" => ("m", "condenser aperture position"),
        "cond.stig_x" | "cond.stig_y" => ("dial", "condenser stigmator"),
        "beam.shift_x" | "beam.shift_y" => ("m", "beam shift at the specimen"),
        "beam.tilt_x" | "beam.tilt_y" => ("rad", "beam tilt"),
        "beam.blank" => ("on/off", "beam blanker"),
        "mode" => ("0/1", "image (0) or diffraction (1)"),
        "stem" => ("on/off", "STEM: scanned probe"),
        "stem.det" => ("index", "STEM detector: 0 HAADF, 1 ADF, 2 BF"),
        "stem.c2" => ("m", "STEM probe focus"),
        "mag" => ("x", "magnification"),
        "cam.l" => ("m", "camera length"),
        "obj.focus" => ("m", "objective focus, negative under"),
        "diff.focus" => ("m", "diffraction focus (intermediate lens)"),
        "obj.stig_x" | "obj.stig_y" => ("m", "objective stigmator (two-fold astigmatism)"),
        "image.shift_x" | "image.shift_y" => ("m", "image shift (STEM: scan offset)"),
        "diff.shift_x" | "diff.shift_y" => ("rad", "diffraction (projector) shift"),
        "obj.ap" => ("rad", "objective aperture semi-angle, 0 out"),
        "obj_ap.x" | "obj_ap.y" => ("rad", "objective aperture position"),
        "saed.r" => ("m", "selected-area aperture radius at the specimen, 0 out"),
        "beam_stop" => ("on/off", "beam stop"),
        "filter.zl" => ("on/off", "zero-loss energy filter"),
        "ht.wobble" => ("index", "wobbler: 1 HT, 2 focus, 3 tilt"),
        "stage.x" | "stage.y" | "stage.z" => ("m", "stage position (moves at the goniometer's speed)"),
        "stage.a" | "stage.b" => ("rad", "stage tilt alpha, beta"),
        "exposure" => ("s", "camera exposure"),
        "screen.up" => ("on/off", "screen lifted: the camera is exposed"),
        "cold_trap" => ("on/off", "LN2 cold trap: 10x slower contamination"),
        "view.fft" => ("on/off", "live FFT"),
        "specimen" => ("index", "specimen in the holder; a change goes through the airlock"),
        "eds" | "eels" => ("on/off", "EDS, EELS spectrometer"),
        "eels.offset" => ("eV", "EELS energy offset"),
        "eels.disp" => ("eV", "EELS dispersion per channel"),
        "lorentz" => ("on/off", "Lorentz mode: objective off"),
        "stem.ms" => ("on/off", "multislice (PRISM) STEM"),
        "lowdose" => ("index", "low dose: 0 off, 1 search, 2 focus, 3 exposure; each state keeps its own optics"),
        "view.eye" => ("", "eye sensitivity for the phosphor's glow (1 light-adapted)"),
        "specimen.rescan" => ("count", "change to reload the specimen library"),
        _ => return None,
    })
}

/// `key` if the twin reads it (a control or fault), else an error naming the closest ones.
pub fn check(key: &str) -> Result<&str, String> {
    let all = CONTROLS.iter().chain(FAULTS);
    if all.clone().any(|k| *k == key) {
        return Ok(key);
    }
    let dist = |a: &str| {
        let mut d: Vec<usize> = (0..=a.len()).collect();
        for (i, x) in key.bytes().enumerate() {
            let mut prev = std::mem::replace(&mut d[0], i + 1);
            for (j, y) in a.bytes().enumerate() {
                let next = (prev + (x != y) as usize).min(d[j] + 1).min(d[j + 1] + 1);
                prev = std::mem::replace(&mut d[j + 1], next);
            }
        }
        d[a.len()]
    };
    let mut near: Vec<&str> = all.copied().collect();
    near.sort_by_key(|k| dist(k));
    Err(format!("unknown control {key:?}; closest: {}", near[..3].join(", ")))
}

/// Faults an experimenter may inject (SI): residual aberrations, misalignments, drift (m/s), a vacuum trip.
pub const FAULTS: &[&str] = &[
    "fault.a1_x", "fault.a1_y", "fault.a2_x", "fault.a2_y", "fault.b2_x", "fault.b2_y", "fault.c2_stig_x", "fault.c2_stig_y",
    "fault.cap_x", "fault.cap_y", "fault.gun_x", "fault.gun_y", "fault.gun_shift_x", "fault.gun_shift_y", "fault.drift",
    "fault.fil_sat", "fault.vacuum", "fault.z_euc",
];

/// Why `control` has no visible effect in `mode`, or None if it must act there.
pub fn ignored(mode: Mode, control: &str) -> Option<&'static str> {
    let (stem, far) = (mode.stem(), mode.far_field());
    Some(match control {
        // Mode-specific controls.
        "saed.r" if stem => "the SA aperture is out in STEM",
        "beam_stop" if mode == Mode::StemImage => "the scanned STEM detectors sit above the beam stop",
        "stem.det" if mode != Mode::StemImage => "STEM detectors collect the scanned signal; the Ronchigram is viewed on the camera",
        "stem.ms" if mode != Mode::StemImage => "multislice STEM is a scanned-image model; the camera's patterns are multislice already",
        "stem.c2" if !stem => "STEM condenser focus (TEM uses INTENSITY)",
        "diff.focus" if mode != Mode::Diffraction => "intermediate-lens focus of a selected-area pattern",
        "diff.shift_x" | "diff.shift_y" if mode != Mode::Diffraction => "projector shift of a selected-area pattern",
        "cam.l" if !far => "camera length applies to patterns",
        "mag" if far => "patterns are scaled by the camera length",
        "view.fft" if far => "the live FFT is of an image",
        // Phases in the far field: invisible in a parallel-beam pattern.
        "obj.focus" | "obj.stig_x" | "obj.stig_y" | "stage.z" if mode == Mode::Diffraction => "focus, stigmation and height are phases a parallel-beam pattern does not show",
        "ht.wobble" if mode == Mode::Diffraction => "focus wobblers act on images",
        "lorentz" if mode == Mode::Diffraction => "a parallel-beam pattern shows neither lens aberrations nor (in this non-magnetic test specimen) magnetization",
        // STEM keeps its own condenser setting: INTENSITY drives stem.c2 there.
        "c2" if stem => "STEM has its own condenser setting (stem.c2)",
        // Below the specimen in STEM: detectors sit above the energy filter; the objective aperture's position is
        // not modelled for the scanned signal (inserted, it does cut the collection; the Ronchigram shows where).
        "filter.zl" if stem => "STEM detectors sit above the energy filter",
        "obj_ap.x" | "obj_ap.y" if mode == Mode::StemImage => "aperture position not modelled for the scanned signal",
        // Not optics.
        "view.eye" => "display only: how bright the phosphor's electrons look",
        "specimen.rescan" => "reloads the library; the specimen in the holder stays",
        _ => return None,
    })
}
