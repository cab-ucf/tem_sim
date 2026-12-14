//! Electron optics as first-order ray-transfer matrices (TEMGYM-equivalent), shared by the twin and the
//! 3D beam path. Illumination: gun -> C1 (spot) -> C2 (intensity, stigmator) + condenser aperture -> specimen;
//! two rays suffice (aperture-limited marginal, source-edge field). Imaging: objective -> back focal plane ->
//! first image (SA plane) -> intermediate lens -> projector -> screen; DIFF refocuses the intermediate lens
//! from the first image onto the back focal plane.

type M = [[f64; 2]; 2];

fn mul(a: M, b: M) -> M {
    [[a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]], [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]]]
}
fn lens(p: f64) -> M {
    [[1.0, 0.0], [-p, 1.0]]
}
fn drift(d: f64) -> M {
    [[1.0, d], [0.0, 1.0]]
}
fn app(m: M, r: [f64; 2]) -> [f64; 2] {
    [m[0][0] * r[0] + m[0][1] * r[1], m[1][0] * r[0] + m[1][1] * r[1]]
}

#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub z_c1: f64,
    pub z_c2: f64,
    pub z_s: f64,
    /// Effective source (crossover) radius, m.
    pub src_r: f64,
    /// Gun emission half-angle, rad.
    pub gun_theta: f64,
    /// Saturated emission current, A.
    pub i_sat: f64,
}

impl Default for Geometry {
    /// LaB6-like.
    fn default() -> Self {
        Self { z_c1: 0.10, z_c2: 0.20, z_s: 0.30, src_r: 2.5e-6, gun_theta: 10e-3, i_sat: 50e-6 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Knobs {
    /// Filament heating (saturation at `h_sat`).
    pub heat: f64,
    pub h_sat: f64,
    /// Gun tilt (rad) and shift (m, apparent source) errors.
    pub gun_tilt: [f64; 2],
    pub gun_shift: [f64; 2],
    /// C1, C2 lens powers, 1/m; C2 stigmator: quadrupole power (1/m), complex x + iy (azimuth 2 phi).
    pub c1: f64,
    pub c2: f64,
    pub c2_stig: [f64; 2],
    /// Condenser aperture radius and offset, m.
    pub ap_r: f64,
    pub ap_off: [f64; 2],
    /// Beam deflectors at the specimen: shift (m), tilt (rad).
    pub shift: [f64; 2],
    pub tilt: [f64; 2],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Illum {
    pub emission: f64,
    /// Beam current at specimen, A.
    pub current: f64,
    /// Illuminated area: mean radius, ellipse semi-axes and orientation (rad), center (m), beam tilt (rad).
    pub radius: f64,
    pub ellipse: [f64; 3],
    pub center: [f64; 2],
    pub tilt: [f64; 2],
    /// Illumination half-angle (whole beam) and rms local divergence at one specimen point (rad).
    pub alpha: f64,
    pub alpha_s: f64,
}

/// One ray (height m, angle rad) per plane: (z from source, full gun cone, aperture-limited marginal, field).
pub type Rays = Vec<(f64, [f64; 2], [f64; 2], [f64; 2])>;

/// Emission vs heating: saturation sigmoid plus the false peak an undersaturated filament shows.
pub fn emission(h: f64, h_sat: f64, i_sat: f64) -> f64 {
    let s = 1.0 / (1.0 + (-(h - h_sat) / 0.03).exp());
    i_sat * (s + 0.4 * (-((h - 0.85 * h_sat) / 0.04).powi(2)).exp() * (1.0 - s))
}

/// Heating at the saturation knee (95 % of the plateau): the correct operating point.
pub fn knee(h_sat: f64) -> f64 {
    h_sat + 0.03 * 19f64.ln()
}

/// Cathode wear relative to running at the knee (x): LaB6 life roughly halves per 3 % overheat.
pub fn wear(h: f64, h_sat: f64) -> f64 {
    (((h - knee(h_sat)) / 0.03) * std::f64::consts::LN_2).exp()
}

impl Geometry {
    /// C2 power that focuses the C1 crossover on the specimen.
    pub fn c2_focus(&self, c1: f64) -> f64 {
        let zc = self.z_c1 + 1.0 / (c1 - 1.0 / self.z_c1);
        1.0 / (self.z_c2 - zc) + 1.0 / (self.z_s - self.z_c2)
    }

    /// Rays through the condenser system at C2 power `c2`.
    pub fn rays(&self, k: &Knobs, c2: f64) -> Rays {
        let a = mul(drift(self.z_c2 - self.z_c1), mul(lens(k.c1), drift(self.z_c1)));
        let th0 = k.ap_r / a[0][1].abs();
        let mut out = vec![];
        let (mut g, mut m, mut f) = ([0.0, self.gun_theta], [0.0, th0], [self.src_r, 0.0]);
        for (z, d, p) in [(0.0, 0.0, 0.0), (self.z_c1, self.z_c1, k.c1), (self.z_c2, self.z_c2 - self.z_c1, c2), (self.z_s, self.z_s - self.z_c2, 0.0)] {
            [g, m, f] = [g, m, f].map(|r| app(lens(p), app(drift(d), r)));
            out.push((z, g, m, f));
        }
        out
    }

    pub fn illuminate(&self, k: &Knobs) -> Illum {
        let a = mul(drift(self.z_c2 - self.z_c1), mul(lens(k.c1), drift(self.z_c1)));
        let lever = a[0][1]; // height at aperture per rad at source
        let th0 = k.ap_r / lever.abs();
        // Stigmator: C2 +/- |q| along the two principal axes.
        let q = k.c2_stig[0].hypot(k.c2_stig[1]);
        let axis = |c2: f64| {
            let s = mul(drift(self.z_s - self.z_c2), mul(lens(c2), a));
            let (m, f) = (app(s, [0.0, th0]), app(s, [self.src_r, 0.0]));
            (m[0].abs() + f[0].abs(), m[1].abs() + f[1].abs(), m[1].hypot(f[1]))
        };
        let ((ra, aa, ma), (rb, ab, mb)) = (axis(k.c2 + q), axis(k.c2 - q));
        let r = (ra * rb).sqrt();
        let s = mul(drift(self.z_s - self.z_c2), mul(lens(k.c2), a));
        let o = [0, 1].map(|i| app(s, [k.gun_shift[i], k.ap_off[i] / lever])); // ray through aperture centre
        let gun = (-(k.gun_tilt[0].powi(2) + k.gun_tilt[1].powi(2)) / self.gun_theta.powi(2)).exp();
        let em = emission(k.heat, k.h_sat, self.i_sat);
        Illum {
            emission: em,
            // A shifted source moves the emission pattern across the condenser aperture (vignetting).
            current: em * (th0 / self.gun_theta).powi(2).min(1.0) * gun * (-((a[0][0] * k.gun_shift[0].hypot(k.gun_shift[1])) / (self.gun_theta * lever.abs())).powi(2)).exp(),
            radius: r,
            ellipse: [ra, rb, 0.5 * k.c2_stig[1].atan2(k.c2_stig[0])],
            center: [o[0][0] + k.shift[0], o[1][0] + k.shift[1]],
            tilt: [o[0][1] + k.tilt[0], o[1][1] + k.tilt[1]],
            alpha: aa.max(ab),
            // Lagrange invariant src_r*th0 over beam radius: angles reaching one point, capped by the cone.
            alpha_s: (0.5 * (ma * mb).sqrt().min(self.src_r * th0 / r)).max(1e-7),
        }
    }
}

/// Imaging column below the specimen (distances from the specimen, m): objective, intermediate, projector, screen.
#[derive(Clone, Copy, Debug)]
pub struct Imager {
    pub f_obj: f64,
    pub z_img1: f64,
    pub z_il: f64,
    pub z_p: f64,
    pub z_scr: f64,
}

impl Default for Imager {
    fn default() -> Self {
        Self { f_obj: 2.0e-3, z_img1: 0.064, z_il: 0.095, z_p: 0.26, z_scr: 0.688 }
    }
}

/// Planes and rays below the specimen. `axial`: scattered ray from the specimen centre (crosses the axis at
/// image planes); `field`: unscattered ray from the field edge (crosses at diffraction planes).
#[derive(Clone, Debug)]
pub struct ImageRays {
    /// (z, axial, field) after each element: specimen, objective, BFP, image 1, IL, projector, screen.
    pub planes: Vec<(f64, [f64; 2], [f64; 2])>,
    /// Objective magnification, IL and projector powers (1/m).
    pub m_obj: f64,
    pub p_il: f64,
    pub p_p: f64,
}

impl Imager {
    /// Thin-lens solution for magnification `mag` (image mode) or camera length `l` (m, `diff`).
    pub fn rays(&self, diff: bool, mag_or_l: f64, theta: f64, field: f64) -> ImageRays {
        // Objective: specimen at u in front of the lens, first image at z_img1.
        let fo = self.f_obj;
        let l = self.z_img1;
        let u = 0.5 * (l - (l * l - 4.0 * l * fo).sqrt());
        let (zo, zb) = (u, u + fo);
        let v1 = self.z_img1 - zo;
        let m_obj = v1 / u;
        // IL objects: first image (image mode) or BFP (diffraction); K = remaining magnification.
        let (zobj, k) = if diff { (zb, mag_or_l / fo) } else { (self.z_img1, mag_or_l / m_obj) };
        let (d1, dd, e) = (self.z_il - zobj, self.z_p - self.z_il, self.z_scr - self.z_p);
        let v = k * d1 * dd / (e + k * d1);
        let (p_il, p_p) = (1.0 / d1 + 1.0 / v, 1.0 / (dd - v) + 1.0 / e);
        let mut planes = vec![];
        let (mut a, mut f, mut z) = ([0.0, theta], [field, 0.0], 0.0);
        for (zz, p) in [(0.0, 0.0), (zo, 1.0 / fo), (zb, 0.0), (self.z_img1, 0.0), (self.z_il, p_il), (self.z_p, p_p), (self.z_scr, 0.0)] {
            [a, f] = [a, f].map(|r| app(lens(p), app(drift(zz - z), r)));
            z = zz;
            planes.push((z, a, f));
        }
        ImageRays { planes, m_obj, p_il, p_p }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn knobs(c2: f64, off: f64) -> Knobs {
        Knobs { heat: 1.0, h_sat: 1.0, c1: 100.0, c2, ap_r: 50e-6, ap_off: [off, 0.0], ..Default::default() }
    }

    #[test]
    fn crossover_focus_minimizes_spot() {
        let g = Geometry::default();
        let f = g.c2_focus(100.0);
        let r = |c2| g.illuminate(&knobs(c2, 0.0)).radius;
        assert!(r(f) < r(f * 0.95) && r(f) < r(f * 1.05));
        assert!(r(f) < 1e-6);
    }

    #[test]
    fn off_center_aperture_walks_beam_when_spreading() {
        // Condenser aperture alignment task: centered aperture -> beam stays put under C2.
        let g = Geometry::default();
        let f = g.c2_focus(100.0);
        let c = |off, c2| g.illuminate(&knobs(c2, off)).center[0];
        assert!((c(0.0, f * 0.9) - c(0.0, f)).abs() < 1e-12);
        assert!((c(20e-6, f * 0.9) - c(20e-6, f)).abs() > 1e-6);
    }

    #[test]
    fn false_peak_below_saturation() {
        let e = |h| emission(h, 1.0, 1.0);
        assert!(e(0.85) > e(0.92) && e(1.1) > e(0.85));
    }

    #[test]
    fn spreading_restores_coherence() {
        // Local divergence is the source seen from one point, not the cone of the whole beam.
        let g = Geometry::default();
        let i = g.illuminate(&knobs(g.c2_focus(100.0) * 0.9, 0.0));
        assert!(i.alpha_s < 0.1 * i.alpha, "{} vs {}", i.alpha_s, i.alpha);
    }

    #[test]
    fn imaging_rays_land_where_they_should() {
        // Image mode: the axial ray returns to the axis on the screen, field ray magnified by `mag`.
        // Diffraction: the field ray (unscattered beam) is focused on the screen, axial lands at L theta.
        let im = Imager::default();
        let r = im.rays(false, 5e4, 1e-2, 1e-7);
        let s = r.planes.last().unwrap();
        assert!(s.1[0].abs() < 1e-9 && (s.2[0].abs() / 1e-7 / 5e4 - 1.0).abs() < 1e-6);
        let d = im.rays(true, 0.3, 1e-2, 1e-7);
        let s = d.planes.last().unwrap();
        assert!(s.2[0].abs() < 1e-9 && (s.1[0].abs() / 3e-3 - 1.0).abs() < 1e-6, "{:?}", s);
    }

    #[test]
    fn gun_shift_walks_beam_with_spot_size() {
        let g = Geometry::default();
        let c = |c1| g.illuminate(&Knobs { c1, gun_shift: [1e-6, 0.0], ..knobs(g.c2_focus(c1), 0.0) }).center[0];
        assert!((c(100.0) - c(120.0)).abs() > 1e-8);
    }

    #[test]
    fn stigmator_makes_ellipse() {
        let g = Geometry::default();
        let i = g.illuminate(&Knobs { c2_stig: [0.5, 0.0], ..knobs(g.c2_focus(100.0) * 0.95, 0.0) });
        assert!(i.ellipse[0] / i.ellipse[1] > 1.2 || i.ellipse[1] / i.ellipse[0] > 1.2);
    }
}
