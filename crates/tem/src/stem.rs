//! Independent-atom angular attenuation, averaged over a uniform illumination cone.
//! CDF exp(-N sigma(>theta)) is a removal approximation, not plural-scattering transport.
use std::f64::consts::PI;

pub struct Response { bins: Vec<(f64, Vec<f64>)> }

impl Response {
    /// `sigma(z, q)`: cross-section for scattering beyond q; `tilt`: beam tilt (rad), which moves the illumination
    /// cone across the detector annulus.
    pub fn new(species: &[u8], sigma: impl Fn(u8, f64) -> f64, alpha: f64, inner: f64, outer: f64, tilt: f64) -> Self {
        let disk = |r: f64, q: f64| {
            if r == 0.0 { 0.0 } else if alpha == 0.0 { (q <= r) as u8 as f64 }
            else { super::lens_area(alpha,r,q)/(PI*alpha*alpha) }
        };
        // Cone centre at tilt + scattering angle q, averaged over the scattering azimuth.
        let accept = |q: f64| {
            if tilt == 0.0 { return (disk(outer,q)-disk(inner,q)).clamp(0.0,1.0); }
            (0..32).map(|j| { let f=(j as f64+0.5)*PI/32.0; let d=(tilt*tilt+q*q+2.0*tilt*q*f.cos()).sqrt(); (disk(outer,d)-disk(inner,d)).clamp(0.0,1.0) }).sum::<f64>()/32.0
        };
        // Split at the overlap boundaries; no quadrature error on constant-acceptance intervals.
        let a=alpha+tilt;
        let mut edges=vec![0.0,(inner-a).abs(),inner+a,(outer-a).abs(),outer+a,(inner-alpha).abs(),(outer-alpha).abs()];
        edges.sort_by(f64::total_cmp); edges.dedup();
        let mut nodes=vec![(0.0,accept(0.0))];
        for e in edges.windows(2) {
            if e[0]>=outer+a { break; }
            for j in 0..32 {
                let at=|u:f64| e[0]+(e[1]-e[0])*u/32.0;
                nodes.push((at(j as f64+1.0),accept(at(j as f64+0.5))));
            }
        }
        Self { bins:nodes.into_iter().map(|(q,w)| (w,species.iter().map(|&z| sigma(z,q)).collect())).collect() }
    }

    pub fn signal(&self, column: impl Fn(usize)->f64) -> f64 {
        let (mut previous,mut sum)=(0.0,0.0);
        for (weight,xs) in &self.bins {
            let cumulative=(-xs.iter().enumerate().map(|(i,s)| column(i)*s).sum::<f64>()).exp();
            sum+=weight*(cumulative-previous); previous=cumulative;
        }
        sum
    }

    /// Signal per unit column density of each species, in the thin limit.
    pub fn thin(&self) -> Vec<f64> {
        (0..self.bins[0].1.len()).map(|i| self.bins.iter().scan(0.0,|p,(w,s)| { let d=w*(*p-s[i]); *p=s[i]; Some(d) }).sum()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tem_specimen::sigma_out;
    #[test]
    fn thin_limit_is_the_signal_slope() {
        let r=Response::new(&[6,79],|z,q| sigma_out(z,q,200e3),0.02,0.07,0.2,0.0);
        let t=r.thin();
        for (i,n) in [(0,1e16),(1,1e14)] {
            let s=r.signal(|j| if j==i { n } else { 0.0 });
            assert!((s/(t[i]*n)-1.0).abs()<1e-3,"{s} {}",t[i]*n);
        }
    }
    #[test]
    fn vacuum_cone_and_collimated_annulus_have_correct_limits() {
        for (inner,outer,expected) in [(0.0,0.01,0.04),(0.03,0.07,0.64),(0.07,0.20,0.0)] {
            assert!((Response::new(&[6],|z,q| sigma_out(z,q,200e3),0.05,inner,outer,0.0).signal(|_|0.0)-expected).abs()<1e-12);
        }
        for n in [1e18,1e21,1e23] {
            let (a,b)=(sigma_out(79,0.03,200e3),sigma_out(79,0.07,200e3));
            let expected=(-n*b).exp()-(-n*a).exp();
            let got=Response::new(&[79],|z,q| sigma_out(z,q,200e3),0.0,0.03,0.07,0.0).signal(|_|n);
            assert!((got-expected).abs()<1e-12);
        }
    }
    #[test]
    fn adjacent_detector_rings_partition_the_collected_electrons() {
        for alpha in [0.0,0.01,0.05] {
            let responses=[(0.0,0.03),(0.03,0.07),(0.07,0.20),(0.0,0.20)]
                .map(|(a,b)|Response::new(&[6,79],|z,q| sigma_out(z,q,200e3),alpha,a,b,0.0));
            for density in [0.0,1e20,1e22,1e24] {
                let p=responses.each_ref().map(|r|r.signal(|i|density/(i+1) as f64));
                assert!(p.iter().all(|&p|(0.0..=1.0+1e-12).contains(&p)));
                assert!((p[0]+p[1]+p[2]-p[3]).abs()<0.0005,"{alpha}: {p:?}");
            }
        }
    }

    #[test]
    fn beam_tilt_moves_the_bright_field_disk_onto_the_annulus() {
        // 10 mrad cone, BF detector 0-10 mrad: in vacuum it collects everything; tilted 6 mrad, part of the disk
        // falls outside it (onto the ADF annulus).
        let bf=|t: f64| Response::new(&[6],|z,q| sigma_out(z,q,200e3),0.01,0.0,0.01,t).signal(|_|0.0);
        let adf=|t: f64| Response::new(&[6],|z,q| sigma_out(z,q,200e3),0.01,0.01,0.03,t).signal(|_|0.0);
        assert!((bf(0.0)-1.0).abs()<1e-9 && adf(0.0).abs()<1e-9);
        assert!(bf(0.006)<0.8 && adf(0.006)>0.2 && (bf(0.006)+adf(0.006)-1.0).abs()<0.02, "{} {}", bf(0.006), adf(0.006));
    }
}
