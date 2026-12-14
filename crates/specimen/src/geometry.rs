//! Rigid stage rotation and exact ray lengths through the built-in solids.
use crate::{Shape, Window, dot};

#[derive(Clone, Copy, Debug)]
pub struct Rotation(pub [[f64;3];3]);
impl Default for Rotation { fn default()->Self { Self::new([0.0;2]) } }
impl Rotation {
    /// beta about -y after alpha about x; matches the holder's control signs.
    pub fn new([beta,alpha]:[f64;2])->Self {
        let (sa,ca)=alpha.sin_cos(); let (sb,cb)=beta.sin_cos();
        Self([[cb,-sb*sa,-sb*ca],[0.0,ca,-sa],[sb,cb*sa,cb*ca]])
    }
    pub fn apply(self,p:[f64;3])->[f64;3] { self.0.map(|r|dot(r,p)) }
    pub fn inverse(self,p:[f64;3])->[f64;3] { [0,1,2].map(|i|(0..3).map(|j|self.0[j][i]*p[j]).sum()) }
    /// Map a lab xy ray to its intersection with the specimen's z=0 reference plane.
    pub fn plane(self,p:[f64;2])->[f64;2] {
        let m=self.0; let d=m[0][0]*m[1][1]-m[0][1]*m[1][0];
        [(m[1][1]*p[0]-m[0][1]*p[1])/d,(-m[1][0]*p[0]+m[0][0]*p[1])/d]
    }

    /// Bounds of a rotated box clipped to the viewing prism, avoiding thousands of empty slices.
    pub(crate) fn bounds(self,lo:[f64;3],hi:[f64;3],w:&Window)->Option<([f64;3],[f64;3])> {
        let p:[[_;3];8]=std::array::from_fn(|k|self.apply([0,1,2].map(|d|if k>>d&1==0 {lo[d]} else {hi[d]})));
        let wl=[w.x0,w.y0]; let wh=wl.map(|v|v+w.g.n as f64*w.g.dx);
        let (mut a,mut b)=([f64::INFINITY;3],[f64::NEG_INFINITY;3]);
        let mut add=|p:[f64;3]| {
            if (0..2).all(|d|p[d]>=wl[d]-1e-18 && p[d]<=wh[d]+1e-18) {
                for d in 0..3 { a[d]=a[d].min(p[d]); b[d]=b[d].max(p[d]); }
            }
        };
        for q in p { add(q); }
        for i in 0..8 { for axis in 0..3 { if i>>axis&1==0 {
            let q=p[i|1<<axis]; let d=[0,1,2].map(|k|q[k]-p[i][k]);
            for k in 0..2 { if d[k]!=0.0 { for edge in [wl[k],wh[k]] {
                let t=(edge-p[i][k])/d[k];
                if (0.0..=1.0).contains(&t) { add([0,1,2].map(|k|p[i][k]+t*d[k])); }
            } } }
        } } }
        for x in [wl[0],wh[0]] { for y in [wl[1],wh[1]] {
            for (u,v) in Shape::Box(lo,hi).ray(self.inverse([x,y,0.0]),self.inverse([0.0,0.0,1.0])) {
                add([x,y,u]); add([x,y,v]);
            }
        } }
        (a[2].is_finite() && b[2]>a[2]).then_some((a,b))
    }
}

fn slab(o:f64,d:f64,lo:f64,hi:f64)->(f64,f64) {
    if d.abs()<1e-14 {
        if o>=lo && o<=hi { (f64::NEG_INFINITY,f64::INFINITY) } else { (1.0,0.0) }
    } else { let (a,b)=((lo-o)/d,(hi-o)/d); (a.min(b),a.max(b)) }
}
fn meet(a:(f64,f64),b:(f64,f64))->(f64,f64) { (a.0.max(b.0),a.1.min(b.1)) }
fn quadratic(a:f64,b:f64,c:f64)->(f64,f64) {
    if a<1e-28 { return if c<0.0 { (f64::NEG_INFINITY,f64::INFINITY) } else { (1.0,0.0) }; }
    let d=b*b-a*c;
    if d<=0.0 { (1.0,0.0) } else { ((-b-d.sqrt())/a,(-b+d.sqrt())/a) }
}
impl Shape {
    /// Parameter intervals inside the solid on o+t*d; d is a unit vector.
    pub(crate) fn ray(&self,o:[f64;3],d:[f64;3])->Vec<(f64,f64)> {
        let sphere=|c:[f64;3],r:f64| { let p=[0,1,2].map(|i|o[i]-c[i]); quadratic(1.0,dot(p,d),dot(p,p)-r*r) };
        let mut cut=None;
        let outer=match self {
            Self::Box(lo,hi)=>(0..3).fold((f64::NEG_INFINITY,f64::INFINITY),|r,i|meet(r,slab(o[i],d[i],lo[i],hi[i]))),
            Self::Ball(c,r)=>sphere(*c,*r),
            Self::Shell(c,r,w)=>{ if *r>w/2.0 { cut=Some(sphere(*c,r-w/2.0)); } sphere(*c,r+w/2.0) },
            Self::Tube(c,r,w,z)=>{
                let p=[o[0]-c[0],o[1]-c[1]];
                let disk=|r:f64|quadratic(d[0]*d[0]+d[1]*d[1],p[0]*d[0]+p[1]*d[1],p[0]*p[0]+p[1]*p[1]-r*r);
                if *r>w/2.0 { cut=Some(disk(r-w/2.0)); }
                meet(disk(r+w/2.0),slab(o[2],d[2],z[0],z[1]))
            },
            Self::ClipZ(shape,z)=>return shape.ray(o,d).into_iter().map(|r|meet(r,slab(o[2],d[2],z[0],z[1]))).filter(|&(a,b)|b>a).collect(),
            Self::Half(shape,c,n)=>return shape.ray(o,d).into_iter().map(|r|meet(r,slab((0..3).map(|k|(o[k]-c[k])*n[k]).sum(),dot(d,*n),0.0,f64::INFINITY))).filter(|&(a,b)|b>a).collect(),
            // Holes cut straight through: the ray is in a hole if its midpoint in the film is.
            Self::Holey(shape,r,pitch)=>return shape.ray(o,d).into_iter().filter(|&(a,b)| { let t=(a+b)/2.0; !crate::in_hole(o[0]+t*d[0],o[1]+t*d[1],*r,*pitch) }).collect(),
            Self::Rod(a,b,ri,ro,[na,nb])=>{
                let u=[0,1,2].map(|k|b[k]-a[k]); let l=dot(u,u).sqrt(); let u=u.map(|x|x/l);
                let q=[0,1,2].map(|k|o[k]-a[k]); let (qu,du)=(dot(q,u),dot(d,u));
                let (qp,dp)=([0,1,2].map(|k|q[k]-qu*u[k]),[0,1,2].map(|k|d[k]-du*u[k]));
                let disk=|r:f64|quadratic(dot(dp,dp),dot(qp,dp),dot(qp,qp)-r*r);
                if *ri>0.0 { cut=Some(disk(*ri)); }
                let end=|p:&[f64;3],n:&[f64;3],lo,hi|slab((0..3).map(|k|(o[k]-p[k])*n[k]).sum(),dot(d,*n),lo,hi);
                meet(disk(*ro),meet(end(a,na,0.0,f64::INFINITY),end(b,nb,f64::NEG_INFINITY,0.0)))
            },
        };
        if outer.1<=outer.0 { return vec![]; }
        if let Some(hole)=cut.map(|c|meet(c,outer)).filter(|&(a,b)|b>a) {
            [(outer.0,hole.0),(hole.1,outer.1)].into_iter().filter(|&(a,b)|b>a).collect()
        } else { vec![outer] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hollow_solids_and_sections_keep_vacuum_intervals() {
        // Lengths use arbitrary consistent units; rays cross both walls.
        let shell=Shape::Shell([0.0;3],3.0,2.0);
        assert_eq!(shell.ray([0.0;3],[0.0,0.0,1.0]),vec![(-4.0,-2.0),(2.0,4.0)]);
        let tube=Shape::Tube([0.0;2],3.0,2.0,[-5.0,5.0]);
        assert_eq!(tube.ray([0.0;3],[1.0,0.0,0.0]),vec![(-4.0,-2.0),(2.0,4.0)]);
        assert!(tube.ray([0.0;3],[0.0,0.0,1.0]).is_empty());
        let clipped=Shape::ClipZ(Box::new(shell),[1.0,3.0]);
        assert_eq!(clipped.ray([0.0;3],[0.0,0.0,1.0]),vec![(2.0,3.0)]);
    }
}
