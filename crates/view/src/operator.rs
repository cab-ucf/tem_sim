//! Anatomical rig with fitted contact poses and deliberate reach / grasp / release phases.
use crate::model::{Knob, Model, Obj, Part, Role, Vertex};
use glam::{Mat3, Mat4, Quat, Vec3};
use serde::Deserialize;

#[derive(Deserialize)]
struct Bone { parent: i32, head: [f32; 3], tail: [f32; 3] }
#[derive(Deserialize)]
struct Rig { bone: Vec<Bone> }
#[derive(Deserialize)]
struct Grip { center: [f32; 3], angles: [f32; 21], #[serde(default)] pitch: f32,
    #[serde(default)] pad: [f32;3], #[serde(default)] press: f32 }
#[derive(Deserialize)]
struct Grips { button: Grip, ball: Grip }

#[derive(Clone, Copy)]
struct Pose { p: Vec3, q: Quat, fingers: [f32; 21] }
impl Pose {
    fn mix(self, b: Self, t: f32) -> Self { Self { p: self.p.lerp(b.p,t), q: self.q.slerp(b.q,t), fingers: std::array::from_fn(|i| self.fingers[i] + (b.fingers[i]-self.fingers[i])*t) } }
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase { Rest, Reach, Close, Hold, Open, Reset, Return }
struct Hand { pose: Pose, from: Pose, to: Pose, phase: Phase, start: f64, duration: f32, lift: f32,
    knob: Option<usize>, anchor: f32, turn: f32, pulse: f64, stamp: f64, axis: Vec3 }
impl Hand {
    fn new(pose: Pose) -> Self { Self { pose, from: pose, to: pose, phase: Phase::Rest, start: 0.0, duration: 1.0, lift: 0.0, knob: None, anchor: 0.0, turn: 0.0, pulse: -10.0, stamp: -10.0, axis: Vec3::X } }
    fn go(&mut self, phase: Phase, to: Pose, duration: f32, lift: f32, now: f64) {
        self.from=self.pose; self.to=to; self.phase=phase; self.start=now; self.duration=duration; self.lift=lift;
    }
}
/// Knobs turn under one fingertip on the cap; buttons and the trackball have their own grips.
fn fingertip(k: &Knob) -> bool { !k.def.toggle && k.def.style != "ball" }
const RELAX: [f32;21] = [0.12,0.18,0.12,0., 0.10,0.15,0.10,0., 0.18,0.25,0.16,0., 0.24,0.32,0.20,0., 0.30,0.40,0.26,0., -0.30];
fn side(i: usize) -> f32 { if i == 0 { -1.0 } else { 1.0 } }
fn rest(i: usize) -> Pose { Pose { p: Vec3::new(side(i)*0.43, 0.755, 0.94), q: Quat::from_rotation_z(std::f32::consts::PI), fingers: RELAX } }
fn ease(t: f32) -> f32 { let t=t.clamp(0.0,1.0); t*t*t*(10.0+t*(-15.0+6.0*t)) }
fn basis(axis: Vec3, up: Vec3) -> Mat3 {
    let z=axis.normalize_or(Vec3::Z);
    let x=up.cross(z).normalize_or(Vec3::X.cross(z).normalize_or(Vec3::Z));
    Mat3::from_cols(x,z.cross(x),z)
}

pub struct Operator {
    rig: Rig, grips: Grips,
    pub matrices: Vec<Mat4>, pub enabled: bool,
    hands: [Hand;2], requests: [Option<(usize,f64)>;2], side: Vec<usize>,
    pub roll_axes: Vec<Vec3>, pub balls: Vec<Quat>, pub angles: Vec<f32>, pub pressed: Vec<f32>, pub torso: Vec3, clock: f64,
    /// Console frame (the operator sits where the room puts the desk; poses are console-local),
    /// its rotation, and each knob's centre and axis in it.
    frame: Mat4, q: Quat, local: Vec<(Vec3, Vec3)>, hidden: Vec<bool>,
}

impl Operator {
    pub fn attach(m: &mut Model) -> Self {
        let rig: Rig = toml::from_str(include_str!("../assets/arm.toml")).expect("embedded arm rig");
        let count = rig.bone.len();
        let part = m.parts.len();
        m.parts.push(Part { name: "Operator".into(), info: String::new(), ctl: String::new(), reference: 0.0, lit: 0.0, glow: [0.0; 3], y: 0.0, column: false, wall: false, cover: false, lo: Vec3::ZERO, hi: Vec3::ZERO, lifts: false });
        let mut vertices = Vec::new();
        for hand in 0..2 {
            let base = m.objs.len() as u32;
            for i in 0..count {
                m.objs.push(Obj { part, color: if i < 4 { [0.40, 0.43, 0.40, 1.0] } else { [0.42, 0.245, 0.16, 1.0] }, metal: 0.0, rough: 0.7, pattern: if i < 4 { 11 } else { 10 }, tex: 0, cut: false, role: Role::Operator(hand * count + i), range: (0, 0) });
            }
            let mirror = if hand == 0 { -1.0 } else { 1.0 };
            for tri in include_bytes!("../assets/arm.bin").chunks_exact(44 * 3) {
                let sleeve = tri.chunks_exact(44).map(|b| f32::from_le_bytes(b[8..12].try_into().unwrap())).sum::<f32>() / 3.0 > 0.095;
                let mut t = Vec::new();
                for b in tri.chunks_exact(44) {
                    let f = |i: usize| f32::from_le_bytes(b[i..i+4].try_into().unwrap());
                    t.push(Vertex { p: [mirror * f(0), f(4), f(8)], n: [mirror * f(12), f(16), f(20)], uv: [0.0; 2], id: base + if sleeve { 0 } else { 4 },
                        joints: std::array::from_fn(|i| base + b[24+i] as u32), weights: std::array::from_fn(|i| f(28+4*i)) });
                }
                if hand == 0 { t.swap(1, 2); }
                vertices.extend(t);
            }
        }
        for o in &mut m.objs {
            if o.color[3] < 1.0 { o.range.0 += vertices.len() as u32; }
        }
        let at = m.n_opaque as usize;
        m.n_opaque += vertices.len() as u32;
        m.verts.splice(at..at, vertices);
        let grips: Grips = toml::from_str(include_str!("../assets/grips.toml")).expect("embedded grips");
        let (frame, q) = (m.console, Quat::from_mat4(&m.console));
        let local: Vec<(Vec3, Vec3)> = m.knobs.iter().map(|k| (frame.inverse().transform_point3(k.c), q.inverse() * k.axis)).collect();
        let hands = std::array::from_fn(|i| Hand::new(rest(i)));
        Self { rig, grips, matrices: vec![Mat4::ZERO; count * 2], enabled: true, hands,
            requests: [None; 2], side: m.knobs.iter().zip(&local).map(|(k, l)| usize::from(if k.def.pad.is_empty() { l.0.x >= 0.0 } else { k.def.pad == "R" })).collect(),
            roll_axes: vec![Vec3::X; m.knobs.len()], balls: vec![Quat::IDENTITY; m.knobs.len()], angles: vec![0.0; m.knobs.len()], pressed: vec![0.0; m.knobs.len()], torso: Vec3::ZERO, clock: 0.0, frame, q, local, hidden: m.knobs.iter().map(|k| k.hidden).collect() }
    }

    pub fn touch(&mut self, knob: usize) { if !self.hidden[knob] { self.requests[self.side[knob]]=Some((knob,self.clock)); } }

    fn contact(&self, k: &Knob, ki: usize, hand: usize, turn: f32) -> Pose {
        let (c, axis) = self.local[ki];
        let mirror=Vec3::new(side(hand),1.0,1.0);
        let base=Quat::from_mat3(&Mat3::from_cols(-Vec3::X,-axis,Vec3::X.cross(axis)));
        if fingertip(k) {
            // Friction contact on the cap: one finger traces a small circle while the
            // wrist keeps its orientation. Finger spread shares the lateral motion.
            let grip=&self.grips.button;
            let q=base*Quat::from_rotation_x(grip.pitch);
            let mut fingers=grip.angles;
            fingers[7]+=0.10*turn.sin(); fingers[4]+=0.05*(1.0-turn.cos());
            let center=self.rig.fingers(&fingers)[14].transform_point3(grip.pad.into())*mirror;
            let radial=Quat::from_axis_angle(axis,turn)*Vec3::X*(side(hand)*k.r*0.60);
            return Pose { p:c+axis*(k.height/2.0)+radial-q*center, q, fingers };
        }
        let grip=if k.def.toggle { &self.grips.button } else { &self.grips.ball };
        let (q,center)=(base*Quat::from_rotation_x(grip.pitch),mirror*Vec3::from(grip.center));
        if k.def.toggle { return Pose { p:c+axis*(k.height/2.0)-q*center, q, fingers:grip.angles }; }
        let roll=Quat::from_axis_angle(self.q.inverse()*self.hands[hand].axis,turn); let q=roll*q;
        Pose { p:c+axis*(0.004-k.height/2.0)+roll*axis*k.r-q*center, q, fingers:grip.angles }
    }

    pub fn update(&mut self, knobs: &[Knob], held: Option<usize>, target_angles: &[f32], dt: f32, visible: bool) {
        // A stalled browser may slow an animation, but must not teleport a limb.
        let dt=dt.clamp(0.0,0.05); self.clock+=dt as f64; let now=self.clock;
        if let Some(k)=held { self.touch(k); }
        self.pressed.fill(0.0);
        if !visible || !self.enabled {
            self.matrices.fill(Mat4::ZERO);
            for (k,a) in target_angles.iter().enumerate() { self.balls[k]=(Quat::from_axis_angle(self.roll_axes[k],self.angles[k]-a)*self.balls[k]).normalize(); }
            self.angles.copy_from_slice(target_angles);
            self.hands=std::array::from_fn(|i| Hand::new(rest(i))); self.requests=[None;2]; self.torso=self.torso.lerp(Vec3::ZERO,1.0-(-dt*7.0).exp()); return;
        }
        // The dial shows the control at once; the hand follows it, never the other way round.
        for (k,a) in target_angles.iter().enumerate() {
            self.balls[k]=(Quat::from_axis_angle(self.roll_axes[k],self.angles[k]-a)*self.balls[k]).normalize(); self.angles[k]=*a;
        }
        for i in 0..2 {
            if let Some((k,t))=self.requests[i] {
                let h=&self.hands[i];
                let hold=if knobs[k].def.toggle { 0.25 } else { 0.6 };
                if h.phase==Phase::Hold && h.knob==Some(k) && held!=Some(k) && now-t.max(h.start)>hold { self.requests[i]=None; }
            }
            let desired=self.requests[i].map(|(k,_)| k);
            let phase=self.hands[i].phase;
            if phase!=Phase::Rest && phase!=Phase::Hold {
                let h=&mut self.hands[i]; let u=((now-h.start) as f32/h.duration).clamp(0.0,1.0);
                h.pose=h.from.mix(h.to,ease(u)); h.pose.p.y+=h.lift*64.0*u*u*u*(1.0-u)*(1.0-u)*(1.0-u);
                if u>=1.0 {
                    match phase {
                        Phase::Reach | Phase::Reset => {
                            let k=self.hands[i].knob.unwrap(); let to=self.contact(&knobs[k],k,i,0.0);
                            self.hands[i].go(Phase::Close,to,0.05,0.0,now);
                        }
                        Phase::Close => { let h=&mut self.hands[i]; h.phase=Phase::Hold; h.start=now; h.anchor=self.angles[h.knob.unwrap()]; h.turn=0.0; h.axis=self.roll_axes[h.knob.unwrap()]; h.stamp=-10.0; }
                        Phase::Open => {
                            if desired==self.hands[i].knob && desired.is_some() {
                                let k=desired.unwrap(); let tip=fingertip(&knobs[k]);
                                let mut to=self.contact(&knobs[k],k,i,0.0); to.p+=self.local[k].1*if tip { 0.012 } else { 0.035 };
                                if !tip { to.fingers=RELAX; }
                                self.hands[i].anchor=self.angles[k]; self.hands[i].turn=0.0; self.hands[i].go(Phase::Reset,to,0.10,0.008,now);
                            } else { self.hands[i].phase=Phase::Rest; self.hands[i].knob=None; }
                        }
                        Phase::Return => self.hands[i].phase=Phase::Rest,
                        _=>{}
                    }
                }
            }
            match self.hands[i].phase {
                Phase::Rest => {
                    if let Some(k)=desired {
                        let ball=knobs[k].def.style=="ball";
                        self.hands[i].axis=self.roll_axes[k];
                        let mut to=self.contact(&knobs[k],k,i,0.0); to.p+=self.local[k].1*if ball { 0.040 } else { 0.012 };
                        if ball { to.fingers=RELAX; }
                        let duration=(0.12+(to.p-self.hands[i].pose.p).length()*0.55).clamp(0.12,0.40);
                        self.hands[i].knob=Some(k); self.hands[i].anchor=self.angles[k]; self.hands[i].turn=0.0;
                        self.hands[i].go(Phase::Reach,to,duration,if ball { 0.060 } else { 0.025 },now);
                    } else if self.hands[i].pose.p.distance(rest(i).p)>0.001 { self.hands[i].go(Phase::Return,rest(i),0.30,0.025,now); }
                }
                Phase::Hold => {
                    let k=self.hands[i].knob.unwrap(); let kn=&knobs[k];
                    let travel=(self.angles[k]-self.hands[i].anchor).abs();
                    let ball=kn.def.style=="ball";
                    let regrip=ball && (travel>=0.54 || self.hands[i].axis!=self.roll_axes[k]);
                    if desired!=Some(k) || regrip {
                        let mut to=self.hands[i].pose; to.p+=self.local[k].1*if ball { 0.035 } else { 0.018 };
                        if !kn.def.toggle { to.fingers=RELAX; }
                        self.hands[i].go(Phase::Open,to,0.07,0.0,now);
                    } else {
                        let h=&mut self.hands[i];
                        let d=self.angles[k]-h.anchor; let target=-if ball { d.clamp(-0.55,0.55) } else { d };
                        h.turn+=((target-h.turn)*(1.0-(-dt*30.0).exp())).clamp(-25.0*dt,25.0*dt);
                        let turn=h.turn;
                        self.hands[i].pose=self.contact(kn,k,i,turn);
                        if kn.def.toggle {
                            let stamp=self.requests[i].unwrap().1;
                            if stamp!=self.hands[i].stamp { self.hands[i].pulse=now; self.hands[i].stamp=stamp; }
                            let u=((now-self.hands[i].pulse)/0.14) as f32;
                            if u<1.0 {
                                let stroke=(std::f32::consts::PI*u).sin().max(0.0);
                                self.hands[i].pose.fingers[4]+=self.grips.button.press*stroke;
                                let tip=self.rig.fingers(&self.hands[i].pose.fingers)[14].transform_point3(self.grips.button.pad.into());
                                let delta=(tip-Vec3::from(self.grips.button.center))*Vec3::new(side(i),1.0,1.0);
                                self.pressed[k]=-(self.hands[i].pose.q*delta).dot(self.local[k].1);
                            }
                        }
                    }
                }
                _=>{}
            }
        }
        // One torso anchor shared by both shoulders, moving slowly for distant controls.
        let mut lean=Vec3::ZERO;
        for i in 0..2 {
            if let Some(k)=self.hands[i].knob {
                let p=self.contact(&knobs[k],k,i,0.0).p;
                lean.z=lean.z.min((p.z-0.75).min(0.0));
                lean.x+=(p.x-side(i)*0.46).clamp(-0.08,0.08)*0.5;
            }
        }
        self.torso=self.torso.lerp(lean,1.0-(-dt*12.0).exp());
        for i in 0..2 { self.skin(i); }
    }

    fn skin(&mut self, hand: usize) {
        let mirror=Vec3::new(side(hand),1.0,1.0);
        let h=|i:usize| Vec3::from(self.rig.bone[i].head)*mirror;
        let upper=h(2).distance(h(0)); let lower=h(2).length();
        let shoulder=Vec3::new(side(hand)*0.30,0.97,1.07)+self.torso;
        let mut pose=self.hands[hand].pose;
        let d=pose.p-shoulder; pose.p=shoulder+d.normalize_or(Vec3::Z)*d.length().clamp((upper-lower).abs()+0.015,(upper+lower)*0.98);
        let elbow=elbow(shoulder,pose.p,upper,lower,Vec3::new(side(hand)*0.6,-1.0,0.25));
        let orient=|a:Vec3,b:Vec3,rest:Vec3,up:Vec3| Quat::from_mat3(&(basis(b-a,up)*basis(rest,Vec3::Y).transpose()));
        let uq=orient(shoulder,elbow,h(2)-h(0),-Vec3::Y);
        let neutral=orient(elbow,pose.p,-h(2),-Vec3::Y);
        let palm=orient(elbow,pose.p,-h(2),pose.q*Vec3::Y);
        let tr=|q:Quat,at:Vec3,origin:Vec3| Mat4::from_rotation_translation(q,at)*Mat4::from_translation(-origin);
        let s=Mat4::from_scale(mirror); let w=Mat4::from_rotation_translation(pose.q,pose.p);
        let fingers=self.rig.fingers(&pose.fingers);
        let count=self.rig.bone.len(); let m=&mut self.matrices[hand*count..(hand+1)*count];
        for i in 0..count {
            m[i]=match i {
                0|1=>tr(uq,shoulder,h(0)),
                2=>tr(neutral.slerp(palm,0.25),elbow,h(2)),
                3=>tr(neutral.slerp(palm,0.80),elbow.lerp(pose.p,0.5),h(3)),
                _=>w*s*fingers[i]*s,
            };
            m[i]=self.frame*m[i];
        }
    }
}

impl Rig {
    fn fingers(&self,a:&[f32;21])->Vec<Mat4> {
        let mut m=vec![Mat4::IDENTITY;self.bone.len()];
        for i in 9..self.bone.len() {
            let b=&self.bone[i]; let head=Vec3::from(b.head); let dir=Vec3::from(b.tail)-head;
            let (f,j)=((i-9)/3,(i-9)%3); let axis=dir.cross(Vec3::Y).normalize();
            let mut q=Quat::from_axis_angle(axis,a[f*4+j]);
            if j==0 { q=Quat::from_rotation_y(a[f*4+3])*q; }
            if i==9 { q=Quat::from_axis_angle(dir.normalize(),a[20])*q; }
            m[i]=m[b.parent as usize]*Mat4::from_translation(head)*Mat4::from_quat(q)*Mat4::from_translation(-head);
        }
        m
    }
}

fn elbow(shoulder:Vec3,wrist:Vec3,upper:f32,lower:f32,hint:Vec3)->Vec3 {
    let d=wrist-shoulder; let distance=d.length().clamp((upper-lower).abs()+1e-4,upper+lower-1e-4);
    let axis=d.normalize_or(Vec3::Z); let along=(upper*upper-lower*lower+distance*distance)/(2.0*distance);
    let bend=(hint-axis*hint.dot(axis)).normalize_or(Vec3::X);
    shoulder+axis*along+bend*(upper*upper-along*along).max(0.0).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fitted_contacts_reach_controls_without_stretching() {
        let mut m=crate::audit::model(); let mut o=Operator::attach(&mut m); let angles=vec![0.0;m.knobs.len()];
        for k in 0..m.knobs.len() {
            o.update(&m.knobs,None,&angles,0.0,false);
            for _ in 0..65 { o.update(&m.knobs,Some(k),&angles,1.0/60.0,true); }
            let hand=o.side[k]; let count=o.rig.bone.len(); let h=&o.hands[hand];
            assert_eq!(h.phase,Phase::Hold,"{}",m.knobs[k].def.name);
            let actual=o.matrices[hand*count+4].transform_point3(Vec3::ZERO);
            assert!(actual.distance(h.pose.p)<0.001,"{}: wrist misses target by {} mm",m.knobs[k].def.name,actual.distance(h.pose.p)*1000.0);
            if !m.knobs[k].def.toggle && m.knobs[k].def.style!="ball" {
                let kn=&m.knobs[k]; let tip=o.matrices[hand*count+14].transform_point3(Vec3::from(o.grips.button.pad)*Vec3::new(side(hand),1.0,1.0));
                let d=tip-kn.c; let axial=d.dot(kn.axis);
                assert!((axial-kn.height/2.0).abs()<0.0002,"{}: fingertip off the cap by {} mm",kn.def.name,(axial-kn.height/2.0)*1000.0);
            }
        }
    }
    #[test]
    fn knobs_turn_under_a_fingertip_and_show_the_control_at_once() {
        let mut m=crate::audit::model(); let mut o=Operator::attach(&mut m); let mut angles=vec![0.0;m.knobs.len()];
        let targets=[m.knobs.iter().position(|k|k.c.x<0.0 && !k.def.toggle && k.def.style.is_empty()).unwrap(),
            m.knobs.iter().position(|k|k.def.ctl=="obj.focus").unwrap()];
        for k in targets {
            o.update(&m.knobs,None,&angles,0.0,false); let hand=o.side[k];
            let mut previous=o.hands[hand].pose;
            for frame in 0..400 {
                if frame==20 { angles[k]=7.0; }
                if frame==200 { angles[k]=-1.4; }
                o.update(&m.knobs,Some(k),&angles,1.0/60.0,true);
                let h=&o.hands[hand];
                assert_eq!(o.angles[k],angles[k],"dial waits for the hand");
                // A quick reach peaks near 3 m/s (5 cm per 60 Hz frame); faster would read as a jump.
                assert!(h.pose.p.distance(previous.p)<0.05,"wrist jumped {} mm in {:?} at frame {frame}",h.pose.p.distance(previous.p)*1e3,h.phase);
                assert!(h.pose.q.angle_between(previous.q)<0.20,"wrist orientation snapped");
                if h.phase==Phase::Hold {
                    let tip=o.matrices[hand*o.rig.bone.len()+14].transform_point3(Vec3::from(o.grips.button.pad)*Vec3::new(side(hand),1.0,1.0));
                    let kn=&m.knobs[k]; let d=tip-kn.c;
                    assert!((d.dot(kn.axis)-kn.height/2.0).abs()<0.0002,"finger lost cap contact");
                    assert!(((d-kn.axis*d.dot(kn.axis)).length()-kn.r*0.60).abs()<0.0002,"finger left its circular path");
                }
                previous=h.pose;
            }
            assert_eq!(o.hands[hand].phase,Phase::Hold,"hand reaches the knob");
            for _ in 0..240 { o.update(&m.knobs,None,&angles,1.0/60.0,true); }
            assert_eq!(o.hands[hand].phase,Phase::Rest);
            assert!(o.hands[hand].pose.p.distance(rest(hand).p)<1e-5);
        }
    }
    #[test]
    fn button_stroke_comes_from_the_finger_with_a_low_stationary_wrist() {
        let mut m=crate::audit::model(); let mut o=Operator::attach(&mut m); let angles=vec![0.0;m.knobs.len()];
        for k in 0..m.knobs.len() {
            let kn=&m.knobs[k]; if !kn.def.toggle { continue; }
            o.update(&m.knobs,None,&angles,0.0,false); o.touch(k);
            let hand=o.side[k]; let mut held:Option<Pose>=None; let mut peak:f32=0.0;
            for _ in 0..90 {
                o.update(&m.knobs,None,&angles,1.0/60.0,true);
                let h=&o.hands[hand]; if h.phase!=Phase::Hold { continue; }
                if let Some(p)=held {
                    assert!(p.p.distance(h.pose.p)<1e-6,"button press raised the wrist");
                    assert!(p.q.angle_between(h.pose.q)<0.001,"button press bent the wrist");
                } else { held=Some(h.pose); }
                assert!(h.pose.p.y-kn.c.y<0.085,"button approach is too high");
                let tip=o.matrices[hand*o.rig.bone.len()+14].transform_point3(Vec3::from(o.grips.button.pad)*Vec3::new(side(hand),1.0,1.0));
                let gap=(tip-kn.c).dot(kn.axis)-(kn.height/2.0-o.pressed[k]);
                assert!(gap.abs()<0.0002,"button separates from fingertip");
                peak=peak.max(o.pressed[k]);
            }
            assert!(peak>0.0024 && peak<=0.00251,"button did not complete its 2.5 mm stroke");
        }
    }
}
