//! Baked ambient occlusion: the opaque model is voxelised, then every cell of a coarse volume
//! measures how far it sees along 16 directions (from the free side of any surface it straddles).
//! The shader samples it just off each surface, so corners, the enclosure's interior and the floor
//! under furniture darken as they do in a room.
use crate::model::{Model, Role};
use glam::{IVec3, Vec3};

const FINE: f32 = 0.05;
const CELL: f32 = 0.1;
/// Directions per cell (a Fibonacci sphere).
const DIRS: usize = 16;
const REACH: f32 = 0.8;

pub struct Ao {
    pub lo: Vec3,
    pub dims: [u32; 3],
    pub data: Vec<u8>,
}

pub const STEP: f32 = CELL;

pub fn bake(m: &Model) -> Ao {
    let tris: Vec<[Vec3; 3]> = m.objs.iter()
        .filter(|o| o.color[3] >= 1.0 && o.tex == 0 && !matches!(o.role, Role::Operator(_)))
        .flat_map(|o| m.verts[o.range.0 as usize..][..o.range.1 as usize].chunks_exact(3))
        .map(|t| [0, 1, 2].map(|i| Vec3::from(t[i].p)))
        .collect();
    let (lo, hi) = tris.iter().flatten().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
    let (lo, hi) = (lo - CELL, hi + CELL);
    let n = ((hi - lo) / FINE).ceil().as_ivec3();
    let mut solid = vec![false; (n.x * n.y * n.z) as usize];
    let at = |q: IVec3| (q.cmpge(IVec3::ZERO).all() && q.cmplt(n).all()).then(|| (q.x + n.x * (q.y + n.y * q.z)) as usize);
    for [a, b, c] in &tris {
        let k = ((a.distance(*b).max(b.distance(*c)).max(c.distance(*a)) / FINE * 1.5).ceil() as usize).max(1);
        for i in 0..=k {
            for j in 0..=k - i {
                let p = *a + (*b - *a) * (i as f32 / k as f32) + (*c - *a) * (j as f32 / k as f32);
                if let Some(x) = at(((p - lo) / FINE).as_ivec3()) {
                    solid[x] = true;
                }
            }
        }
    }
    let gold = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    let dirs: Vec<Vec3> = (0..DIRS).map(|i| {
        let y = 1.0 - 2.0 * (i as f32 + 0.5) / DIRS as f32;
        let r = (1.0 - y * y).sqrt();
        Vec3::new(r * (gold * i as f32).cos(), y, r * (gold * i as f32).sin())
    }).collect();
    let d = ((hi - lo) / CELL).ceil().as_uvec3();
    let mut data = Vec::with_capacity((d.x * d.y * d.z) as usize);
    for z in 0..d.z {
        for y in 0..d.y {
            for x in 0..d.x {
                let o = lo + (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * CELL;
                let seen: f32 = dirs.iter().map(|v| {
                    let hit = |t: f32| at(((o + *v * t - lo) / FINE).as_ivec3()).is_some_and(|i| solid[i]);
                    let (mut t, mut s) = (0.0, 0.0);
                    while s < REACH && hit(s) {
                        s += FINE;
                    }
                    while t < REACH && !hit(s + t) {
                        t += FINE;
                    }
                    t.min(REACH) / REACH
                }).sum();
                data.push((seen / DIRS as f32 * 255.0) as u8);
            }
        }
    }
    Ao { lo, dims: d.into(), data }
}
