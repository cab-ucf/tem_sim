use std::{fs, io::Write};
use tem_optics::{Fft2, Grid};
use tem_specimen::{Scene, Rotation, Part, Shape, Window, zincblende, multislice, presets};
fn main() -> std::io::Result<()> {
    let g = Grid { n: 64, dx: 0.05e-9 };
    let fft = Fft2::new(g.n);
    let out = std::env::args().nth(1).unwrap();
    fs::create_dir_all(&out)?;
    for (name, stage, beam) in [("carbon",[0.0;2],[0.0;2]),("silicon",[0.0;2],[0.0;2]),("silicon-tilted",[0.2,-0.35],[0.002,-0.003])] {
        let scene=if name=="carbon" { presets::carbon_film(2e-9) } else { Scene {
        parts: vec![Part { shape: Shape::Box([-1e-6, -1e-6, 0.0], [1e-6, 1e-6, 4e-9]), mat: zincblende(14,14,0.5431e-9).zone([1.0,1.0,0.0]) }],
        ..presets::carbon_film(2e-9)
    } };
        let s = scene.render_rotated(&Window { x0: 0.0, y0: 0.0, g }, 0.25e-9, Rotation::new(stage), &fft, None);
        let mut v = fs::File::create(format!("{out}/{name}-potential.f32"))?;
        for slice in &s.v { for &x in slice { v.write_all(&x.to_le_bytes())?; } }
        let wave = multislice(&s, 200e3, beam, &fft);
        let mut w = fs::File::create(format!("{out}/{name}-wave.c64"))?;
        for x in wave { w.write_all(&x.re.to_le_bytes())?; w.write_all(&x.im.to_le_bytes())?; }
    }
    Ok(())
}
