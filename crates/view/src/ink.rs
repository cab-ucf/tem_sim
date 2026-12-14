//! Ink: text that belongs to objects, not to the screen. egui lays it out offscreen and egui-wgpu
//! rasterises it into the RGBA textures the scene samples (tex 4 = printed atlas, tex 5 = control PC).
use crate::model::{Model, PAD_V, Plate};

/// Where the live FFT shows through the control PC's window (uv of the PC texture; also in scene.wgsl).
pub const FFT_RECT: [f32; 4] = [0.5625, 0.0875, 0.9875, 0.7688];
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, pos2, vec2};
use eframe::egui_wgpu;

pub struct Ink {
    ctx: egui::Context,
    r: egui_wgpu::Renderer,
}

fn c8(c: [f32; 3]) -> Color32 {
    Color32::from_rgb((c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8)
}

impl Ink {
    pub fn new(dev: &wgpu::Device) -> Self {
        Self { ctx: egui::Context::default(), r: egui_wgpu::Renderer::new(dev, crate::gpu::COLOR, Default::default()) }
    }

    /// Repaint a whole texture (transparent background) with `f` drawing in texture pixels.
    /// `events`: pointer input in texture pixels (a ray hitting the object), so widgets on it work.
    pub fn paint(&mut self, dev: &wgpu::Device, q: &wgpu::Queue, tex: &wgpu::Texture, events: Vec<egui::Event>, f: impl FnMut(&mut egui::Ui)) {
        self.paint_level(dev, q, tex, 0, events, f);
    }

    /// Paint mip `level`: the same layout (in level-0 pixels) at 1 / 2^level scale.
    fn paint_level(&mut self, dev: &wgpu::Device, q: &wgpu::Queue, tex: &wgpu::Texture, level: u32, events: Vec<egui::Event>, f: impl FnMut(&mut egui::Ui)) {
        let (w, h) = (tex.width(), tex.height());
        let ppp = 0.5f32.powi(level as i32);
        let raw = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(w as f32, h as f32))), max_texture_side: Some(4096), events, ..Default::default() };
        self.ctx.set_pixels_per_point(ppp);
        let mut f = f;
        let out = self.ctx.run_ui(raw, |ui| f(ui));
        for (id, ds) in &out.textures_delta.set {
            for d in ds {
                self.r.update_texture(dev, q, *id, d);
            }
        }
        let prims = self.ctx.tessellate(out.shapes, ppp);
        let sd = egui_wgpu::ScreenDescriptor { size_in_pixels: [(w >> level).max(1), (h >> level).max(1)], pixels_per_point: ppp };
        let mut enc = dev.create_command_encoder(&Default::default());
        self.r.update_buffers(dev, q, &mut enc, &prims, &sd);
        {
            let view = tex.create_view(&wgpu::TextureViewDescriptor { base_mip_level: level, mip_level_count: Some(1), ..Default::default() });
            let rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ink"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.r.render(&mut rp.forget_lifetime(), &prims, &sd);
        }
        q.submit([enc.finish()]);
        for id in &out.textures_delta.free {
            self.r.free_texture(id);
        }
    }

    /// The printed atlas: control names on both pads, then every nameplate. Painted once.
    pub fn print(&mut self, dev: &wgpu::Device, q: &wgpu::Queue, tex: &wgpu::Texture, m: &Model) {
        let (w, h) = (tex.width() as f32, tex.height() as f32);
        let plates: Vec<Plate> = m.plates.clone();
        let names: Vec<(egui::Pos2, String)> = m.knobs.iter().filter(|k| !k.hidden).map(|k| (pos2(k.uv.x * w, k.uv.y * h), k.def.label.clone().unwrap_or_else(|| k.def.name.clone()))).filter(|n| !n.1.is_empty()).collect();
        // Scales around turning knobs: 11 ticks over 270 degrees, a little outside the skirt.
        let px_m = 0.5 * w / m.pad_w;
        let scales: Vec<(egui::Pos2, f32)> = m.knobs.iter().filter(|k| !k.hidden && m.pad_font >= 1.0 && (k.def.style.is_empty() || k.def.style == "big")).map(|k| (pos2(k.cuv.x * w, k.cuv.y * h), (k.r + 0.004) * px_m)).collect();
        for level in 0..tex.mip_level_count() {
        self.paint_level(dev, q, tex, level, vec![], |ui| {
            let p = ui.painter();
            for (c, r) in &scales {
                for i in 0..11 {
                    let a = (-135.0 + 27.0 * i as f32).to_radians();
                    let d = vec2(a.sin(), -a.cos());
                    let l = if i % 5 == 0 { 0.32 } else { 0.18 } * r;
                    p.line_segment([*c + d * *r, *c + d * (*r + l)], egui::Stroke::new(r * 0.06, c8(m.pad_ink)));
                }
            }
            // Silk-screened panel lettering: ~5 mm cap height (the atlas has ~2560 px per metre of pad).
            let font = FontId::proportional(PAD_V * h / 26.0 * m.pad_font);
            for (at, name) in &names {
                // Keep each name on its own pad (clamp into that half of the atlas).
                let g = p.layout_no_wrap(name.clone(), font.clone(), c8(m.pad_ink));
                let (lo, hi) = if at.x < w / 2.0 { (28.0, w / 2.0 - 28.0) } else { (w / 2.0 + 28.0, w - 28.0) };
                let x = at.x.clamp(lo + g.size().x / 2.0, hi - g.size().x / 2.0);
                p.galley(pos2(x - g.size().x / 2.0, at.y), g, c8(m.pad_ink));
            }
            for pl in &plates {
                let r = Rect::from_min_max(pos2(pl.uv[0] * w, pl.uv[1] * h), pos2(pl.uv[2] * w, pl.uv[3] * h));
                if let Some(bg) = pl.bg {
                    p.rect_filled(r, r.height() * 0.08, c8(bg));
                }
                let lines: Vec<&str> = pl.text.lines().collect();
                let lh = r.height() / (lines.len() as f32 + 0.6);
                for (i, l) in lines.iter().enumerate() {
                    let size = if i == 0 { lh * 0.78 } else { lh * 0.5 };
                    p.text(pos2(r.center().x, r.top() + lh * (i as f32 + 0.8)), Align2::CENTER_CENTER, *l, FontId::proportional(size), c8(pl.ink));
                }
            }
        });
        }
    }
}
