//! wgpu renderer: the whole room is one vertex buffer and two draws (opaque, then glass).
//! Renders offscreen (MSAA + depth) into a texture that egui composites under the overlay.
use crate::model::{Model, Vertex};
use eframe::egui;
use eframe::egui_wgpu::RenderState;
use eframe::wgpu::{self, util::DeviceExt};

/// Texels (RGBA32F) per object row: 4 transform columns, colour, glow, material.
pub const OBJ_W: u32 = 8;
pub const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// The internal target egui composites: plain Unorm, the shader writes encoded colour (egui takes textures as
/// already encoded, and WebGL2 cannot view one texture in two formats). Headset swapchains stay COLOR.
const TARGET: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Globals {
    pub vp: [[f32; 4]; 4],
    pub eye: [f32; 4],
    pub cut: [f32; 4],
    /// Key light view-projection (shadow map).
    pub light: [[f32; 4]; 4],
    /// Room lighting: key colour + haze, sky ambient + exposure, ground ambient + panels, key direction.
    pub tone: [[f32; 4]; 4],
    /// Ambient occlusion volume: lowest corner, cell size (filled in by `Gpu`).
    pub ao: [f32; 4],
    /// Ceiling panels: centre, then half extents; a zero extent ends the list (filled in by `Gpu`).
    pub lamps: [[f32; 4]; 2 * LAMPS],
}

pub const LAMPS: usize = 8;

const SHADOW: u32 = 2048;
/// Ink textures (px): printed atlas, control PC screen.
pub const INK_ATLAS: [u32; 2] = [2048, 2048];
pub const INK_SCREEN: [u32; 2] = [1024, 640];
pub const INK_MIPS: u32 = 5;

struct Target {
    size: [u32; 2],
    msaa: Option<wgpu::TextureView>,
    depth: wgpu::TextureView,
    fmt: wgpu::TextureFormat,
    view: wgpu::TextureView,
    #[allow(dead_code)]
    tex: wgpu::Texture,
}

pub struct Gpu {
    shadow: wgpu::RenderPipeline,
    shadow_view: wgpu::TextureView,
    shadow_bind: wgpu::BindGroup,
    /// [opaque, glass] for the internal TARGET (shader-encoded) and for COLOR swapchains.
    pipes: [[wgpu::RenderPipeline; 2]; 2],
    vbuf: wgpu::Buffer,
    n: [u32; 2],
    ubuf: wgpu::Buffer,
    objs: wgpu::Texture,
    imgs: [wgpu::Texture; 3],
    /// Printed text (console engraving, nameplates) and the control PC's screen, RGBA, painted by `ink`.
    pub ink: [wgpu::Texture; 2],
    bind: wgpu::BindGroup,
    ao: [f32; 4],
    lamps: [[f32; 4]; 2 * LAMPS],
    samples: u32,
    /// Object table the shadow map was drawn with.
    last: Vec<[f32; 4]>,
    target: Option<Target>,
    tex: Option<egui::TextureId>,
}

fn texture(dev: &wgpu::Device, size: [u32; 2], format: wgpu::TextureFormat, samples: u32, usage: wgpu::TextureUsages) -> wgpu::Texture {
    dev.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

fn write(q: &wgpu::Queue, t: &wgpu::Texture, data: &[u8], w: u32, h: u32, bpp: u32) {
    q.write_texture(
        wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * bpp), rows_per_image: None },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
}

fn lamps(m: &Model) -> [[f32; 4]; 2 * LAMPS] {
    let mut out = [[0.0; 4]; 2 * LAMPS];
    for (o, p) in out.chunks_exact_mut(2).zip(m.parts.iter().filter(|p| p.name == "Ceiling light")) {
        o[0] = ((p.lo + p.hi) / 2.0).extend(0.0).into();
        o[1] = ((p.hi - p.lo) / 2.0).extend(0.0).into();
    }
    out
}

impl Gpu {
    pub fn new(dev: &wgpu::Device, q: &wgpu::Queue, adapter: &wgpu::Adapter, m: &Model, n_img: u32) -> Self {
        let shader = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("scene"), source: wgpu::ShaderSource::Wgsl(include_str!("scene.wgsl").into()) });
        let vbuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&m.verts), usage: wgpu::BufferUsages::VERTEX });
        let ubuf = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: size_of::<Globals>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let sampled = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let objs = texture(dev, [OBJ_W, m.objs.len() as u32], wgpu::TextureFormat::Rgba32Float, 1, sampled);
        let imgs = [0; 3].map(|_| texture(dev, [n_img; 2], wgpu::TextureFormat::R8Unorm, 1, sampled));
        // The printed atlas is mipmapped (painted per level by `ink`) so lettering does not shimmer at a distance.
        let ink = [(INK_ATLAS, INK_MIPS), (INK_SCREEN, 1)].map(|(sz, mips)| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: sz[0], height: sz[1], depth_or_array_layers: 1 },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: COLOR,
                usage: sampled | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
        });
        let a = crate::ao::bake(m);
        let ao = dev.create_texture_with_data(q, &wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: a.dims[0], height: a.dims[1], depth_or_array_layers: a.dims[2] },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R8Unorm,
            usage: sampled,
            view_formats: &[],
        }, Default::default(), &a.data);
        let smp = dev.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::MipmapFilterMode::Linear, anisotropy_clamp: 4, ..Default::default() });
        let tex = |filterable| wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false };
        let (vf, f) = (wgpu::ShaderStages::VERTEX_FRAGMENT, wgpu::ShaderStages::FRAGMENT);
        let entries = [
            (vf, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
            (wgpu::ShaderStages::VERTEX, tex(false)),
            (f, tex(true)),
            (f, tex(true)),
            (f, tex(true)),
            (f, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            (f, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
            (f, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
            (f, tex(true)),
            (f, tex(true)),
            (f, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }),
        ];
        let entries: Vec<_> = entries.into_iter().enumerate().map(|(i, (visibility, ty))| wgpu::BindGroupLayoutEntry { binding: i as u32, visibility, ty, count: None }).collect();
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
        let slayout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries[..2] });
        let shadow_tex = texture(dev, [SHADOW; 2], DEPTH, 1, wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);
        let shadow_view = shadow_tex.create_view(&Default::default());
        let cmp = dev.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, compare: Some(wgpu::CompareFunction::LessEqual), ..Default::default() });
        let views = [&objs, &imgs[0], &imgs[1], &imgs[2], &ink[0], &ink[1]].map(|t| t.create_view(&Default::default()));
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[0]) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&views[1]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&views[2]) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&views[3]) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&smp) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&cmp) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&views[4]) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&views[5]) },
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&ao.create_view(&Default::default())) },
            ],
        });
        let shadow_bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &slayout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[0]) }],
        });
        let spl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&slayout)], immediate_size: 0 });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let ok = |f| adapter.get_texture_format_features(f).flags.sample_count_supported(4);
        let samples = if ok(COLOR) && ok(TARGET) && ok(DEPTH) { 4 } else { 1 };
        let attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Uint32, 4 => Uint32x4, 5 => Float32x4];
        let pipe = |format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>, depth_write: bool| {
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout { array_stride: size_of::<Vertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })],
                },
                primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipes = [TARGET, COLOR].map(|f| [pipe(f, None, true), pipe(f, Some(wgpu::BlendState::ALPHA_BLENDING), false)]);
        let shadow = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow"),
            layout: Some(&spl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout { array_stride: size_of::<Vertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &attrs })],
            },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState { constant: 2, slope_scale: 2.0, clamp: 0.0 },
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs_shadow"), compilation_options: Default::default(), targets: &[] }),
            multiview_mask: None,
            cache: None,
        });
        Self { shadow, shadow_view, shadow_bind, pipes, vbuf, n: [m.n_opaque, m.verts.len() as u32], ubuf, objs, imgs, ink, bind, ao: a.lo.extend(crate::ao::STEP).into(), lamps: lamps(m), last: vec![], samples, target: None, tex: None }
    }

    /// Upload a camera (k = 0), FFT (k = 1) or phosphor (k = 2) frame, 8-bit grey, n x n.
    pub fn set_image(&self, q: &wgpu::Queue, k: usize, px: &[u8]) {
        let n = self.imgs[k].width();
        if px.len() == (n * n) as usize {
            write(q, &self.imgs[k], px, n, n, 1);
        }
    }

    /// Render the scene at `size` px into the console's texture; returns its egui id.
    pub fn draw(&mut self, rs: &RenderState, size: [u32; 2], g: &Globals, rows: &[[f32; 4]]) -> egui::TextureId {
        let fresh = self.target.as_ref().is_none_or(|t| t.size != size);
        self.render(&rs.device, &rs.queue, size, g, rows, None, true);
        if fresh {
            let (dev, t) = (&rs.device, self.target.as_ref().unwrap());
            let mut r = rs.renderer.write();
            match self.tex {
                Some(id) => r.update_egui_texture_from_wgpu_texture(dev, &t.view, wgpu::FilterMode::Linear, id),
                None => self.tex = Some(r.register_native_texture(dev, &t.view, wgpu::FilterMode::Linear)),
            }
        }
        self.tex.unwrap()
    }

    /// The internal target as PPM (headset screenshots; native only).
    #[cfg(feature = "vr")]
    pub fn read_ppm(&self, dev: &wgpu::Device, q: &wgpu::Queue) -> Vec<u8> {
        let t = self.target.as_ref().unwrap();
        let [w, h] = t.size;
        let row = (w * 4).div_ceil(256) * 256;
        let buf = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * h) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        let mut enc = dev.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(t.tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
        q.submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| ());
        let _ = dev.poll(wgpu::PollType::wait_indefinitely());
        let data = buf.slice(..).get_mapped_range().expect("mapped");
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        for y in 0..h as usize {
            for x in 0..w as usize {
                out.extend_from_slice(&data[y * row as usize + x * 4..][..3]);
            }
        }
        out
    }

    /// Render into `out` (e.g. one eye of a headset swapchain, format COLOR) or the internal target.
    /// `shadow`: may refresh the key-light shadow map (once per frame is enough for both eyes; only if something moved).
    #[allow(clippy::too_many_arguments)]
    pub fn render(&mut self, dev: &wgpu::Device, q: &wgpu::Queue, size: [u32; 2], g: &Globals, rows: &[[f32; 4]], out: Option<&wgpu::TextureView>, shadow: bool) {
        if self.target.as_ref().is_none_or(|t| t.size != size || (t.fmt == COLOR) != out.is_some()) {
            let att = wgpu::TextureUsages::RENDER_ATTACHMENT;
            let tv = |t: wgpu::Texture| t.create_view(&Default::default());
            let s = self.samples;
            let fmt = if out.is_some() { COLOR } else { TARGET };
            let tex = texture(dev, size, fmt, 1, att | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC);
            let t = Target {
                size,
                fmt,
                msaa: (s > 1).then(|| tv(texture(dev, size, fmt, s, att))),
                depth: tv(texture(dev, size, DEPTH, s, att)),
                view: tex.create_view(&Default::default()),
                tex,
            };
            self.target = Some(t);
        }
        q.write_buffer(&self.ubuf, 0, bytemuck::bytes_of(&{
            let mut g = Globals { ao: self.ao, lamps: self.lamps, ..*g };
            g.tone[3][3] = out.is_none() as u8 as f32; // the shader encodes for the internal target
            g
        }));
        write(q, &self.objs, bytemuck::cast_slice(rows), OBJ_W, rows.len() as u32 / OBJ_W, 16);
        let t = self.target.as_ref().unwrap();
        let mut enc = dev.create_command_encoder(&Default::default());
        // The room is static: its shadow map is redrawn only when a shadow caster moved (transforms, rows 0-3).
        let casters = |rs: &'_ [[f32; 4]]| rs.chunks_exact(OBJ_W as usize).filter(|r| r[7][2] < 0.5).map(|r| [r[0], r[1], r[2], r[3]]).collect::<Vec<_>>();
        let moved = self.last.is_empty() || casters(rows) != casters(&self.last);
        if shadow && moved {
            self.last = rows.to_vec();
            // Key-light depth (opaque geometry only; the cutaway wedge casts nothing).
            let mut sp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            sp.set_pipeline(&self.shadow);
            sp.set_bind_group(0, &self.shadow_bind, &[]);
            sp.set_vertex_buffer(0, self.vbuf.slice(..));
            sp.draw(0..self.n[0], 0..1);
        }
        {
            let dst = out.unwrap_or(&t.view);
            let (view, resolve_target, store) = match &t.msaa {
                Some(m) => (m, Some(dst), wgpu::StoreOp::Discard),
                None => (dst, None, wgpu::StoreOp::Store),
            };
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.004, g: 0.005, b: 0.007, a: 1.0 }), store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &t.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_bind_group(0, &self.bind, &[]);
            rp.set_vertex_buffer(0, self.vbuf.slice(..));
            let [opaque, glass] = &self.pipes[out.is_some() as usize];
            rp.set_pipeline(opaque);
            rp.draw(0..self.n[0], 0..1);
            if self.n[1] > self.n[0] {
                rp.set_pipeline(glass);
                rp.draw(self.n[0]..self.n[1], 0..1);
            }
        }
        q.submit([enc.finish()]);
    }
}
