//! Multislice on the GPU (wgpu compute: Vulkan, Metal, DX12). Mixed-radix (2, 3, 4, 5) Stockham FFTs, one row per
//! workgroup in shared memory, and tiled transposes, so spectra stay transposed between a forward and an inverse
//! transform as on the CPU. Atoms spread into fixed-point accumulators by atomics. The wave stays on the device for
//! a whole bake. One hardware device per process, found once; without one (or with `TEM_GPU=0`) callers use the CPU.
use num_complex::Complex32 as C32;
use std::{collections::HashMap, sync::{Arc, Mutex, OnceLock}};
use wgpu::{BufferUsages as U, util::DeviceExt};

/// Fixed point of the atom accumulators: a pixel holds up to 128 unit atoms.
const FIX: f32 = 16_777_216.0;

struct Gpu {
    dev: wgpu::Device,
    q: wgpu::Queue,
    /// Workgroup memory (bytes): a row of n complex numbers, ping-ponged, takes 16 n.
    shared: u32,
    kernels: Mutex<HashMap<usize, Arc<Kernels>>>,
}

fn gpu() -> Option<&'static Gpu> {
    static G: OnceLock<Option<Gpu>> = OnceLock::new();
    G.get_or_init(|| {
        let want = std::env::var("TEM_GPU").unwrap_or_default();
        if want == "0" || cfg!(target_arch = "wasm32") {
            return None;
        }
        let inst = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let a = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).ok()?;
        // A software adapter is slower than the CPU path: only on request (TEM_GPU=1, tests).
        if a.get_info().device_type == wgpu::DeviceType::Cpu && want != "1" {
            return None;
        }
        let l = a.limits();
        let shared = l.max_compute_workgroup_storage_size.min(32768);
        let required_limits = wgpu::Limits { max_compute_workgroup_storage_size: shared, max_storage_buffer_binding_size: l.max_storage_buffer_binding_size, max_buffer_size: l.max_buffer_size, ..wgpu::Limits::default() };
        let (dev, q) = pollster::block_on(a.request_device(&wgpu::DeviceDescriptor { required_limits, ..Default::default() })).ok()?;
        Some(Gpu { dev, q, shared, kernels: Mutex::default() })
    }).as_ref()
}

/// A hardware GPU (or, with TEM_GPU=1, any adapter) is there to use.
pub fn available() -> bool {
    gpu().is_some()
}

/// Radices (4 first, then 2, 3, 5) of n, or None if it has another prime factor.
fn radices(mut n: usize) -> Option<Vec<usize>> {
    let mut r = vec![];
    for p in [4, 2, 3, 5] {
        while n % p == 0 {
            r.push(p);
            n /= p;
        }
    }
    (n == 1).then_some(r)
}

const CMUL: &str = "fn cmul(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }\n";

/// FFT of every row in place (Stockham autosort: natural order in and out).
fn rows(n: usize, radix: &[usize], inverse: bool) -> String {
    let (mut stages, mut src, mut ns) = (String::new(), 0, 1);
    for &r in radix {
        stages += &format!("    stage({src}u, {}u, {r}u, {ns}u, l);\n    workgroupBarrier();\n", n - src);
        (src, ns) = (n - src, ns * r);
    }
    format!("{CMUL}const N = {n}u;
@group(0) @binding(0) var<storage, read_write> a: array<vec2f>;
@group(0) @binding(1) var<storage, read> tw: array<vec2f>;
var<workgroup> s: array<vec2f, {}>;
fn w(t: u32) -> vec2f {{ let z = tw[t % N]; return vec2f(z.x, {}z.y); }}
fn stage(src: u32, dst: u32, r: u32, ns: u32, l: u32) {{
    let m = N / r;
    for (var j = l; j < m; j += 256u) {{
        let k = j % ns;
        var v: array<vec2f, 5>;
        for (var q = 0u; q < r; q++) {{ v[q] = cmul(s[src + j + q * m], w(k * q * (N / (ns * r)))); }}
        let d = (j / ns) * ns * r + k;
        for (var p = 0u; p < r; p++) {{
            var acc = v[0];
            for (var q = 1u; q < r; q++) {{ acc += cmul(v[q], w((p * q % r) * m)); }}
            s[dst + d + p * ns] = acc;
        }}
    }}
}}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {{
    let row = g.x * N;
    for (var i = l; i < N; i += 256u) {{ s[i] = a[row + i]; }}
    workgroupBarrier();
{stages}    for (var i = l; i < N; i += 256u) {{ a[row + i] = s[{src}u + i]; }}
}}
", 2 * n, if inverse { "" } else { "-" })
}

fn transpose(n: usize, scale: f32) -> String {
    format!("const N = {n}u;
@group(0) @binding(0) var<storage, read> a: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> b: array<vec2f>;
var<workgroup> t: array<vec2f, 272>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_id) l: vec3u) {{
    let x = g.x * 16u + l.x;
    let y = g.y * 16u + l.y;
    if (x < N && y < N) {{ t[l.y * 17u + l.x] = a[y * N + x]; }}
    workgroupBarrier();
    let u = g.y * 16u + l.x;
    let v = g.x * 16u + l.y;
    if (u < N && v < N) {{ b[v * N + u] = t[l.x * 17u + l.y] * {scale:e}; }}
}}
")
}

/// One thread per pixel: `decl` the bindings, `body` the work on pixel `i`.
fn each(n: usize, decl: &str, body: &str) -> String {
    format!("{CMUL}{decl}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u) {{
    let i = id.x;
    if (i >= {}u) {{ return; }}
    {body}
}}
", n * n)
}

const SPREAD: &str = "
@group(0) @binding(0) var<storage, read> at: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> acc: array<atomic<i32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&at)) { return; }
    let a = at[id.x];
    if (a.x < -1e8) { return; }
    let i = i32(floor(a.x));
    let j = i32(floor(a.y));
    let f = a.xy - floor(a.xy);
    var gx: array<f32, 9>;
    var gy: array<f32, 9>;
    var s = vec2f(0.0);
    for (var k = 0; k < 9; k++) {
        let d = f32(k) - 4.0 - f;
        gx[k] = exp(-0.5 * d.x * d.x);
        gy[k] = exp(-0.5 * d.y * d.y);
        s += vec2f(gx[k], gy[k]);
    }
    let w = FIX / (s.x * s.y);
    let part = u32(a.z);
    // Periodic, as the CPU spread and every filter after it: an atom on an edge keeps all of its weight.
    for (var b = 0; b < 9; b++) {
        let row = (j + b - 4 + N) % N;
        for (var c = 0; c < 9; c++) {
            let col = (i + c - 4 + N) % N;
            atomicAdd(&acc[(u32(row) * u32(N) + u32(col)) * 2u + part], i32(round(gx[c] * gy[b] * w)));
        }
    }
}
";

struct Kernels {
    tw: wgpu::Buffer,
    fwd: wgpu::ComputePipeline,
    inv: wgpu::ComputePipeline,
    tr: wgpu::ComputePipeline,
    tr_inv: wgpu::ComputePipeline,
    transmit: [wgpu::ComputePipeline; 2],
    mulr: wgpu::ComputePipeline,
    mul: wgpu::ComputePipeline,
    mac: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    spread: wgpu::ComputePipeline,
}

impl Kernels {
    fn new(g: &Gpu, n: usize) -> Option<Self> {
        let r = radices(n).filter(|_| 16 * n as u32 <= g.shared)?;
        let pipe = |src: String| {
            let module = g.dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
            g.dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None })
        };
        let rw = |b: u32, name: &str, t: &str| format!("@group(0) @binding({b}) var<storage, read_write> {name}: array<{t}>;\n");
        let ro = |b: u32, name: &str, t: &str| format!("@group(0) @binding({b}) var<storage, read> {name}: array<{t}>;\n");
        let tw: Vec<[f32; 2]> = (0..n).map(|t| { let a = std::f64::consts::TAU * t as f64 / n as f64; [a.cos() as f32, a.sin() as f32] }).collect();
        let transmit = |c: &str| pipe(each(n, &(ro(0, "v", "vec2f") + &rw(1, "t", "vec2f") + "@group(0) @binding(2) var<uniform> k: vec4f;\n"), &format!("let y = k.x * v[i].{c}; let x = y - 6.283185307179586 * round(y / 6.283185307179586); t[i] = vec2f(cos(x), sin(x));")));
        Some(Self {
            tw: g.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&tw), usage: U::STORAGE }),
            fwd: pipe(rows(n, &r, false)),
            inv: pipe(rows(n, &r, true)),
            tr: pipe(transpose(n, 1.0)),
            tr_inv: pipe(transpose(n, 1.0 / (n * n) as f32)),
            transmit: [transmit("x"), transmit("y")],
            mulr: pipe(each(n, &(rw(0, "a", "vec2f") + &ro(1, "r", "f32")), "a[i] = a[i] * r[i];")),
            mul: pipe(each(n, &(rw(0, "a", "vec2f") + &ro(1, "b", "vec2f")), "a[i] = cmul(a[i], b[i]);")),
            mac: pipe(each(n, &(rw(0, "a", "vec2f") + &ro(1, "b", "vec2f") + &ro(2, "r", "f32")), "a[i] = a[i] + b[i] * r[i];")),
            gather: pipe(each(n, &(rw(0, "acc", "i32") + &rw(1, "c", "vec2f") + "@group(0) @binding(2) var<uniform> k: vec4f;\n"), "c[i] = vec2f(f32(acc[2u * i]), f32(acc[2u * i + 1u])) * k.x; acc[2u * i] = 0; acc[2u * i + 1u] = 0;")),
            spread: pipe(format!("const N = {n}i;\nconst FIX = {FIX:e};\n{SPREAD}")),
        })
    }
}

/// One bake's multislice on the device: the waves (one for a bake, many for PRISM or CBED), scratch, and the
/// potentials of the coming chunk of slices.
pub struct Multislice {
    g: &'static Gpu,
    k: Arc<Kernels>,
    n: usize,
    psi: Vec<wgpu::Buffer>,
    t: wgpu::Buffer,
    tmp: wgpu::Buffer,
    sum: wgpu::Buffer,
    acc: wgpu::Buffer,
    uni: wgpu::Buffer,
    /// Slice pairs of the coming chunk (real part: slice 2k, imaginary part: 2k + 1).
    pots: Vec<wgpu::Buffer>,
    /// Filters and atom kernels already on the device, by the caller's key.
    held: HashMap<u64, wgpu::Buffer>,
}

impl Multislice {
    /// A plane wave on an n x n grid, or None without a GPU (or for a grid it cannot transform).
    pub fn new(n: usize) -> Option<Self> {
        Self::waves(n, &[&vec![C32::new(1.0, 0.0); n * n]])
    }

    /// These waves on an n x n grid, carried together: each slice's transmission is made once for all of them.
    pub fn waves(n: usize, psis: &[&[C32]]) -> Option<Self> {
        let g = gpu()?;
        let k = {
            let mut m = g.kernels.lock().ok()?;
            match m.get(&n) {
                Some(k) => k.clone(),
                None => m.entry(n).or_insert(Arc::new(Kernels::new(g, n)?)).clone(),
            }
        };
        let buf = |bytes: usize, usage: U| g.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes as u64, usage, mapped_at_creation: false });
        let c = || buf(8 * n * n, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let psi = psis.iter().map(|p| { let b = c(); g.q.write_buffer(&b, 0, bytemuck::cast_slice(p)); b }).collect();
        Some(Self { g, k, n, psi, t: c(), tmp: c(), sum: c(), acc: buf(8 * n * n, U::STORAGE | U::COPY_DST), uni: buf(16, U::UNIFORM | U::COPY_DST), pots: vec![], held: HashMap::new() })
    }

    pub fn n(&self) -> usize {
        self.n
    }

    fn hold<T: bytemuck::Pod>(&mut self, key: u64, data: &[T]) {
        let g = self.g;
        let dev = &g.dev;
        self.held.entry(key).or_insert_with(|| dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(data), usage: U::STORAGE }));
    }

    fn run(&self, p: &mut wgpu::ComputePass, pipe: &wgpu::ComputePipeline, bind: &[wgpu::BindingResource], groups: [u32; 2]) {
        let entries: Vec<_> = bind.iter().enumerate().map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() }).collect();
        let bg = self.g.dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
        p.set_pipeline(pipe);
        p.set_bind_group(0, &bg, &[]);
        p.dispatch_workgroups(groups[0], groups[1], 1);
    }

    fn each(&self, p: &mut wgpu::ComputePass, pipe: &wgpu::ComputePipeline, bufs: &[&wgpu::Buffer]) {
        self.run(p, pipe, &bufs.iter().map(|b| b.as_entire_binding()).collect::<Vec<_>>(), [(self.n * self.n).div_ceil(256) as u32, 1]);
    }

    /// `out` = spectrum of `a`, transposed; `a` is clobbered.
    fn forward_t(&self, p: &mut wgpu::ComputePass, a: &wgpu::Buffer, out: &wgpu::Buffer) {
        self.fft(p, &self.k.fwd, &self.k.tr, a, out);
    }

    /// `out` = inverse of the transposed spectrum `a`, normal layout; `a` is clobbered.
    fn inverse_t(&self, p: &mut wgpu::ComputePass, a: &wgpu::Buffer, out: &wgpu::Buffer) {
        self.fft(p, &self.k.inv, &self.k.tr_inv, a, out);
    }

    fn fft(&self, p: &mut wgpu::ComputePass, rows: &wgpu::ComputePipeline, tr: &wgpu::ComputePipeline, a: &wgpu::Buffer, out: &wgpu::Buffer) {
        let (n, t) = (self.n as u32, self.k.tw.as_entire_binding());
        self.run(p, rows, &[a.as_entire_binding(), t.clone()], [n, 1]);
        self.run(p, tr, &[a.as_entire_binding(), out.as_entire_binding()], [n.div_ceil(16); 2]);
        self.run(p, rows, &[out.as_entire_binding(), t], [n, 1]);
    }

    fn submit(&self, f: impl FnOnce(&mut wgpu::ComputePass)) {
        let mut e = self.g.dev.create_command_encoder(&Default::default());
        f(&mut e.begin_compute_pass(&Default::default()));
        self.g.q.submit([e.finish()]);
    }

    /// Potentials of slices 2k and 2k + 1 of the coming chunk, as the CPU's `splat` makes them: the continuum `v`
    /// (real, either may be empty) and, when there are atoms, both band-limited together with every group's atoms
    /// (`[u, t, second slice, 0]` in pixels) through its kernel (a real transposed spectrum, by key). `a2`: 1 / dx^2.
    pub fn pair(&mut self, k: usize, v: [&[f32]; 2], band: (u64, &[f32]), groups: &[(u64, &[f32], Vec<[f32; 4]>)], a2: f32) {
        while self.pots.len() <= k {
            self.pots.push(self.g.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (8 * self.n * self.n) as u64, usage: U::STORAGE | U::COPY_DST, mapped_at_creation: false }));
        }
        let nn = self.n * self.n;
        let cont = |d: &[f32], i: usize| d.get(i).copied().unwrap_or(0.0);
        let any = v.iter().any(|d| d.iter().any(|&x| x != 0.0));
        let c: Vec<C32> = if any { (0..nn).map(|i| C32::new(cont(v[0], i), cont(v[1], i))).collect() } else { vec![] };
        if groups.is_empty() {
            if any {
                self.g.q.write_buffer(&self.pots[k], 0, bytemuck::cast_slice(&c));
            } else {
                let mut e = self.g.dev.create_command_encoder(&Default::default());
                e.clear_buffer(&self.pots[k], 0, None);
                self.g.q.submit([e.finish()]);
            }
            return;
        }
        self.hold(band.0, band.1);
        for (key, kern, _) in groups {
            self.hold(*key, kern);
        }
        if any {
            self.g.q.write_buffer(&self.tmp, 0, bytemuck::cast_slice(&c));
        }
        self.g.q.write_buffer(&self.uni, 0, bytemuck::cast_slice(&[a2 / FIX, 0.0, 0.0, 0.0]));
        // Every group's atoms in one buffer, each range padded to 16 (256 bytes, the binding alignment).
        let mut all: Vec<[f32; 4]> = vec![];
        let mut ranges = vec![];
        for (_, _, a) in groups {
            let (start, len) = (all.len(), a.len().max(1).div_ceil(16) * 16);
            all.extend(a);
            all.resize(start + len, [-1e9, 0.0, 0.0, 0.0]);
            ranges.push((start, len));
        }
        let atoms = self.g.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&all), usage: U::STORAGE });
        let mut e = self.g.dev.create_command_encoder(&Default::default());
        e.clear_buffer(&self.sum, 0, None);
        {
            let mut p = e.begin_compute_pass(&Default::default());
            let band = &self.held[&band.0];
            if any {
                self.forward_t(&mut p, &self.tmp, &self.sum);
                self.each(&mut p, &self.k.mulr, &[&self.sum, band]);
            }
            for ((key, _, _), (start, len)) in groups.iter().zip(&ranges) {
                let range = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &atoms, offset: 16 * *start as u64, size: std::num::NonZeroU64::new(16 * *len as u64) });
                self.run(&mut p, &self.k.spread, &[range, self.acc.as_entire_binding()], [len.div_ceil(64) as u32, 1]);
                self.each(&mut p, &self.k.gather, &[&self.acc, &self.t, &self.uni]);
                self.forward_t(&mut p, &self.t, &self.tmp);
                self.each(&mut p, &self.k.mac, &[&self.sum, &self.tmp, &self.held[key]]);
            }
            self.inverse_t(&mut p, &self.sum, &self.pots[k]);
        }
        self.g.q.submit([e.finish()]);
    }

    /// Through the first `count` slices of the chunk (`pair` made them), as the CPU's `propagate`: each slice's
    /// transmission exp(i sigma V) band-limited, then a propagator step (`half` after the last slice of a bake).
    pub fn propagate(&mut self, count: usize, sigma: f32, band: (u64, &[f32]), prop: (u64, &[C32]), half: (u64, &[C32]), last: bool) {
        self.hold(band.0, band.1);
        self.hold(prop.0, prop.1);
        self.hold(half.0, half.1);
        self.g.q.write_buffer(&self.uni, 0, bytemuck::cast_slice(&[sigma, 0.0, 0.0, 0.0]));
        self.submit(|p| {
            for j in 0..count {
                let q = &self.held[&if last && j + 1 == count { half.0 } else { prop.0 }];
                self.each(p, &self.k.transmit[j % 2], &[&self.pots[j / 2], &self.t, &self.uni]);
                self.forward_t(p, &self.t, &self.tmp);
                self.each(p, &self.k.mulr, &[&self.tmp, &self.held[&band.0]]);
                self.inverse_t(p, &self.tmp, &self.t);
                for psi in &self.psi {
                    self.each(p, &self.k.mul, &[psi, &self.t]);
                    self.forward_t(p, psi, &self.tmp);
                    self.each(p, &self.k.mul, &[&self.tmp, q]);
                    self.inverse_t(p, &self.tmp, psi);
                }
            }
        });
    }

    /// The (first) wave, back on the host.
    pub fn read(&self) -> Vec<C32> {
        read(self.g, &self.psi[0], self.n * self.n)
    }

    /// Every wave, back on the host.
    pub fn read_all(&self) -> Vec<Vec<C32>> {
        self.psi.iter().map(|b| read(self.g, b, self.n * self.n)).collect()
    }
}

fn read(g: &Gpu, b: &wgpu::Buffer, len: usize) -> Vec<C32> {
    let size = (8 * len) as u64;
    let stage = g.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: U::MAP_READ | U::COPY_DST, mapped_at_creation: false });
    let mut e = g.dev.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(b, 0, &stage, 0, size);
    g.q.submit([e.finish()]);
    stage.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
    g.dev.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).expect("poll");
    let out = bytemuck::pod_collect_to_vec(&stage.get_mapped_range(..).expect("mapped"));
    stage.unmap();
    out
}

/// 2-D FFT of an n x n array on the device (forward, then inverse when `inverse`), for tests.
#[doc(hidden)]
pub fn fft2(a: &[C32], n: usize, inverse: bool) -> Option<Vec<C32>> {
    let m = Multislice::new(n)?;
    m.g.q.write_buffer(&m.psi[0], 0, bytemuck::cast_slice(a));
    m.submit(|p| {
        m.forward_t(p, &m.psi[0], &m.tmp);
        if inverse {
            m.inverse_t(p, &m.tmp, &m.psi[0]);
        }
    });
    Some(read(m.g, if inverse { &m.psi[0] } else { &m.tmp }, n * n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms_match_rustfft_and_return() {
        // Grids the bakes use (n + n/4, oversampled) and a plain power of two.
        for n in [64, 320, 640, 1280] {
            let a: Vec<C32> = (0..n * n).map(|i| C32::new(((i * 7919) % 1013) as f32 / 1013.0 - 0.5, ((i * 104729) % 997) as f32 / 997.0 - 0.5)).collect();
            let Some(got) = fft2(&a, n, false) else { return eprintln!("no GPU: skipped") };
            // Reference: rows, columns; the device leaves the spectrum transposed.
            let f = rustfft::FftPlanner::new().plan_fft_forward(n);
            let mut r = a.clone();
            r.chunks_mut(n).for_each(|row| f.process(row));
            let mut c: Vec<C32> = (0..n * n).map(|i| r[(i % n) * n + i / n]).collect();
            c.chunks_mut(n).for_each(|row| f.process(row));
            let scale = c.iter().map(|z| z.norm()).fold(0.0, f32::max);
            let err = got.iter().zip(&c).map(|(x, y)| (x - y).norm()).fold(0.0, f32::max) / scale;
            let back = fft2(&a, n, true).unwrap();
            let round = back.iter().zip(&a).map(|(x, y)| (x - y).norm()).fold(0.0, f32::max);
            assert!(err < 2e-5 && round < 1e-5, "n = {n}: forward {err:e}, round trip {round:e}");
        }
    }

    #[test]
    fn only_2_3_5_factors() {
        assert_eq!(radices(1280), Some(vec![4, 4, 4, 4, 5]));
        assert_eq!(radices(640), Some(vec![4, 4, 4, 2, 5]));
        assert_eq!(radices(7 * 64), None);
    }
}
