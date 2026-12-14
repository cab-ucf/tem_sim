// One shader for the whole room. Per-object data (transform, colour, glow, material) lives in a
// float texture read in the vertex stage: no uniform-size limits (WebGL2/GLES downlevel safe).
// Shading: GGX specular + Schlick Fresnel, metalness workflow, one shadowed key light from the
// ceiling, a fill, and reflections of a procedural room (light panels, walls, floor). Finishes
// (turned metal, coil windings, knurls, paint, tiles) are procedural from lathe uv / world position.
struct G {
    vp: mat4x4<f32>,
    eye: vec4<f32>,
    // xy: (x, z) direction of the removed 90 deg wedge (faces the camera); z > 0.5: cutaway on;
    // w: room lights (1 on; dimmed so the phosphor screen can be seen).
    cut: vec4<f32>,
    light: mat4x4<f32>,
    // Room lighting: key rgb + haze (w), sky ambient rgb + exposure (w), ground ambient rgb.
    key: vec4<f32>,
    sky: vec4<f32>,
    ground: vec4<f32>,
    // Towards the key light (shadow casting).
    kdir: vec4<f32>,
    // Ambient occlusion volume: lowest corner, cell size.
    ao: vec4<f32>,
    // Ceiling panels: centre, then half extents (x, _, z); a zero extent ends the list.
    lamps: array<vec4<f32>, 16>,
};
@group(0) @binding(0) var<uniform> g: G;
@group(0) @binding(1) var objs: texture_2d<f32>;
@group(0) @binding(2) var img: texture_2d<f32>;
@group(0) @binding(3) var fft: texture_2d<f32>;
@group(0) @binding(4) var phos: texture_2d<f32>;
@group(0) @binding(5) var smp: sampler;
@group(0) @binding(6) var shadow: texture_depth_2d;
@group(0) @binding(7) var cmp: sampler_comparison;
@group(0) @binding(8) var ink: texture_2d<f32>;
@group(0) @binding(9) var pc: texture_2d<f32>;
@group(0) @binding(10) var occ: texture_3d<f32>;

const PI = 3.14159265;

struct VIn {
    @location(0) p: vec3<f32>,
    @location(1) n: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) id: u32,
    @location(4) joints: vec4<u32>,
    @location(5) weights: vec4<f32>,
};

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) w: vec3<f32>,
    @location(1) n: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) color: vec4<f32>,
    @location(4) @interpolate(flat) glow: vec4<f32>,
    // x: texture (0 none, 1 camera, 2 FFT, 3 phosphor, 4 printed ink, 5 control PC), z: metalness, w: cuttable
    @location(5) @interpolate(flat) mat: vec4<f32>,
    // x: roughness, y: finish, z: object id
    @location(6) @interpolate(flat) fin: vec4<f32>,
};

fn row(id: u32, k: i32) -> vec4<f32> {
    return textureLoad(objs, vec2<i32>(k, i32(id)), 0);
}

fn model(id: u32) -> mat4x4<f32> {
    return mat4x4<f32>(row(id, 0), row(id, 1), row(id, 2), row(id, 3));
}

fn skin(v: VIn) -> mat4x4<f32> {
    var m = model(v.joints.x) * v.weights.x;
    if v.weights.y > 0.0 { m += model(v.joints.y) * v.weights.y; }
    if v.weights.z > 0.0 { m += model(v.joints.z) * v.weights.z; }
    if v.weights.w > 0.0 { m += model(v.joints.w) * v.weights.w; }
    return m;
}

fn removed(w: vec3<f32>, cuttable: f32) -> bool {
    return cuttable > 0.5 && g.cut.z > 0.5 && dot(w.xz, g.cut.xy) > abs(dot(w.xz, vec2<f32>(-g.cut.y, g.cut.x)));
}

@vertex
fn vs(v: VIn) -> VOut {
    let m = skin(v);
    let w = m * vec4<f32>(v.p, 1.0);
    var o: VOut;
    o.pos = g.vp * w;
    o.w = w.xyz;
    o.n = (m * vec4<f32>(v.n, 0.0)).xyz;
    o.uv = v.uv;
    o.color = row(v.id, 4);
    o.glow = row(v.id, 5);
    o.mat = row(v.id, 6);
    o.fin = vec4<f32>(row(v.id, 7).xy, f32(v.id), 0.0);
    return o;
}

struct SOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) w: vec3<f32>,
    @location(1) @interpolate(flat) cut: f32,
    // Room surfaces (walls, ceiling, light panels) cast no shadow: the light is inside the room.
    @location(2) @interpolate(flat) room: f32,
};

@vertex
fn vs_shadow(v: VIn) -> SOut {
    let w = skin(v) * vec4<f32>(v.p, 1.0);
    var o: SOut;
    // Hands, knob caps and LEDs cast no shadow: they move constantly, the room's shadow map then stays valid.
    o.pos = select(g.light * w, vec4<f32>(2.0, 2.0, 2.0, 1.0), row(v.id, 7).z > 0.5);
    o.w = w.xyz;
    o.cut = row(v.id, 6).w;
    o.room = row(v.id, 6).y;
    return o;
}

@fragment
fn fs_shadow(i: SOut) {
    if removed(i.w, i.cut) || i.room > 0.5 {
        discard;
    }
}

fn hash(p: vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453);
}

fn noise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mix(mix(hash(i), hash(i + vec3<f32>(1.0, 0.0, 0.0)), u.x), mix(hash(i + vec3<f32>(0.0, 1.0, 0.0)), hash(i + vec3<f32>(1.0, 1.0, 0.0)), u.x), u.y);
    let b = mix(mix(hash(i + vec3<f32>(0.0, 0.0, 1.0)), hash(i + vec3<f32>(1.0, 0.0, 1.0)), u.x), mix(hash(i + vec3<f32>(0.0, 1.0, 1.0)), hash(i + vec3<f32>(1.0, 1.0, 1.0)), u.x), u.y);
    return mix(a, b, u.z);
}

// The room as seen in reflections: the ceiling panels where they are, walls, darker floor.
// Roughness widens each panel into a soft glow (energy roughly kept), growing with distance.
fn env(r: vec3<f32>, w: vec3<f32>, rough: f32) -> vec3<f32> {
    // Floor below, the room's walls at the horizon (bright in a white lab, scaled by its ambient).
    let wall = 1.6 * g.sky.rgb;
    let lo = mix(0.35 * g.ground.rgb, wall, smoothstep(-0.35, 0.1, r.y));
    if r.y <= 0.02 {
        return lo;
    }
    if rough > 0.6 {
        // Too rough to show any one panel: the room's average glow.
        return mix(lo, wall * 1.3, smoothstep(0.02, 0.25, r.y));
    }
    var panel = 0.0;
    for (var k = 0; k < 8; k++) {
        let c = g.lamps[2 * k];
        let e = g.lamps[2 * k + 1].xz;
        if e.x <= 0.0 {
            break;
        }
        let t = max(c.y - w.y, 0.0) / r.y;
        let q = abs(w.xz + r.xz * t - c.xz) - e;
        let b = 0.01 + rough * rough * t;
        panel += (1.0 - smoothstep(-b, b, max(q.x, q.y))) / (1.0 + 2.0 * b / min(e.x, e.y));
    }
    let hi = wall + vec3<f32>(6.5, 6.4, 6.0) * min(panel, 1.0);
    return mix(lo, hi, smoothstep(0.02, 0.25, r.y));
}

fn ggx(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, a: f32, f0: vec3<f32>) -> vec3<f32> {
    let h = normalize(v + l);
    let nl = max(dot(n, l), 0.0);
    let nv = max(dot(n, v), 1e-3);
    let nh = max(dot(n, h), 0.0);
    let vh = max(dot(v, h), 0.0);
    let a2 = a * a * a * a;
    let d = a2 / (PI * pow(nh * nh * (a2 - 1.0) + 1.0, 2.0));
    let k = (a + 1.0) * (a + 1.0) / 8.0;
    let gg = nv / (nv * (1.0 - k) + k) * nl / (nl * (1.0 - k) + k);
    let f = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
    return d * gg * f / (4.0 * nv * nl + 1e-4) * nl;
}

fn lit(w: vec3<f32>, n: vec3<f32>) -> f32 {
    let p = g.light * vec4<f32>(w + n * 0.006, 1.0);
    let s = p.xyz / p.w;
    let uv = s.xy * vec2<f32>(0.5, -0.5) + 0.5;
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || s.z > 1.0 {
        return 1.0;
    }
    // Wider filtered footprint approximates a ceiling panel rather than a pin light.
    // Fixed taps keep this affordable on WebGL phones; this is not ray-traced area lighting.
    let t = 4.0 / 2048.0;
    var k = 0.0;
    var weight = 0.0;
    for (var x = -1; x <= 1; x++) {
        for (var y = -1; y <= 1; y++) {
            let wt = f32(2 - abs(x)) * f32(2 - abs(y));
            k += wt * textureSampleCompareLevel(shadow, cmp, uv + vec2<f32>(f32(x), f32(y)) * t, s.z - 0.0015);
            weight += wt;
        }
    }
    return k / weight;
}

// Acquisition-software window (linear, emissive): toolbar, blue panels, parameter list, taskbar.
fn ui(uv: vec2<f32>) -> vec3<f32> {
    var c = vec3<f32>(0.02, 0.085, 0.42);
    if uv.y < 0.07 {
        c = vec3<f32>(0.09, 0.15, 0.32);
        if uv.y > 0.02 && uv.y < 0.05 && fract(uv.x * 36.0) < 0.55 {
            c = vec3<f32>(0.30, 0.45, 0.75);
        }
    } else if uv.y > 0.95 {
        c = vec3<f32>(0.008, 0.01, 0.02);
    } else if uv.x > 0.64 {
        let r = fract(uv.y * 30.0);
        if r > 0.3 && r < 0.62 && fract(uv.x * 7.0 + floor(uv.y * 30.0) * 0.37) < 0.7 {
            c = vec3<f32>(0.40, 0.52, 0.80);
        }
        if uv.y > 0.6 && uv.y < 0.78 {
            c = vec3<f32>(0.75, 0.80, 0.88);
        }
    }
    return c;
}

// Photographic response: a gentle toe and a soft shoulder.
fn film(x: vec3<f32>) -> vec3<f32> {
    return pow(1.0 - exp(-x), vec3<f32>(1.2));
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    return clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

// sRGB encoding, for the internal target (kdir.w = 1); swapchains encode in hardware.
fn encode(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - 0.055, 12.92 * x, x <= vec3<f32>(0.0031308));
}

@fragment
fn fs(i: VOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
    let c = shade(i, ff);
    return select(c, vec4<f32>(encode(c.rgb), c.a), g.kdir.w > 0.5);
}

fn shade(i: VOut, ff: bool) -> vec4<f32> {
    // Texture-coordinate derivatives, taken while control flow is still uniform (mip selection for ink).
    let du = dpdx(i.uv);
    let dv = dpdy(i.uv);
    // Height / width of the surface the unit uv square covers: keeps a monitor's image window square.
    let hw = length(dpdy(i.w) * du.x - dpdx(i.w) * dv.x) / length(dpdx(i.w) * dv.y - dpdy(i.w) * du.y);
    let cut = i.mat.w > 0.5 && g.cut.z > 0.5;
    if removed(i.w, i.mat.w) {
        discard;
    }
    // Printed ink (engraving, nameplates): white or coloured paint, lit like the surface it is on.
    var ink_a = 1.0;
    var ink_rgb = vec3<f32>(-1.0);
    if i.mat.x > 3.5 && i.mat.x < 4.5 {
        let t = textureSampleGrad(ink, smp, i.uv, du, dv);
        if t.a < 0.02 {
            discard;
        }
        ink_a = t.a;
        ink_rgb = t.rgb / t.a;
    } else if i.mat.x > 4.5 {
        // The control PC: software window (premultiplied) over the live FFT, emissive behind glass.
        let ui = textureSampleLevel(pc, smp, i.uv, 0.0);
        let fu = (i.uv - vec2<f32>(0.5625, 0.0875)) / vec2<f32>(0.425, 0.6813);
        var f = 0.0;
        if all(fu >= vec2<f32>(0.0)) && all(fu <= vec2<f32>(1.0)) {
            f = textureSampleLevel(fft, smp, fu, 0.0).r;
        }
        let t = ui.rgb + pow(vec3<f32>(f), vec3<f32>(2.2)) * (1.0 - ui.a);
        let vv = normalize(g.eye.xyz - i.w);
        let nn = normalize(select(-i.n, i.n, ff));
        let fr = 0.04 + 0.96 * pow(1.0 - max(dot(nn, vv), 0.0), 5.0);
        return vec4<f32>(t + aces(env(reflect(-vv, nn), i.w, 0.08) * g.cut.w) * fr, 1.0);
    } else if i.mat.x > 0.5 {
        // Room monitors run the acquisition software: the live image sits in its window, the rest is the UI.
        var tuv = i.uv;
        var chrome = vec3<f32>(-1.0);
        if i.mat.w < 0.5 {
            let q = (i.uv - vec2<f32>(0.32 - 0.415 * hw, 0.09)) / vec2<f32>(0.83 * hw, 0.83);
            if any(q < vec2<f32>(0.0)) || any(q > vec2<f32>(1.0)) {
                chrome = ui(i.uv);
            }
            tuv = q;
        }
        var s = textureSampleLevel(img, smp, tuv, 0.0).r;
        if i.mat.x > 2.5 {
            s = textureSampleLevel(phos, smp, tuv, 0.0).r;
        } else if i.mat.x > 1.5 {
            s = textureSampleLevel(fft, smp, tuv, 0.0).r;
        }
        if chrome.x >= 0.0 {
            let vv = normalize(g.eye.xyz - i.w);
            let nn = normalize(select(-i.n, i.n, ff));
            let fr = 0.04 + 0.96 * pow(1.0 - max(dot(nn, vv), 0.0), 5.0);
            return vec4<f32>(chrome * g.cut.w + aces(env(reflect(-vv, nn), i.w, 0.08) * g.cut.w) * fr, 1.0);
        }
        // Displays sit behind glass: a faint reflection of the room, stronger at grazing angles.
        let vv = normalize(g.eye.xyz - i.w);
        let nn = normalize(select(-i.n, i.n, ff));
        let fr = 0.04 + 0.96 * pow(1.0 - max(dot(nn, vv), 0.0), 5.0);
        if i.mat.x > 2.5 {
            let edge = 1.0 - 0.10 * dot(i.uv - 0.5, i.uv - 0.5);
            let coating = vec3<f32>(0.035, 0.045, 0.025) * g.cut.w;
            return vec4<f32>(pow(vec3<f32>(s), vec3<f32>(2.2)) * i.color.rgb * edge + coating, 1.0);
        }
        let glare = aces(env(reflect(-vv, nn), i.w, 0.08) * g.cut.w) * fr;
        return vec4<f32>(pow(vec3<f32>(s), vec3<f32>(2.2)) * i.color.rgb + i.glow.rgb + glare, 1.0);
    }
    if cut && !ff {
        // Back faces seen through the cut are the inside of a closed solid: draw as a hatched section.
        let h = step(0.5, fract((i.pos.x + i.pos.y) / 7.0));
        return vec4<f32>(aces(mix(i.color.rgb, vec3<f32>(0.62, 0.05, 0.03), 0.55) * (0.75 + 0.25 * h) + i.glow.rgb), 1.0);
    }
    var n = normalize(i.n);
    if !ff {
        n = -n;
    }
    var albedo = select(i.color.rgb, ink_rgb, ink_rgb.x >= 0.0);
    var rough = max(i.fin.x, 0.04);
    var metal = i.mat.z;
    let id = i.fin.z;
    let w = i.w;
    switch u32(i.fin.y + 0.5) {
        case 1u: { // turned metal: lathe grooves along the profile (coarser far away)
            let f = mix(3000.0, 600.0, smoothstep(0.5, 2.5, length(g.eye.xyz - w)));
            let t = noise(vec3<f32>(i.uv.y * f, id, 0.0)) * 0.6 + noise(vec3<f32>(i.uv.y * f * 3.0, id, 3.0)) * 0.4;
            albedo *= 0.9 + 0.2 * t;
            rough = clamp(rough + 0.12 * (t - 0.5), 0.05, 1.0);
        }
        case 2u: { // paint: orange peel (faded with distance so it never sparkles), faint mottling
            let k = 1.0 - smoothstep(0.4, 1.6, length(g.eye.xyz - w));
            let age = noise(w * 8.0 + id);
            albedo *= mix(vec3<f32>(0.89, 0.88, 0.84), vec3<f32>(1.02), age);
            rough = clamp(rough + 0.14 * (age - 0.5) + 0.08 * k * (noise(w * 250.0) - 0.5), 0.05, 1.0);
            n = normalize(n + 0.015 * k * (vec3<f32>(noise(w * 250.0), noise(w * 250.0 + 7.0), noise(w * 250.0 + 13.0)) - 0.5));
        }
        case 3u: { // coil: enamelled windings across the profile
            let s = fract(i.uv.y / 0.0012);
            albedo *= mix(vec3<f32>(1.0), vec3<f32>(0.9, 0.55, 0.4), 0.35) * (0.55 + 0.45 * sin(PI * s));
            rough = mix(0.45, rough, sin(PI * s));
        }
        case 4u: { // floor tiles with grout and per-tile tint
            let t = w.xz / 0.6;
            let e = abs(fract(t) - 0.5);
            let grout = smoothstep(0.485, 0.495, max(e.x, e.y));
            albedo *= (0.9 + 0.2 * hash(vec3<f32>(floor(t), 1.0))) * (1.0 - 0.2 * grout) * (0.95 + 0.1 * noise(w * 12.0));
            rough = mix(rough, 0.9, grout);
        }
        case 5u: { // painted plaster walls, panel seams every 1.2 m
            let e = abs(fract((w.x + w.z) / 1.2) - 0.5);
            albedo *= (0.94 + 0.08 * noise(w * 6.0)) * (1.0 - 0.1 * smoothstep(0.494, 0.499, e));
            if n.y < -0.5 {
                albedo *= 3.0; // ceiling: lit by bounce from the floor and the panels' spill
            }
        }
        case 6u: { // diamond knurl around the skirt
            let a = fract(i.uv.x * 72.0 + i.uv.y * 900.0);
            let b = fract(i.uv.x * 72.0 - i.uv.y * 900.0);
            let k = min(abs(a - 0.5), abs(b - 0.5)) * 2.0;
            albedo *= 0.5 + 0.5 * k;
            rough = mix(0.6, rough, k);
        }
        case 7u: { // circuit board: traces and pads
            let t = fract(w * 160.0);
            let tr = step(0.92, max(fract(w.x * 80.0 + floor(w.z * 40.0) * 0.37), fract(w.z * 80.0)));
            albedo = mix(albedo, vec3<f32>(0.55, 0.45, 0.2), tr * 0.7 + 0.0 * t.x);
            metal = tr * 0.8;
        }
        case 8u: { // wood grain
            let gr = sin((w.y * 40.0 + noise(w * 8.0) * 6.0) * PI);
            albedo *= 0.85 + 0.15 * gr;
        }
        case 9u: { // rubber / plastic
            rough = clamp(rough + 0.1 * (noise(w * 120.0) - 0.5), 0.05, 1.0);
        }
        case 10u: { // Skin: low-amplitude variation; anatomical form comes from the mesh.
            albedo *= 0.94 + 0.09 * noise(w * 55.0);
            rough = 0.64 + 0.04 * noise(w * 120.0);
        }
        case 11u: { // Matte woven sleeve, without a metallic or rubber response.
            rough = 0.9;
            albedo *= 0.95 + 0.05 * noise(w * 300.0);
        }
        default: {}
    }
    let v = normalize(g.eye.xyz - w);
    let f0 = mix(vec3<f32>(0.04), albedo, metal);
    let diff = albedo * (1.0 - metal);
    let l1 = normalize(g.kdir.xyz);
    let l2 = normalize(vec3<f32>(-0.6, 0.35, -0.3));
    var sh = lit(w, n);
    if g.cut.z > 0.5 {
        sh = mix(sh, 1.0, 0.45); // keep the opened column readable
    }
    let nv = max(dot(n, v), 1e-3);
    let fr = f0 + (max(vec3<f32>(1.0 - rough), f0) - f0) * pow(1.0 - nv, 5.0);
    let hemi = mix(g.ground.rgb, g.sky.rgb, 0.5 + 0.5 * n.y);
    let room = max(g.cut.w, 0.02);
    // Baked occlusion a little off the surface: an open wall reads about 0.6.
    let q = (w + n * 0.07 - g.ao.xyz) / (vec3<f32>(textureDimensions(occ)) * g.ao.w);
    let ao = mix(smoothstep(0.1, 0.62, textureSampleLevel(occ, smp, q, 0.0).r), 1.0, 0.5 * g.cut.z);
    // The analytic panel reflections are too sharp for broad skin/cloth lobes.
    // Use a diffuse environment approximation for these rough organic surfaces.
    let organic = i.fin.y >= 9.5;
    let reflected = select(env(reflect(-v, n), w, rough), hemi * 1.5, organic);
    var c = (diff * hemi * (1.0 - fr) * ao + reflected * fr * mix(ao, 1.0, 0.4)) * room * ao;
    // Warm key from the panels, cool fill from the far wall; both follow the room lights.
    c += (diff * max(dot(n, l1), 0.0) + ggx(n, v, l1, rough, f0) * PI) * g.key.rgb * sh * room;
    // Ceiling panels as Lambertian area lights: inverse square with a soft core of the panel's size.
    // Only the key casts shadows, so the panels follow its shadow halfway and the baked occlusion.
    let tint = g.key.rgb / max(g.key.r, max(g.key.g, g.key.b));
    for (var k = 0; k < 8; k++) {
        let p = g.lamps[2 * k].xyz;
        let a = 4.0 * g.lamps[2 * k + 1].x * g.lamps[2 * k + 1].z;
        if a <= 0.0 {
            break;
        }
        let d = p - w;
        let r2 = dot(d, d);
        let l = d / sqrt(r2);
        let e = g.ground.w * a * max(l.y, 0.0) / (r2 + a);
        var spec = vec3<f32>(0.0);
        if rough < 0.6 {
            spec = ggx(n, v, l, max(rough, 0.3), f0);
        }
        c += (diff * max(dot(n, l), 0.0) + spec) * e * tint * (0.5 + 0.5 * sh) * ao * room;
    }
    c += (diff * max(dot(n, l2), 0.0) + ggx(n, v, l2, rough, f0) * PI) * vec3<f32>(0.16, 0.20, 0.24) * room * ao;
    // Local screen spill, restricted to the front of each display. An inexpensive diffuse
    // approximation to indirect light; camera pixels themselves are never color-graded.
    let to_pc = vec3<f32>(-0.574, 1.08, 0.146) - w;
    let to_cam = vec3<f32>(0.574, 1.08, 0.146) - w;
    let front = smoothstep(0.14, 0.30, w.z);
    let pc_spill = max(dot(n, normalize(to_pc)), 0.0) / (1.0 + 30.0 * dot(to_pc, to_pc));
    let cam_spill = max(dot(n, normalize(to_cam)), 0.0) / (1.0 + 30.0 * dot(to_cam, to_cam));
    let camera_level = textureSampleLevel(img, smp, vec2<f32>(0.5), 0.0).r;
    c += diff * front * (vec3<f32>(0.12, 0.22, 0.26) * pc_spill + vec3<f32>(0.20, 0.22, 0.24) * cam_spill * camera_level);
    // Slight aerial perspective so the far room recedes.
    c = mix(c, vec3<f32>(0.20, 0.21, 0.23) * room, g.key.w * smoothstep(2.0, 6.0, length(g.eye.xyz - w)));
    var a = i.color.a * ink_a;
    if a < 1.0 && ink_rgb.x < 0.0 {
        a = mix(a, 1.0, fr.x); // glass reflects more at grazing angles
    }
    return vec4<f32>(film(c * g.sky.w) + i.glow.rgb, a);
}
