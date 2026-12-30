// Better Water (flat version): a flat water surface drawn after opaque scene geometry.
//
// The surface is a camera-following grid generated from vertex_index. A lattice of collision
// water queries (built in src/mod.cpp, one vec4 per cell: height, depth, wet, 0) decides where
// water is and how high it is. Depth is written so the game's own water is hidden behind it.

struct U {
    proj_from_world: mat4x4f,
    world_from_proj: mat4x4f,
    eye: vec4f,      // xyz camera position
    sky: vec4f,      // zenith colour
    horizon: vec4f,  // horizon / fog colour
    amb: vec4f,      // ambient light colour (brightness of the scene)
    params: vec4f,   // x time in seconds
    grid: vec4f,     // z step, w quads per side
    lat: vec4f,      // fine lattice: x ix0, y iz0, z width, w cell size
    screen: vec4f,   // x width, y height, z debug view
    lat2: vec4f,     // coarse lattice: x ix0, y iz0, z width, w cell size
    warp: vec4f,     // x linear step, y quadratic term, z fine radius, w reversed-Z
    spray: array<vec4f, 8>, // waterfall spray: xyz foot position, w strength (0 = unused)
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> lattice: array<vec4f>;
@group(0) @binding(2) var scene_color: texture_2d<f32>;
@group(0) @binding(3) var scene_depth: texture_2d<f32>;
@group(0) @binding(4) var samp: sampler;

// ---- Settings you can safely change -----------------------------------------------------------
const RIPPLE_SIZE: f32 = 0.02;       // bigger number = smaller ripples
const WOBBLE: f32 = 0.012;           // how much the riverbed appears to move
const WATER_TINT: vec3f = vec3f(0.05, 0.25, 0.22); // red, green, blue
const TINT_DEPTH: f32 = 600.0;       // bigger number = clearer water
const REFLECTION: f32 = 0.4;         // 0 = none
// -----------------------------------------------------------------------------------------------

const COVER_SLOPE: f32 = 0.012;     // extra cover per unit of camera distance
const COVER_LIFT: f32 = 12.0;       // depth is written this far above the stock water plane

struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) world: vec3f,
}

// Level 0 = fine lattice (near the camera), level 1 = coarse lattice (far reach). Both live in
// one storage buffer: fine cells first, then coarse cells.
const kStepLimit: f32 = 40.0;      // largest height difference blended or spanned by one surface quad

fn use_fine(xz: vec2f) -> bool {
    let d = max(abs(xz.x - u.eye.x), abs(xz.y - u.eye.z));
    return d < u.warp.z;
}

fn cell_at(level: i32, i: i32, j: i32) -> vec4f {
    let w = i32(u.lat.z);
    if i < 0 || j < 0 || i >= w || j >= w {
        return vec4f(0.0);
    }
    return lattice[u32(level * w * w + j * w + i)];
}

// Bilinear lattice query. Returns (height, depth, 0, wetness)
fn surface_info(xz: vec2f) -> vec4f {
    var level = 1;
    var origin = u.lat2.xy;
    var cell = u.lat2.w;
    if use_fine(xz) {
        level = 0;
        origin = u.lat.xy;
        cell = u.lat.w;
    }
    let c = xz / cell - origin - vec2f(0.5);
    let b = floor(c);
    let f = c - b;
    let bi = vec2i(b);
    let s00 = cell_at(level, bi.x, bi.y);
    let s10 = cell_at(level, bi.x + 1, bi.y);
    let s01 = cell_at(level, bi.x, bi.y + 1);
    let s11 = cell_at(level, bi.x + 1, bi.y + 1);
    let w00 = (1.0 - f.x) * (1.0 - f.y);
    let w10 = f.x * (1.0 - f.y);
    let w01 = (1.0 - f.x) * f.y;
    let w11 = f.x * f.y;
    // Water at very different heights (a pool below a waterfall and the ledge above it) must never
    // be blended into a ramp: only corners near the height of the heaviest wet corner count.
    var w_ref = 0.0;
    var h_ref = 0.0;
    if s00.z > 0.5 && w00 > w_ref { w_ref = w00; h_ref = s00.x; }
    if s10.z > 0.5 && w10 > w_ref { w_ref = w10; h_ref = s10.x; }
    if s01.z > 0.5 && w01 > w_ref { w_ref = w01; h_ref = s01.x; }
    if s11.z > 0.5 && w11 > w_ref { w_ref = w11; h_ref = s11.x; }
    let a00 = select(0.0, w00, s00.z > 0.5 && abs(s00.x - h_ref) < kStepLimit);
    let a10 = select(0.0, w10, s10.z > 0.5 && abs(s10.x - h_ref) < kStepLimit);
    let a01 = select(0.0, w01, s01.z > 0.5 && abs(s01.x - h_ref) < kStepLimit);
    let a11 = select(0.0, w11, s11.z > 0.5 && abs(s11.x - h_ref) < kStepLimit);
    let sum = a00 + a10 + a01 + a11;
    if sum < 1e-4 {
        return vec4f(0.0);
    }
    let h = (s00.x * a00 + s10.x * a10 + s01.x * a01 + s11.x * a11) / sum;
    let d = (s00.y * a00 + s10.y * a10 + s01.y * a01 + s11.y * a11) / sum;
    return vec4f(h, d, 0.0, sum);
}

fn grid_xz(gx: u32, gz: u32) -> vec2f {
    let half = f32(u32(u.grid.w)) * 0.5;
    let gu = f32(gx) - half;
    let gv = f32(gz) - half;
    // Dense near the camera, stretching toward the horizon.
    return vec2f(
        u.eye.x + sign(gu) * (u.warp.x * abs(gu) + u.warp.y * gu * gu),
        u.eye.z + sign(gv) * (u.warp.x * abs(gv) + u.warp.y * gv * gv));
}

// Culling is decided per quad, never per vertex: a single vertex thrown outside the clip volume
// drags its triangles into huge clipped slivers (the grey plane). Corners without water borrow the
// height of the quad's water corners; the fragment shader's mask removes the dry part.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VOut {
    var o: VOut;
    let n = u32(u.grid.w);
    let quad = vi / 6u;
    let corner = vi % 6u;
    var cx = array<u32, 6>(0u, 1u, 0u, 1u, 1u, 0u);
    var cz = array<u32, 6>(0u, 0u, 1u, 0u, 1u, 1u);
    let qx = quad % n;
    let qz = quad / n;
    let own = grid_xz(qx + cx[corner], qz + cz[corner]);

    var hsum = 0.0;
    var count = 0.0;
    var hmin = 1e9;
    var hmax = -1e9;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let p = grid_xz(qx + (k & 1u), qz + (k >> 1u));
        let ci = surface_info(p);
        if ci.w >= 1e-4 {
            hsum = hsum + ci.x;
            count = count + 1.0;
            hmin = min(hmin, ci.x);
            hmax = max(hmax, ci.x);
        }
    }
    // A quad spanning a step (waterfall face, ledge) is dropped so no sheet slopes across it.
    if count < 0.5 || hmax - hmin > kStepLimit {
        o.pos = vec4f(2.0, 2.0, 2.0, 1.0); // whole quad dry: all six vertices collapse together
        o.world = vec3f(0.0);
        return o;
    }
    let info = surface_info(own);
    var base = hsum / count;
    if info.w >= 1e-4 {
        base = info.x;
    }
    let world = vec3f(own.x, base, own.y);
    o.world = world;
    o.pos = u.proj_from_world * vec4f(world, 1.0);
    return o;
}

fn unproject(uv: vec2f, d: f32) -> vec3f {
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let w = u.world_from_proj * vec4f(ndc, d, 1.0);
    return w.xyz / w.w;
}

fn hash21(p: vec2f) -> f32 {
    var q = fract(p * vec2f(123.34, 456.21));
    q = q + dot(q, q + 45.32);
    return fract(q.x * q.y);
}

fn vnoise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    // Quintic interpolation: no visible cell grid, so foam edges stay round instead of blocky.
    let s = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = hash21(i);
    let b = hash21(i + vec2f(1.0, 0.0));
    let c = hash21(i + vec2f(0.0, 1.0));
    let d = hash21(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

fn fbm(p: vec2f) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = p;
    // Each octave is rotated so the value-noise axes never line up.
    let rot = mat2x2f(0.8, -0.6, 0.6, 0.8);
    for (var i = 0; i < 4; i = i + 1) {
        v = v + a * vnoise(q);
        q = rot * q * 2.03 + vec2f(17.1, 9.2);
        a = a * 0.5;
    }
    return v;
}

fn luminance(c: vec3f) -> f32 {
    return dot(c, vec3f(0.299, 0.587, 0.114));
}

fn sky_color(dir: vec3f) -> vec3f {
    let t = clamp(dir.y * 1.6, 0.0, 1.0);
    return mix(u.horizon.rgb, u.sky.rgb, t);
}

fn shade_water(frag: vec4f, world: vec3f) -> vec4f {
    let info = surface_info(world.xz);
    if info.w < 0.05 {
        discard;
    }

    let eye = u.eye.xyz;
    let dist = length(eye - world);
    let V = (eye - world) / dist;
    // Dithered fade at the far edge of the mod's water.
    let reach = u.lat2.z * u.lat2.w * 0.5;
    if smoothstep(0.82, 1.0, length(world.xz - eye.xz) / reach) > hash21(frag.xy) {
        discard;
    }

    // Trim away water where the ground rises above the surface.
    let uv = frag.xy / u.screen.xy;
    let d0 = textureLoad(scene_depth, vec2i(frag.xy), 0).r;
    let scene0 = unproject(uv, d0);
    if eye.y >= world.y && scene0.y > world.y + 1.0 + dist * 0.002 && length(scene0 - eye) < 60000.0 {
        discard;
    }

    if u.screen.z > 0.5 {
        return vec4f(0.1, 0.9, 0.3, 1.0); // debug view: where the mod draws water
    }
    let thick = max(world.y - scene0.y, 0.0);

    // Gentle flowing ripples
    let t = u.params.x;
    let p = mat2x2f(0.8, -0.6, 0.6, 0.8) * world.xz * RIPPLE_SIZE;
    let n = vec2f(fbm(p + vec2f(t * 0.25, t * 0.15)),
                  fbm(p + vec2f(8.3 - t * 0.2, 2.7 + t * 0.22))) - vec2f(0.47);
    let fade = 1.0 - smoothstep(400.0, 3000.0, dist);

    // See-through wobble
    var uv2 = clamp(uv + n * WOBBLE * fade * clamp(thick / 80.0, 0.0, 1.0), vec2f(0.002), vec2f(0.998));
    let d2 = textureLoad(scene_depth, vec2i(uv2 * u.screen.xy), 0).r;
    if length(unproject(uv2, d2) - eye) < dist {
        uv2 = uv;
    }
    let under = textureSampleLevel(scene_color, samp, uv2, 0.0).rgb;

    // Depth tint and soft reflection
    let light = clamp(luminance(u.amb.rgb) * 1.4, 0.12, 1.0);
    let tint = WATER_TINT * (0.4 + 0.6 * light);
    var col = mix(under, tint, clamp(thick / TINT_DEPTH, 0.05, 0.75));
    let N = normalize(vec3f(n.x * 0.3 * fade, 1.0, n.y * 0.3 * fade));
    let fres = pow(1.0 - clamp(dot(N, V), 0.0, 1.0), 5.0);
    let R = reflect(-V, N);
    col = mix(col, sky_color(vec3f(R.x, abs(R.y), R.z)), fres * REFLECTION);
    return vec4f(col, 1.0);
}

struct FOut {
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
}

// The stock water layers are flat and are hidden by depth, so wave troughs that dip below the
// stock plane must still write the depth of that plane (plus a little cover): otherwise the flat
// stock water shows through the troughs.
@fragment
fn fs_main(@builtin(position) frag: vec4f, @location(0) world: vec3f) -> FOut {
    var o: FOut;
    o.color = shade_water(frag, world);
    o.depth = frag.z;
    // The cover grows with distance: depth precision falls off, and a thin cover lets the stock
    // water's sparkle texture z-fight through as a dotted grid on far water.
    let base_y = surface_info(world.xz).x;
    let cover = COVER_LIFT + length(world - u.eye.xyz) * COVER_SLOPE;
    // Seen from above the cover sits over the stock plane; seen from below (swimming, looking up)
    // it sits under it, so the stock water's scrolling texture cannot show through either way.
    let above = u.eye.y >= base_y;
    let plane_y = select(base_y - cover, base_y + cover, above);
    let behind_plane = select(world.y > plane_y, world.y < plane_y, above);
    if behind_plane {
        let dir = normalize(world - u.eye.xyz);
        if abs(dir.y) > 1e-4 {
            let t = (plane_y - u.eye.y) / dir.y;
            if t > 0.0 {
                let c = u.proj_from_world * vec4f(u.eye.xyz + dir * t, 1.0);
                let d = c.z / c.w;
                if u.warp.w > 0.5 {
                    o.depth = max(frag.z, d);
                } else {
                    o.depth = min(frag.z, d);
                }
            }
        }
    }
    return o;
}

// ===============================================================================================
// Waterfall spray: camera-facing droplets thrown up from the foot of each fall. Each particle is
// derived from its index alone (a repeating ballistic arc), so no particle buffer is needed.
// ===============================================================================================
const SPRAY_N: u32 = 48u;

struct SprayOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) world: vec3f,
    @location(2) alpha: f32,
}

@vertex
fn vs_spray(@builtin(vertex_index) vi: u32) -> SprayOut {
    var o: SprayOut;
    o.uv = vec2f(0.0);
    o.world = vec3f(0.0);
    o.alpha = 0.0;
    o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
    let quad = vi / 6u;
    let corner = vi % 6u;
    let e = quad / SPRAY_N;
    let pi = quad % SPRAY_N;
    if e >= 8u {
        return o;
    }
    let em = u.spray[e];
    if em.w < 0.01 {
        return o;
    }
    let seed = f32(pi) * 1.37 + f32(e) * 57.3;
    let period = 1.1 + hash21(vec2f(seed, 1.0)) * 1.1;
    let ph = fract(u.params.x / period + hash21(vec2f(seed, 2.0)));
    let tt = ph * period;
    let ang = hash21(vec2f(seed, 3.0)) * 6.2832;
    let big = hash21(vec2f(seed, 4.0)) < 0.25;     // a quarter of the particles are slow mist
    let sp = select(30.0 + 90.0 * hash21(vec2f(seed, 5.0)), 15.0 + 35.0 * hash21(vec2f(seed, 5.0)), big);
    let vy = select(220.0 + 280.0 * hash21(vec2f(seed, 6.0)), 60.0 + 120.0 * hash21(vec2f(seed, 6.0)), big) * (0.6 + 0.4 * em.w);
    let jr = 50.0 * hash21(vec2f(seed, 7.0));
    let origin = em.xyz + vec3f(cos(ang) * jr, 0.0, sin(ang) * jr);
    let pos = origin + vec3f(cos(ang) * sp * tt, vy * tt - 0.5 * 700.0 * tt * tt, sin(ang) * sp * tt);
    if pos.y < em.y {
        return o;
    }
    let size = select(5.0 + 7.0 * hash21(vec2f(seed, 8.0)), 28.0 + 30.0 * hash21(vec2f(seed, 8.0)), big) * (0.7 + 0.6 * ph);
    var cx = array<f32, 6>(-1.0, 1.0, -1.0, 1.0, 1.0, -1.0);
    var cy = array<f32, 6>(-1.0, -1.0, 1.0, -1.0, 1.0, 1.0);
    let to_eye = u.eye.xyz - pos;
    let right = normalize(cross(vec3f(0.0, 1.0, 0.0), to_eye));
    let cam_up = normalize(cross(to_eye, right));
    let wp = pos + (right * cx[corner] + cam_up * cy[corner]) * size;
    o.pos = u.proj_from_world * vec4f(wp, 1.0);
    o.uv = vec2f(cx[corner], cy[corner]);
    o.world = pos;
    o.alpha = em.w * sin(ph * 3.14159) * select(0.75, 0.22, big) *
              (1.0 - smoothstep(1800.0, 3000.0, length(to_eye)));
    return o;
}

@fragment
fn fs_spray(in: SprayOut) -> @location(0) vec4f {
    let a = in.alpha * (1.0 - smoothstep(0.25, 1.0, length(in.uv)));
    if a < 0.003 {
        discard;
    }
    // Hidden behind scene geometry?
    let uv = in.pos.xy / u.screen.xy;
    let d0 = textureLoad(scene_depth, vec2i(in.pos.xy), 0).r;
    let scene = unproject(uv, d0);
    if length(scene - u.eye.xyz) < length(in.world - u.eye.xyz) - 6.0 {
        discard;
    }
    let lum = clamp(luminance(u.amb.rgb) * 1.4, 0.12, 1.0);
    return vec4f(vec3f(0.94, 0.97, 1.0) * (0.45 + 0.55 * lum), a);
}
