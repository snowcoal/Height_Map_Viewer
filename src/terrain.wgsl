struct Global {
    view_projection: mat4x4<f32>,
    units: vec4<f32>,
    slope: vec4<f32>,
    green: vec4<f32>,
    yellow: vec4<f32>,
    red: vec4<f32>,
    constants: vec4<u32>,
    sea_level_y: f32,
}

struct Tile {
    origin: vec4<u32>,
    shape: vec4<u32>,
    skirt: vec4<f32>,
}

struct Overlay {
    rgba: vec4<f32>,
    options: vec4<u32>,
}

@group(0) @binding(0) var<uniform> g: Global;
@group(0) @binding(1) var<storage, read> overlays: array<Overlay>;
@group(1) @binding(0) var<uniform> tile: Tile;
@group(1) @binding(1) var heights: texture_2d<u32>;
@group(1) @binding(2) var masks: texture_2d_array<u32>;

const SIDE = 257u;
const SURFACE_VERTICES = SIDE * SIDE;

struct Vertex {
    @builtin(position) clip: vec4<f32>,
    @location(0) texel: vec2<f32>,
}

fn source(texel: vec2<i32>) -> vec2<u32> {
    return min((tile.origin.zw + vec2<u32>(texel)) * tile.shape.z, g.constants.xy);
}

fn raw(texel: vec2<i32>) -> f32 {
    return f32(textureLoad(heights, texel, 0).r);
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> Vertex {
    var xy = vec2<u32>(index % SIDE, index / SIDE);
    var skirt = 0.0;
    if index >= SURFACE_VERTICES {
        let edge = (index - SURFACE_VERTICES) / SIDE;
        let along = (index - SURFACE_VERTICES) % SIDE;
        switch edge {
            case 0u: { xy = vec2<u32>(0u, along); }
            case 1u: { xy = vec2<u32>(tile.shape.x, along); }
            case 2u: { xy = vec2<u32>(along, 0u); }
            default: { xy = vec2<u32>(along, tile.shape.y); }
        }
        if (tile.shape.w & (1u << edge)) != 0u { skirt = tile.skirt.x; }
    }
    let texel = vec2<i32>(xy + tile.origin.xy - tile.origin.zw);
    let world = vec2<f32>(source(texel)) * g.units.xy;
    let height = raw(texel) * g.units.z * g.units.w - skirt;
    var output: Vertex;
    output.clip = g.view_projection * vec4<f32>(world.x, height, world.y, 1.0);
    output.texel = vec2<f32>(texel);
    return output;
}

@fragment
fn fs_main(v: Vertex) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(v.texel + 0.5));
    let x_edge = vec2<i32>(1,0);
    let y_edge = vec2<i32>(0,1);
    let last = vec2<i32>(textureDimensions(heights, 0)) - 1;
    let xm = max(p - x_edge, vec2<i32>(0));
    let xp = min(p + x_edge, last);
    let zm = max(p - y_edge, vec2<i32>(0));
    let zp = min(p + y_edge, last);
    let dx = f32(source(xp).x - source(xm).x) * g.units.x;
    let dz = f32(source(zp).y - source(zm).y) * g.units.y;
    let grad = vec2<f32>((raw(xp) - raw(xm)) / dx, (raw(zp) - raw(zm)) / dz) * g.units.z;
    let slope_degrees = degrees(atan(length(grad)));
    let t = clamp((slope_degrees - g.slope.x) / (g.slope.y - g.slope.x), 0.0, 1.0);
    var color = mix(g.green.rgb, g.yellow.rgb, min(2.0 * t, 1.0));
    color = mix(color, g.red.rgb, max(2.0 * t - 1.0, 0.0));
    for (var layer = 0u; layer < g.constants.z; layer++) {
        let overlay = overlays[layer];
        if overlay.options.y != 0u {
            let value = textureLoad(masks, p, i32(layer), 0);
            let use_presence = overlay.options.z != 0u && tile.shape.z > 1u;
            let alpha = select(255u, value.b, (overlay.options.w & 1u) != 0u);
            let matches = select(value.r == overlay.options.x, value.r >= overlay.options.x, (overlay.options.w & 2u) != 0u);
            let coverage = select(select(0u, alpha, matches), value.g, use_presence);
            color = mix(color, overlay.rgba.rgb, overlay.rgba.a * f32(coverage) / 255.0);
        }
    }
    return vec4<f32>(color, 1.0);
}

@vertex
fn vs_sea_level(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    // The upper face is front-facing; from underwater the plane is culled.
    let corner = vec2<f32>(f32(index & 1u), f32(index >> 1u));
    let world = corner * vec2<f32>(g.constants.xy) * g.units.xy;
    return g.view_projection * vec4<f32>(world.x, g.sea_level_y, world.y, 1.0);
}

@fragment
fn fs_sea_level() -> @location(0) vec4<f32> {
    return vec4<f32>(0.02, 0.18, 0.67, 1.0);
}
