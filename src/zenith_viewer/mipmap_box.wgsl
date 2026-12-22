// Coverage-aware linear-light box downsampler for RGBA16F mip levels.
//
// Each destination texel integrates its exact box footprint in the previous
// level via `textureLoad`, so even dimensions average a 2x2 block and odd
// dimensions (`W = 2*w + 1`) weight the three covered texels by their exact
// fractional overlap `(w - x) / W`, `w / W`, `(x + 1) / W`. This conserves
// energy and alpha across odd mip steps such as 3x3 -> 1x1 without dropping
// edge pixels.

@group(0) @binding(0) var source_texture: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4f {
    let x = f32(i32(vertex_index & 1u) * 4 - 1);
    let y = f32(i32(vertex_index >> 1u) * 4 - 1);
    return vec4f(x, y, 0.0, 1.0);
}

struct AxisWeights {
    base: u32,
    count: u32,
    weights: vec3f,
}

fn axis_weights(dst_coord: u32, src_len: u32) -> AxisWeights {
    if src_len <= 1u {
        return AxisWeights(0u, 1u, vec3f(1.0, 0.0, 0.0));
    }
    let dst_len = src_len >> 1u;
    let base = dst_coord * 2u;
    if (src_len & 1u) == 0u {
        return AxisWeights(base, 2u, vec3f(0.5, 0.5, 0.0));
    }
    let inv_src = 1.0 / f32(src_len);
    let w0 = f32(dst_len - dst_coord) * inv_src;
    let w1 = f32(dst_len) * inv_src;
    let w2 = f32(dst_coord + 1u) * inv_src;
    return AxisWeights(base, 3u, vec3f(w0, w1, w2));
}

@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let src_size = textureDimensions(source_texture, 0);
    let dst = vec2u(position.xy);
    let ax = axis_weights(dst.x, src_size.x);
    let ay = axis_weights(dst.y, src_size.y);

    var acc = vec4f(0.0);
    for (var dy = 0u; dy < ay.count; dy++) {
        let wy = ay.weights[dy];
        let sy = i32(min(ay.base + dy, src_size.y - 1u));
        for (var dx = 0u; dx < ax.count; dx++) {
            let w = ax.weights[dx] * wy;
            let sx = i32(min(ax.base + dx, src_size.x - 1u));
            acc += textureLoad(source_texture, vec2i(sx, sy), 0) * w;
        }
    }
    return acc;
}
