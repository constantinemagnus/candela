// GPU finalize for Zenith raw streams: orients the decoded source pixels and
// converts them to the canonical premultiplied linear BT.2020 RGBA16F mip 0,
// reproducing the direct conversion of `decode/decoders/pipeline.rs`
// (`convert_band_direct` and its integer-table path) bit for bit.
//
// It needs no optional WebGPU features.

// Mirrored by GpuTransfer::code in zenith_viewer.rs.
const TRANSFER_LINEAR: u32 = 0u;
const TRANSFER_SRGB: u32 = 1u;
const TRANSFER_BT709: u32 = 2u;
const TRANSFER_GAMMA: u32 = 3u;

const MAX_FINITE_F16: f32 = 65504.0;

// Mirrored by FinalizeUniforms::to_words in zenith_viewer.rs.
struct FinalizeParams {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    orientation: u32,
    transfer: u32,
    gamma: f32,
    linear_scale: f32,
    premultiplied_source: u32,
    sanitize_non_finite: u32,
    apply_matrix: u32,
    // Whether the source is 8-bit, whose codes index the two tables below.
    use_code_tables: u32,
    matrix_row_0: vec4<f32>,
    matrix_row_1: vec4<f32>,
    matrix_row_2: vec4<f32>,
    // The CPU pipeline's linear value of every 8-bit code, bit-exact.
    transfer_table: array<vec4<f32>, 64>,
    // `code / 255` for every 8-bit alpha code, correctly rounded.
    alpha_table: array<vec4<f32>, 64>,
}

@group(0) @binding(0) var<uniform> params: FinalizeParams;
@group(0) @binding(1) var source_texture: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vertex_index << 1u) & 2u), f32(vertex_index & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

// `Orientation::source_coords`: the unoriented source pixel of an oriented
// destination pixel.
fn source_coords(dx: u32, dy: u32) -> vec2<u32> {
    let last_x = params.dst_width - 1u;
    let last_y = params.dst_height - 1u;
    switch params.orientation {
        case 2u: { return vec2<u32>(last_x - dx, dy); }
        case 3u: { return vec2<u32>(last_x - dx, last_y - dy); }
        case 4u: { return vec2<u32>(dx, last_y - dy); }
        case 5u: { return vec2<u32>(dy, dx); }
        case 6u: { return vec2<u32>(dy, last_x - dx); }
        case 7u: { return vec2<u32>(last_y - dy, last_x - dx); }
        case 8u: { return vec2<u32>(last_y - dy, dx); }
        default: { return vec2<u32>(dx, dy); }
    }
}

fn transfer_entry(code: u32) -> f32 {
    return params.transfer_table[code >> 2u][code & 3u];
}

fn alpha_entry(code: u32) -> f32 {
    return params.alpha_table[code >> 2u][code & 3u];
}

// `TransferSpec::to_linear` for float sources (only `Linear` is streamed
// today; 8-bit sources use the exact table instead).
fn to_linear(encoded: f32) -> f32 {
    switch params.transfer {
        case TRANSFER_SRGB: {
            if encoded <= 0.0 { return 0.0; }
            if encoded <= 0.04045 { return encoded / 12.92; }
            return pow((encoded + 0.055) / 1.055, 2.4);
        }
        case TRANSFER_BT709: {
            let alpha = 1.0992968;
            if encoded <= 0.0 { return 0.0; }
            if encoded < 4.5 * 0.01805397 { return encoded / 4.5; }
            return pow((encoded + (alpha - 1.0)) / alpha, 1.0 / 0.45);
        }
        case TRANSFER_GAMMA: {
            if encoded <= 0.0 { return 0.0; }
            return pow(encoded, params.gamma);
        }
        default: { return encoded; }
    }
}

// `mat3_mul_vec3_f32`: each row as `m0 * v0 + (m1 * v1 + m2 * v2)` with the
// same fused multiply-adds.
fn row_dot(row: vec4<f32>, v: vec3<f32>) -> f32 {
    return fma(row.x, v.x, fma(row.y, v.y, row.z * v.z));
}

// Rounds a finite value to the nearest f16, ties to even, like
// `half::f16::from_f32`, so the render target's own (implementation-defined)
// f32 -> f16 rounding receives exactly representable values.
fn round_to_f16(value: f32) -> f32 {
    let bits = bitcast<u32>(value);
    let sign = bits & 0x80000000u;
    let magnitude = bits & 0x7fffffffu;
    // At or above 65520 rounds to infinity; the callers' clamps prevent it.
    if magnitude >= 0x477ff000u {
        return bitcast<f32>(sign | 0x7f800000u);
    }
    // Below the smallest normal f16, 2^-14, the f16 spacing is 2^-24.
    if magnitude < 0x38800000u {
        let scaled = round(abs(value) * 16777216.0);
        return bitcast<f32>(sign | bitcast<u32>(scaled * 5.9604645e-8));
    }
    // Drop 13 mantissa bits, rounding to nearest even.
    let odd = (magnitude >> 13u) & 1u;
    let rounded = (magnitude + 0x0fffu + odd) & 0xffffe000u;
    return bitcast<f32>(sign | rounded);
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let source = source_coords(u32(position.x), u32(position.y));
    let texel = textureLoad(source_texture, vec2<i32>(source), 0);
    var rgb: vec3<f32>;
    var alpha: f32;
    if params.use_code_tables != 0u {
        let codes = vec4<u32>(round(clamp(texel, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0));
        rgb = vec3<f32>(transfer_entry(codes.r), transfer_entry(codes.g), transfer_entry(codes.b));
        alpha = alpha_entry(codes.a);
    } else {
        rgb = vec3<f32>(to_linear(texel.r), to_linear(texel.g), to_linear(texel.b));
        alpha = texel.a;
    }
    if params.apply_matrix != 0u {
        rgb = vec3<f32>(
            row_dot(params.matrix_row_0, rgb),
            row_dot(params.matrix_row_1, rgb),
            row_dot(params.matrix_row_2, rgb),
        );
    }
    rgb = rgb * params.linear_scale;
    // INVARIANT: the worker streams only finite, sanitized samples and bounds
    // the matrix and scale (`exr::try_stream_half`, `raw_rgba8_plan`), so this
    // clamp (`sanitize_for_f16`) never sees NaN or infinity.
    if params.sanitize_non_finite != 0u {
        rgb = clamp(rgb, vec3<f32>(-MAX_FINITE_F16), vec3<f32>(MAX_FINITE_F16));
    }
    if params.premultiplied_source == 0u {
        rgb = select(vec3<f32>(0.0), rgb * alpha, alpha > 0.0);
    }
    return vec4<f32>(
        round_to_f16(rgb.r),
        round_to_f16(rgb.g),
        round_to_f16(rgb.b),
        round_to_f16(alpha),
    );
}
