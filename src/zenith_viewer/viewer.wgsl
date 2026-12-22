// Zenith's single-image SDR presentation pass. Concatenated after
// color_transform.wgsl and dither.wgsl, whose tone and gamut mapping it shares
// with presentation.wgsl.

// ViewerParams.background_mode values, mirrored by Background::as_u32 in
// zenith_viewer.rs and by BACKGROUND_* in presentation.wgsl.
const BACKGROUND_BLACK: u32 = 0u;
const BACKGROUND_CHECKERBOARD: u32 = 1u;
const BACKGROUND_WHITE: u32 = 2u;
const BACKGROUND_MIDDLE_GRAY: u32 = 3u;
// The luminance of working-space white, mirrored by HDR_REFERENCE_WHITE_NITS
// in color.rs. SDR output shows it at its own peak.
const WORKING_REFERENCE_WHITE_NITS: f32 = 203.0;

// Mirrored by ViewerUniforms::to_words in zenith_viewer.rs.
struct ViewerParams {
    viewport_width: f32,
    viewport_height: f32,
    image_width: f32,
    image_height: f32,
    view_center_x: f32,
    view_center_y: f32,
    view_scale: f32,
    exposure_scale: f32,
    effective_source_peak_nits: f32,
    output_peak_nits: f32,
    effective_source_peak_pq: f32,
    output_peak_pq: f32,
    background_mode: u32,
    // 1 when the target stores encoded values (a non-sRGB 8-bit format), so
    // the shader applies the sRGB OETF and dithers.
    encode_srgb: u32,
    reserved_0: u32,
    reserved_1: u32,
}

@group(0) @binding(0) var<uniform> params: ViewerParams;
@group(0) @binding(1) var image_texture: texture_2d<f32>;
@group(0) @binding(2) var image_sampler: sampler;

struct VertexOutput {
    @builtin(position) position: vec4f,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let x = f32(i32(vertex_index & 1u) * 4 - 1);
    let y = f32(i32(vertex_index >> 1u) * 4 - 1);
    return VertexOutput(vec4f(x, y, 0.0, 1.0));
}

fn background(position: vec2u) -> vec3f {
    if params.background_mode == BACKGROUND_BLACK { return vec3f(0.0); }
    if params.background_mode == BACKGROUND_WHITE { return vec3f(1.0); }
    if params.background_mode == BACKGROUND_MIDDLE_GRAY { return vec3f(0.18); }
    let alternate = ((position.x / 16u) + (position.y / 16u)) & 1u;
    // Neutral values are already linear and relative to HDR reference white.
    return select(vec3f(0.18), vec3f(0.32), alternate == 1u);
}

// The premultiplied canonical sample under a fragment, transparent outside
// the image. Coordinates are in logical image pixels, so a texture uploaded
// below logical size (a coarse preview) still fills the same area.
fn image_input(position: vec2u) -> vec4f {
    let viewport_center = vec2f(params.viewport_width, params.viewport_height) * 0.5;
    let image_position = vec2f(params.view_center_x, params.view_center_y)
        + (vec2f(position) + vec2f(0.5) - viewport_center) / params.view_scale;
    let image_extent = vec2f(params.image_width, params.image_height);
    // Half-open bounds: a fragment exactly on the far edge is outside.
    if any(image_position < vec2f(0.0)) || any(image_position >= image_extent) {
        return vec4f(0.0);
    }
    // One window pixel covers 1 / view_scale image pixels. Explicit gradients
    // select the mip level without implicit derivatives, which are invalid in
    // this non-uniform branch.
    let gradient = 1.0 / params.view_scale;
    let rgba = textureSampleGrad(
        image_texture,
        image_sampler,
        image_position / image_extent,
        vec2f(gradient, 0.0) / image_extent,
        vec2f(0.0, gradient) / image_extent,
    );
    return vec4f(
        finite_or_zero(rgba.r), finite_or_zero(rgba.g), finite_or_zero(rgba.b),
        clamp(sanitize(rgba.a), 0.0, 1.0),
    );
}

// The exposed image composited over the background, both canonical linear
// BT.2020 relative to HDR reference white. Exposure applies to the image only.
fn composite(canonical: vec4f, background_rgb: vec3f) -> vec3f {
    return canonical.rgb * params.exposure_scale + background_rgb * (1.0 - canonical.a);
}

// From linear light to sRGB-encoded values.
fn srgb_oetf(linear: vec3f) -> vec3f {
    let value = clamp(linear, vec3f(0.0), vec3f(1.0));
    return select(
        1.055 * pow(value, vec3f(1.0 / 2.4)) - vec3f(0.055),
        value * 12.92,
        value <= vec3f(0.0031308),
    );
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4f {
    let position = vec2u(input.position.xy);
    let working = composite(image_input(position), background(position));
    let mapped_bt2020 = tone_map_bt2020_max_rgb(
        working * WORKING_REFERENCE_WHITE_NITS,
        params.effective_source_peak_nits,
        params.output_peak_nits,
        params.effective_source_peak_pq,
        params.output_peak_pq,
    );
    let linear = gamut_map_bt2020_to_bt709_ictcp_hard(mapped_bt2020, params.output_peak_nits)
        / params.output_peak_nits;
    if params.encode_srgb == 1u {
        // The attachment stores these values as they are, so quantization to
        // 8 bits happens here and dithering hides its banding.
        return vec4f(dither_encoded(srgb_oetf(linear), position, 8u), 1.0);
    }
    // An sRGB attachment encodes and quantizes after the shader.
    return vec4f(linear, 1.0);
}
