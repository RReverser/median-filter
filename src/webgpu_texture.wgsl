// Draws the filter's output into a target texture, such as a canvas's: the
// output's red, green and blue, packed into a word per pixel as an RGBA
// image's bytes are, in rows of the source's width, with the source's alpha.

// The image, of 8 bits per sample, which the filter read too.
@group(0) @binding(0) var source: texture_2d<f32>;
// The filter's output.
@group(0) @binding(2) var<storage, read> filtered: array<u32>;

// Whether `draw` premultiplies its colours by alpha, for a target that's
// composited as premultiplied, such as a canvas configured so.
override PREMULTIPLY: bool;
// Whether `draw` draws the source as it is, for a filter that leaves it so.
override COPY: bool;

// A triangle that covers the target, placed by its vertices' indices.
@vertex
fn cover(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    return vec4(f32(vertex & 1u) * 4.0 - 1.0, f32(vertex >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment
fn draw(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<u32>(position.xy);
    let texel = textureLoad(source, at, 0);
    var rgb = texel.rgb;
    if !COPY {
        rgb = unpack4x8unorm(filtered[at.y * textureDimensions(source).x + at.x]).rgb;
    }
    return vec4(select(rgb, rgb * texel.a, PREMULTIPLY), texel.a);
}
