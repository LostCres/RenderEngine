
struct SkyUniforms {
    inv_view_proj: mat4x4<f32>,
    camera_position: vec4<f32>,
};

@group(0) @binding(0)
var sky_texture: texture_2d<f32>;

@group(0) @binding(1)
var sky_sampler: sampler;

@group(1) @binding(0)
var<uniform> sky: SkyUniforms;


// Fullscreen triangle
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32
) -> VertexOutput {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );

    var output: VertexOutput;

    let position = positions[vertex_index];

    output.clip_position = vec4<f32>(position, 1.0, 1.0);
    output.ndc = position;

    return output;
}


// Convert viewing direction into HDR panorama UV
@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // Reconstruct a world-space position from screen coordinates
    let clip_position = vec4<f32>(input.ndc, 1.0, 1.0);

    let world_position =
        sky.inv_view_proj * clip_position;

    let world_point =
        world_position.xyz / world_position.w;

    // Direction from camera to the reconstructed point
    let direction = normalize(
        world_point - sky.camera_position.xyz
    );

    // Equirectangular mapping
    let u = atan2(direction.z, direction.x) / (2.0 * 3.14159265) + 0.5;
    let v = 0.5 - asin(clamp(direction.y, -1.0, 1.0)) / 3.14159265;

    let uv = vec2<f32>(u, v);

    // Sample HDR environment
    let hdr_color = textureSample(
        sky_texture,
        sky_sampler,
        uv
    ).rgb;

    //custom sky shader
    // let a = 0.7 * (direction.y + 1.0);
    // let hdr_color=   (1.0 - a) * vec3(1.0, 1.0, 1.0) + a * vec3(0.3, 0.5, 1.0);

    let exposure = 2.0;
    var color = tonemap(hdr_color * exposure * max(sky.camera_position.w,0.1));

    return vec4<f32>(color, 1.0);

}

fn tonemap(color: vec3<f32>) -> vec3<f32> {
    // AgX inset matrix (sRGB / Rec.709)
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104)
    );

    // AgX outset matrix
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116)
    );

    let min_ev = -12.47393;
    let max_ev = 4.026069;

    var val = agx_mat * max(color, vec3<f32>(0.0));
    val = clamp(log2(val + 1e-10), vec3<f32>(min_ev), vec3<f32>(max_ev));
    val = (val - min_ev) / (max_ev - min_ev);

    // 6th-order polynomial contrast curve
    let x2 = val * val;
    let x4 = x2 * x2;
    val = 15.5 * x4 * x2
        - 40.14 * x4 * val
        + 31.96 * x4
        - 6.868 * x2 * val
        + 0.4298 * x2
        + 0.1191 * val
        - 0.00232;

    val = agx_mat_inv * val;
    val = clamp(val, vec3<f32>(0.0), vec3<f32>(1.0));

    // Convert from sRGB back to Linear because wgpu's *Srgb surface will re-apply gamma
    return srgb_to_linear(val);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}
