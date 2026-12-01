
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

    let exposure = 1.0;
    var color = aces_tonemap(hdr_color * exposure);

    return vec4<f32>(color, 1.0);

}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;

    return clamp(
        (x * (a * x + b)) /
        (x * (c * x + d) + e),
        vec3<f32>(0.0),
        vec3<f32>(1.0)
    );
}