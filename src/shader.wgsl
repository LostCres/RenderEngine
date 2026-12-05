// ============================================================
// TEXTURE
// ============================================================

@group(0) @binding(0) var t_diffuse: texture_2d<f32>;
@group(0) @binding(1) var s_diffuse: sampler;

// ============================================================
// HDR ENVIRONMENT
// ============================================================

@group(3) @binding(0)
var hdr_texture: texture_2d<f32>;

@group(3) @binding(1)
var hdr_sampler: sampler;

fn sample_environment(direction: vec3<f32>) -> vec3<f32> {
    let dir = normalize(direction);

    let u = atan2(dir.z, dir.x) / (2.0 * 3.14159265) + 0.5;

    let v = 0.5 - asin(
        clamp(dir.y, -1.0, 1.0)
    ) / 3.14159265;

    return textureSample(
        hdr_texture,
        hdr_sampler,
        vec2<f32>(u, v)
    ).rgb;
}

// ============================================================
// UNIFORMS
// ============================================================

struct Uniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_forward: vec4<f32>,
}

@group(1) @binding(0)
var<uniform> uniforms: Uniforms;


// ============================================================
// CASCADED SHADOW MAPS
// ============================================================

struct CascadedShadowUniforms {
    light_view_proj: array<mat4x4<f32>, 3>,
    splits: vec4<f32>,
    sun_dir: vec4<f32>,
};

@group(2) @binding(0) var shadow_map_near: texture_depth_2d;
@group(2) @binding(1) var shadow_map_middle: texture_depth_2d;
@group(2) @binding(2) var shadow_map_far: texture_depth_2d;
@group(2) @binding(3) var shadow_sampler: sampler_comparison;
@group(2) @binding(4) var<uniform> csm: CascadedShadowUniforms;

fn sample_cascade(
    shadow_map: texture_depth_2d,
    light_view_proj: mat4x4<f32>,
    world_position: vec3<f32>
) -> f32 {
    let light_clip = light_view_proj * vec4<f32>(world_position, 1.0);
    let ndc = light_clip.xyz / light_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);

    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 ||
        ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }

    let texel = 1.0 / vec2<f32>(textureDimensions(shadow_map));
    let compare_depth = ndc.z - 0.0015;
    var visibility = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            visibility += textureSampleCompare(
                shadow_map, shadow_sampler,
                uv + vec2<f32>(f32(x), f32(y)) * texel,
                compare_depth
            );
        }
    }
    return visibility / 9.0;
}

struct ShadowResult {
    factor: f32,
    debug_color: vec3<f32>,
};

fn calculate_shadow(world_position: vec3<f32>, view_depth: f32) -> ShadowResult {
    if (view_depth <= csm.splits.x) {
        let shadow = sample_cascade(shadow_map_near, csm.light_view_proj[0], world_position);
        return ShadowResult(shadow, vec3<f32>(1.0, 0.2, 0.2)); // Red: Near
    }
    if (view_depth <= csm.splits.y) {
        let shadow = sample_cascade(shadow_map_middle, csm.light_view_proj[1], world_position);
        return ShadowResult(shadow, vec3<f32>(0.2, 1.0, 0.2)); // Green: Middle
    }
    if (view_depth <= csm.splits.z) {
        let shadow = sample_cascade(shadow_map_far, csm.light_view_proj[2], world_position);
        return ShadowResult(shadow, vec3<f32>(0.2, 0.4, 1.0)); // Blue: Far
    }
    return ShadowResult(1.0, vec3<f32>(1.0, 1.0, 0.2)); // Yellow: Out of range
}



// ============================================================
// VERTEX INPUT
// ============================================================

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) tex_coords: vec2<f32>,
    @location(2) normal: vec3<f32>,
}

struct InstanceInput {
    @location(5) model_0: vec4<f32>,
    @location(6) model_1: vec4<f32>,
    @location(7) model_2: vec4<f32>,
    @location(8) model_3: vec4<f32>,
}


// ============================================================
// VERTEX OUTPUT
// ============================================================

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) tex_coords: vec2<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_position: vec3<f32>,
    @location(4) view_depth: f32,
}


// ============================================================
// VERTEX SHADER
// ============================================================

@vertex
fn vs_main(
    model: VertexInput,
    instance: InstanceInput
) -> VertexOutput {

    let model_matrix = mat4x4<f32>(
        instance.model_0,
        instance.model_1,
        instance.model_2,
        instance.model_3
    );

    let normal_matrix = mat3x3<f32>(
        model_matrix[0].xyz,
        model_matrix[1].xyz,
        model_matrix[2].xyz
    );

    var out: VertexOutput;

    let world_position =
        model_matrix * vec4<f32>(model.position, 1.0);

    out.tex_coords = model.tex_coords;
    out.world_normal = normal_matrix * model.normal;
    out.world_position = world_position.xyz;
    out.view_depth = dot(world_position.xyz - uniforms.camera_pos.xyz, uniforms.camera_forward.xyz);

    out.clip_position = uniforms.view_proj * world_position;

    return out;
}


// ============================================================
// FRAGMENT SHADER
// ============================================================

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {

    let object_color = textureSample(
        t_diffuse,
        s_diffuse,
        in.tex_coords
    );

    let light_dir = normalize(csm.sun_dir.xyz);

    let normal = normalize(in.world_normal);

    let diffuse = max(dot(normal, light_dir), 0.0);

    let ambient_color = sample_environment(normal);

    //clamped bcz of sun in texture
    let ambient = clamp(ambient_color.rgb,vec3(0.0),vec3(1.0))  * 0.3 * max(csm.sun_dir.y,0.1);

    let shadow = calculate_shadow(in.world_position, in.view_depth);
    var shadow_factor = shadow.factor;

    if (csm.sun_dir.y < 0.0)
    {
        shadow_factor = 0.0;
    }

    let lighting = ambient + vec3<f32>(
        diffuse * shadow_factor 
    ) * max(csm.sun_dir.y,0.0);

    let debug = vec3(1.0);//shadow.debug_color;

    let exposure = 2.0;
    var color = tonemap((
        object_color.rgb * lighting * exposure
    )) * debug;

    return vec4<f32>(
        color,
        object_color.a
    );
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
