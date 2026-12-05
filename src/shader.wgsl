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
}

@group(1) @binding(0)
var<uniform> uniforms: Uniforms;


// ============================================================
// SHADOW STORAGE BUFFERS
// ============================================================

// Vertex buffer: 8 floats per vertex
// position (3), tex_coords (2), normal (3)

struct BvhNode {
    min: vec3<f32>,
    left_first: u32,

    max: vec3<f32>,
    right_child: u32,

    tri_count: u32,
    padding: array<u32, 3>,
};

@group(2) @binding(0)
var<storage, read> scene_vertex_data: array<f32>;

@group(2) @binding(1)
var<storage, read> scene_indices: array<u32>;

@group(2) @binding(2)
var<storage, read> bvh_nodes: array<BvhNode>;

@group(2) @binding(3)
var<storage, read> bvh_triangle_ids: array<u32>;


// ============================================================
// GET VERTEX POSITION
// ============================================================

fn get_scene_vertex_position(index: u32) -> vec3<f32> {
    let base = index * 8u;

    return vec3<f32>(
        scene_vertex_data[base],
        scene_vertex_data[base + 1u],
        scene_vertex_data[base + 2u]
    );
}

fn ray_aabb(
    origin: vec3<f32>,
    direction: vec3<f32>,
    box_min: vec3<f32>,
    box_max: vec3<f32>
) -> bool {
    var t_min = 0.001;
    var t_max = 1e30;

    for (var axis = 0u; axis < 3u; axis++) {
        if (abs(direction[axis]) < 0.000001) {
            if (
                origin[axis] < box_min[axis] ||
                origin[axis] > box_max[axis]
            ) {
                return false;
            }
        } else {
            let t1 = (box_min[axis] - origin[axis]) / direction[axis];
            let t2 = (box_max[axis] - origin[axis]) / direction[axis];

            t_min = max(t_min, min(t1, t2));
            t_max = min(t_max, max(t1, t2));

            if (t_max < t_min) {
                return false;
            }
        }
    }

    return true;
}


// ============================================================
// RAY-TRIANGLE INTERSECTION
// Moller-Trumbore algorithm
// ============================================================

fn ray_triangle(
    origin: vec3<f32>,
    direction: vec3<f32>,
    v0: vec3<f32>,
    v1: vec3<f32>,
    v2: vec3<f32>,
    max_t: f32
) -> bool {
    let edge1 = v1 - v0;
    let edge2 = v2 - v0;

    let h = cross(direction, edge2);
    let a = dot(edge1, h);

    if abs(a) < 0.000001 {
        return false;
    }

    let f = 1.0 / a;
    let s = origin - v0;

    let u = f * dot(s, h);

    if u < 0.0 || u > 1.0 {
        return false;
    }

    let q = cross(s, edge1);
    let v = f * dot(direction, q);

    if v < 0.0 || u + v > 1.0 {
        return false;
    }

    let t = f * dot(edge2, q);

    return t > 0.001 && t < max_t;
}


// ============================================================
// SHADOW TEST
// Checks every triangle of every cube instance
// ============================================================
fn ray_sphere(
    origin: vec3<f32>,
    direction: vec3<f32>,
    center: vec3<f32>,
    radius: f32
) -> bool {

    let oc = origin - center;

    let b = dot(oc, direction);
    let c = dot(oc, oc) - radius * radius;

    let h = b * b - c;

    if h < 0.0 {
        return false;
    }

    let t = -b + sqrt(h);

    return t > 0.001;
}

// Transform a world-space point into instance-local space.
fn world_to_local_point(
    model: mat4x4<f32>,
    world_point: vec3<f32>
) -> vec3<f32> {
    let a = model[0].xyz;
    let b = model[1].xyz;
    let c = model[2].xyz;

    let p = world_point - model[3].xyz;

    let determinant = dot(a, cross(b, c));

    return vec3<f32>(
        dot(p, cross(b, c)),
        dot(p, cross(c, a)),
        dot(p, cross(a, b))
    ) / determinant;
}

// Transform a world-space direction into instance-local space.
fn world_to_local_direction(
    model: mat4x4<f32>,
    world_direction: vec3<f32>
) -> vec3<f32> {
    let a = model[0].xyz;
    let b = model[1].xyz;
    let c = model[2].xyz;

    let determinant = dot(a, cross(b, c));

    return vec3<f32>(
        dot(world_direction, cross(b, c)),
        dot(world_direction, cross(c, a)),
        dot(world_direction, cross(a, b))
    ) / determinant;
}

fn is_in_shadow(
    origin: vec3<f32>,
    direction: vec3<f32>,
    in: VertexOutput
) -> bool {
    let dist = distance(in.world_position, in.camera_pos);

    // Skip shadow map sampling completely when far away
    if (dist >= min(max(30,in.camera_pos.y*10),80)) {
        return false;
    }
    var stack: array<u32, 64>;
    var stack_size = 1u;

    // BVH root
    stack[0] = 0u;

    while (stack_size > 0u) {
        stack_size -= 1u;

        let node_index = stack[stack_size];
        let node = bvh_nodes[node_index];

        // Skip nodes the ray doesn't intersect
        if !ray_aabb(origin, direction, node.min, node.max) {
            continue;
        }

        // Leaf node
        if node.tri_count > 0u {
            for (var i = 0u; i < node.tri_count; i++) {
                let triangle_id =
                    bvh_triangle_ids[node.left_first + i];

                let index_base = triangle_id * 3u;

                let i0 = scene_indices[index_base];
                let i1 = scene_indices[index_base + 1u];
                let i2 = scene_indices[index_base + 2u];

                let v0 = get_scene_vertex_position(i0);
                let v1 = get_scene_vertex_position(i1);
                let v2 = get_scene_vertex_position(i2);

                if ray_triangle(
                    origin,
                    direction,
                    v0,
                    v1,
                    v2,
                    1e30
                ) {
                    return true;
                }
            }
        }
        // Internal node
        else {
            if stack_size + 2u <= 64u {
                stack[stack_size] = node.left_first;
                stack_size += 1u;

                stack[stack_size] = node.right_child;
                stack_size += 1u;
            }
        }
    }

    return false;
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
    @location(3) camera_pos: vec3<f32>,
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
    out.camera_pos = uniforms.camera_pos.xyz;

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

    let light_dir = normalize(vec3<f32>(0.4, 1.0, 0.3));

    let normal = normalize(in.world_normal);

    let diffuse = max(dot(normal, light_dir), 0.0);

    let ambient_color = sample_environment(normal);

    let ambient = ambient_color * 0.3;

    // Offset ray origin slightly to avoid self-intersection
    let shadow_origin = in.world_position + normal * 0.001;

    //let shadow = is_in_shadow(shadow_origin, light_dir,in);
    let shadow = false;

    let shadow_factor = select(0.0, 1.0, !shadow);

    let lighting = ambient + vec3<f32>(
        diffuse * shadow_factor
    );

    let exposure = 2.0;
    var color = tonemap((
        object_color.rgb * lighting * exposure
    ));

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
