struct ShadowUniform { light_view_proj: mat4x4<f32>, };
@group(0) @binding(0) var<uniform> shadow: ShadowUniform;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) tex_coords: vec2<f32>,
    @location(2) normal: vec3<f32>,
    @location(5) model_0: vec4<f32>,
    @location(6) model_1: vec4<f32>,
    @location(7) model_2: vec4<f32>,
    @location(8) model_3: vec4<f32>,
};

@vertex
fn vs_shadow(input: VertexInput) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(
        input.model_0, input.model_1, input.model_2, input.model_3
    );
    return shadow.light_view_proj * model * vec4<f32>(input.position, 1.0);
}