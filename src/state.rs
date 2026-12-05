use crate::bvh;
use crate::physix;
use crate::sky;
use crate::texture::{create_texture_bind_group, create_texture_bind_group_layout};
use glam::camera::rh::{proj::directx, view};
use glam::{Mat4, Quat, Vec3, Vec4};
use std::collections::HashSet;
use std::sync::Arc;
use wgpu::util::DeviceExt;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::{
    dpi::{PhysicalPosition, PhysicalSize},
    event_loop::OwnedDisplayHandle,
    window::{CursorGrabMode, Window},
};

struct Instance {
    position: Vec3,
    rotation: Quat,
    scale: Vec3,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct InstanceRaw {
    model: Mat4,
}

impl Instance {
    fn to_raw(&self) -> InstanceRaw {
        InstanceRaw {
            model: Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position),
        }
    }
}

impl InstanceRaw {
    fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceRaw>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 4]>() as wgpu::BufferAddress,
                    shader_location: 6,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 8]>() as wgpu::BufferAddress,
                    shader_location: 7,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 12]>() as wgpu::BufferAddress,
                    shader_location: 8,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        }
    }
}

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

fn create_depth_view(
    device: &wgpu::Device,
    config: &wgpu::SurfaceConfiguration,
) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Depth texture"),
        size: wgpu::Extent3d {
            width: config.width,
            height: config.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

pub struct Camera {
    pub eye: Vec3,
    target: Vec3,
    up: Vec3,
    aspect: f32,
    fovy: f32,
    znear: f32,
    zfar: f32,
}

impl Camera {
    pub fn build_view_projection(&self) -> Mat4 {
        let view = view::look_at_mat4(self.eye, self.target, self.up);
        let proj = directx::perspective(self.fovy, self.aspect, self.znear, self.zfar);
        proj * view
    }

    pub fn forward(&self, yaw: f32, pitch: f32) -> Vec3 {
        Vec3::new(
            yaw.sin() * pitch.cos(),
            pitch.sin(),
            -yaw.cos() * pitch.cos(),
        )
        .normalize()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: Mat4,
    model: Mat4,
    cam_pos: Vec4,
}

impl Uniforms {
    fn new() -> Self {
        Self {
            view_proj: Mat4::IDENTITY,
            model: Mat4::IDENTITY,
            cam_pos: Vec4::ZERO,
        }
    }
    fn update(&mut self, camera: &Camera, model: Mat4) {
        self.view_proj = camera.build_view_projection();
        self.model = model;
        self.cam_pos = camera.eye.extend(1.0);
    }
}

#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct SkyUniforms {
    inv_view_proj: Mat4,
    camera_position: Vec4,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub tex_coords: [f32; 2],
    pub normal: [f32; 3],
}

impl Vertex {
    fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 5]>() as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}

const PLANE_SCALE: f32 = 40.0;
#[rustfmt::skip]
const PLANE_VERTICES: &[Vertex] = &[
    Vertex { position: [-0.5, 0.0, -0.5], tex_coords: [0.0, 0.0], normal: [0.0, 1.0, 0.0] }, // 12: Top-left
    Vertex { position: [-0.5, 0.0,  0.5], tex_coords: [0.0, PLANE_SCALE], normal: [0.0, 1.0, 0.0] }, // 13: Bottom-left
    Vertex { position: [ 0.5, 0.0,  0.5], tex_coords: [PLANE_SCALE, PLANE_SCALE], normal: [0.0, 1.0, 0.0] }, // 14: Bottom-right
    Vertex { position: [ 0.5, 0.0, -0.5], tex_coords: [PLANE_SCALE, 0.0], normal: [0.0, 1.0, 0.0] }, // 15: Top-right
];

#[rustfmt::skip]
const PLANE_INDICES: &[u32] = &[
    0,  1,  2,  2,  3,  0,  // Front
];

#[rustfmt::skip]
const CUBE_VERTICES: &[Vertex] = &[
     // Front face (+Z)
    Vertex { position: [-0.5,  0.5,  0.5], tex_coords: [0.0, 0.0], normal: [0.0, 0.0, 1.0] }, // 0: Top-left
    Vertex { position: [-0.5, -0.5,  0.5], tex_coords: [0.0, 1.0], normal: [0.0, 0.0, 1.0] }, // 1: Bottom-left
    Vertex { position: [ 0.5, -0.5,  0.5], tex_coords: [1.0, 1.0], normal: [0.0, 0.0, 1.0] }, // 2: Bottom-right
    Vertex { position: [ 0.5,  0.5,  0.5], tex_coords: [1.0, 0.0], normal: [0.0, 0.0, 1.0] }, // 3: Top-right

    // Back face (-Z)
    Vertex { position: [ 0.5,  0.5, -0.5], tex_coords: [0.0, 0.0], normal: [0.0, 0.0, -1.0] }, // 4: Top-left
    Vertex { position: [ 0.5, -0.5, -0.5], tex_coords: [0.0, 1.0], normal: [0.0, 0.0, -1.0] }, // 5: Bottom-left
    Vertex { position: [-0.5, -0.5, -0.5], tex_coords: [1.0, 1.0], normal: [0.0, 0.0, -1.0] }, // 6: Bottom-right
    Vertex { position: [-0.5,  0.5, -0.5], tex_coords: [1.0, 0.0], normal: [0.0, 0.0, -1.0] }, // 7: Top-right

    // Top face (+Y)
    Vertex { position: [-0.5,  0.5, -0.5], tex_coords: [0.0, 0.0], normal: [0.0, 1.0, 0.0] }, // 8: Top-left
    Vertex { position: [-0.5,  0.5,  0.5], tex_coords: [0.0, 1.0], normal: [0.0, 1.0, 0.0] }, // 9: Bottom-left
    Vertex { position: [ 0.5,  0.5,  0.5], tex_coords: [1.0, 1.0], normal: [0.0, 1.0, 0.0] }, // 10: Bottom-right
    Vertex { position: [ 0.5,  0.5, -0.5], tex_coords: [1.0, 0.0], normal: [0.0, 1.0, 0.0] }, // 11: Top-right

    // Bottom face (-Y)
    Vertex { position: [-0.5, -0.5,  0.5], tex_coords: [0.0, 0.0], normal: [0.0, -1.0, 0.0] }, // 12: Top-left
    Vertex { position: [-0.5, -0.5, -0.5], tex_coords: [0.0, 1.0], normal: [0.0, -1.0, 0.0] }, // 13: Bottom-left
    Vertex { position: [ 0.5, -0.5, -0.5], tex_coords: [1.0, 1.0], normal: [0.0, -1.0, 0.0] }, // 14: Bottom-right
    Vertex { position: [ 0.5, -0.5,  0.5], tex_coords: [1.0, 0.0], normal: [0.0, -1.0, 0.0] }, // 15: Top-right

    // Right face (+X)
    Vertex { position: [ 0.5,  0.5,  0.5], tex_coords: [0.0, 0.0], normal: [1.0, 0.0, 0.0] }, // 16: Top-left
    Vertex { position: [ 0.5, -0.5,  0.5], tex_coords: [0.0, 1.0], normal: [1.0, 0.0, 0.0] }, // 17: Bottom-left
    Vertex { position: [ 0.5, -0.5, -0.5], tex_coords: [1.0, 1.0], normal: [1.0, 0.0, 0.0] }, // 18: Bottom-right
    Vertex { position: [ 0.5,  0.5, -0.5], tex_coords: [1.0, 0.0], normal: [1.0, 0.0, 0.0] }, // 19: Top-right

    // Left face (-X)
    Vertex { position: [-0.5,  0.5, -0.5], tex_coords: [0.0, 0.0], normal: [-1.0, 0.0, 0.0] }, // 20: Top-left
    Vertex { position: [-0.5, -0.5, -0.5], tex_coords: [0.0, 1.0], normal: [-1.0, 0.0, 0.0] }, // 21: Bottom-left
    Vertex { position: [-0.5, -0.5,  0.5], tex_coords: [1.0, 1.0], normal: [-1.0, 0.0, 0.0] }, // 22: Bottom-right
    Vertex { position: [-0.5,  0.5,  0.5], tex_coords: [1.0, 0.0], normal: [-1.0, 0.0, 0.0] }, // 23: Top-right
];

#[rustfmt::skip]
const CUBE_INDICES: &[u32] = &[
    0,  1,  2,  2,  3,  0,  // Front
    4,  5,  6,  6,  7,  4,  // Back
    8,  9,  10, 10, 11, 8,  // Top
    12, 13, 14, 14, 15, 12, // Bottom
    16, 17, 18, 18, 19, 16, // Right
    20, 21, 22, 22, 23, 20, // Left,
];

struct Material {
    bind_group: wgpu::BindGroup,
}

struct Mesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    num_indices: u32,

    instance_buffer: wgpu::Buffer,
    num_instances: u32,

    // Keep CPU-side geometry for building the scene BVH
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    instances: Vec<InstanceRaw>,

    material_id: usize,
}

impl Mesh {
    fn new(
        device: &wgpu::Device,
        vertices: &[Vertex],
        indices: &[u32],
        instances: &[InstanceRaw],
        material_id: usize,
    ) -> Self {
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Mesh Vertex Buffer"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Mesh Index Buffer"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::STORAGE,
        });
        let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Mesh Instance Buffer"),
            contents: bytemuck::cast_slice(&instances),
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            vertex_buffer,
            index_buffer,
            num_indices: indices.len() as u32,
            instance_buffer,
            num_instances: instances.len() as u32,
            material_id,
            vertices: vertices.to_vec(),
            indices: indices.to_vec(),
            instances: instances.to_vec(),
        }
    }
}

pub struct State {
    window: Arc<Window>,
    #[allow(dead_code)]
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    #[allow(dead_code)]
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    uniforms: Uniforms,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    last_frame: std::time::Instant,
    yaw: f32,
    pitch: f32,
    camera: Camera,
    depth_view: wgpu::TextureView,
    fps_timer: f32,
    fps_frame: u32,
    meshes: Vec<Mesh>,
    sky: sky::Sky,
    keys: HashSet<KeyCode>,
    mouse_pressed: bool,
    materials: Vec<Material>,
    scene_shadow_bind_group: wgpu::BindGroup,
    physics: physix::PhysicsWorld,
    physics_accumulator: f32,
}

impl State {
    pub async fn new(window: Arc<Window>, display: OwnedDisplayHandle) -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(
            Box::new(display),
        ));

        let surface = instance
            .create_surface(window.clone())
            .expect("failed to create the surface");

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .expect("no suitable GPU adapter found");
        println!("Backend: {}", adapter.get_info().backend);

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .expect("failed to create the device");

        let size = window.inner_size();
        let capabilities = surface.get_capabilities(&adapter);
        let format = capabilities
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(capabilities.formats[0]);

        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .expect("the surface is not supported by this adapter");
        config.format = format;
        config.present_mode = wgpu::PresentMode::Fifo;
        surface.configure(&device, &config);

        let texture_bind_group_layout = create_texture_bind_group_layout(&device);

        let camera = Camera {
            eye: Vec3::new(0.0, 3.0, 15.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            aspect: config.width as f32 / config.height as f32,
            fovy: 45.0_f32.to_radians(),
            znear: 0.1,
            zfar: 1000.0,
        };

        let sky = sky::setup_sky("assets/sky.hdr", &device, &queue, &config, &camera);

        let mut uniforms = Uniforms::new();
        uniforms.update(&camera, Mat4::IDENTITY);

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Uniform buffer"),
            contents: bytemuck::cast_slice(&[uniforms]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Uniform bind group layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Uniform bind group"),
            layout: &uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let depth_view = create_depth_view(&device, &config);

        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));

        let brick_bind_group =
            create_texture_bind_group("ground", "assets/brick.png", &device, &queue);
        let ground_bind_group =
            create_texture_bind_group("ground", "assets/grass.png", &device, &queue);
        let tree_bind_group =
            create_texture_bind_group("tree", "assets/trunk.png", &device, &queue);

        let materials = vec![
            Material {
                bind_group: brick_bind_group,
            },
            Material {
                bind_group: ground_bind_group,
            },
            Material {
                bind_group: tree_bind_group,
            },
        ];

        const GRID: i32 = 10;

        const SPACING: f32 = 3.0;

        let cube_instances: Vec<Instance> = (0..GRID)
            .flat_map(|z| {
                (0..GRID).map(move |x| Instance {
                    position: Vec3::new(
                        (x - GRID / 2) as f32 * SPACING,
                        (z - GRID / 2) as f32 * SPACING,
                        5.0,
                    ),
                    rotation: Quat::from_axis_angle(
                        Vec3::Z,
                        ((x * 7 + z * 13) as f32).to_radians(),
                    ),
                    scale: Vec3::splat(1.0),
                })
            })
            .collect();

        let cube_instance_data: Vec<InstanceRaw> =
            cube_instances.iter().map(Instance::to_raw).collect();

        let plane_instance = vec![Instance {
            position: Vec3::new(0.0, -0.5, 0.0),
            rotation: Quat::IDENTITY,
            scale: Vec3::splat(PLANE_SCALE),
        }];

        // One shared collision geometry for every cube.
        let cube_geometry = Arc::new(physix::Geometry::new(&CUBE_VERTICES, &CUBE_INDICES));

        // Create one physics body for each rendered cube instance.
        let mut physics = physix::PhysicsWorld::new();

        for instance in &cube_instances {
            let body = physix::RigidBody::new(
                Arc::clone(&cube_geometry),
                instance.position,
                instance.rotation,
                instance.scale,
                1.0, // mass
            );

            physics.add_body(body);
        }

        let plane_data: Vec<InstanceRaw> = plane_instance.iter().map(Instance::to_raw).collect();

        let (vertices, indices) =
            crate::model_loader::load_obj("assets/tree.obj").expect("Failed to load model");

        let obj_instance = vec![
            Instance {
                position: Vec3::new(0.0, -0.75, 1.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::splat(1.0),
            },
            Instance {
                position: Vec3::new(7.0, -0.75, 10.0),
                rotation: Quat::from_axis_angle(Vec3::Y, 45.0_f32.to_radians()),
                scale: Vec3::splat(1.0),
            },
        ];

        let obj_instance_data: Vec<InstanceRaw> =
            obj_instance.iter().map(Instance::to_raw).collect();

        let meshes = vec![
            Mesh::new(
                &device,
                &CUBE_VERTICES,
                &CUBE_INDICES,
                &cube_instance_data,
                0,
            ),
            Mesh::new(&device, &PLANE_VERTICES, &PLANE_INDICES, &plane_data, 1),
            Mesh::new(&device, &vertices, &indices, &obj_instance_data, 2),
        ];

        let (scene_vertices, scene_indices) = build_scene_geometry(&meshes);

        let (scene_bvh, scene_triangles) =
            bvh::create_bvh_buffers(&device, &scene_vertices, &scene_indices);

        let scene_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Scene Shadow Vertices"),
            contents: bytemuck::cast_slice(&scene_vertices),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let scene_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Scene Shadow Indices"),
            contents: bytemuck::cast_slice(&scene_indices),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let shadow_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Scene Shadow Bind Group Layout"),
                entries: &[
                    // 0: Scene vertices
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // 1: Scene indices
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // 2: Scene BVH nodes
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // 3: Scene BVH triangle IDs
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let scene_shadow_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Scene Shadow Bind Group"),
            layout: &shadow_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene_vertex_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene_index_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scene_bvh.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scene_triangles.as_entire_binding(),
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pipeline layout"),
            bind_group_layouts: &[
                Some(&texture_bind_group_layout),
                Some(&uniform_bind_group_layout),
                Some(&shadow_bind_group_layout),
                Some(&sky.sky_bind_group_layout),
            ],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("triangle pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(Vertex::desc()), Some(InstanceRaw::desc())],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Self {
            window,
            instance,
            surface,
            adapter,
            device,
            queue,
            config,
            pipeline,
            uniforms,
            uniform_buffer,
            uniform_bind_group,
            last_frame: std::time::Instant::now(),
            yaw: 0.0,
            pitch: -0.2,
            camera,
            depth_view,
            fps_frame: 0,
            fps_timer: 0.0,
            meshes,
            sky,
            keys: HashSet::new(),
            mouse_pressed: false,
            materials,
            scene_shadow_bind_group,
            physics,
            physics_accumulator: 0.0,
        }
    }

    pub fn window(&self) -> &Window {
        &self.window
    }

    pub fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            return;
        }
        self.config.width = new_size.width;
        self.config.height = new_size.height;
        self.surface.configure(&self.device, &self.config);
        self.camera.aspect = self.config.width as f32 / self.config.height as f32;
        self.depth_view = create_depth_view(&self.device, &self.config);
    }

    pub fn input(&mut self, event: &WindowEvent) -> bool {
        match event {
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                self.set_mouse_capture(true);
                true
            }

            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    if key == KeyCode::Escape && event.state == ElementState::Pressed {
                        self.set_mouse_capture(false);
                    } else {
                        match event.state {
                            ElementState::Pressed => {
                                self.keys.insert(key);
                            }
                            ElementState::Released => {
                                self.keys.remove(&key);
                            }
                        }
                    }
                }
                true
            }

            _ => false,
        }
    }

    pub fn set_mouse_capture(&mut self, captured: bool) {
        let window = self.window();

        if captured {
            if !self.mouse_pressed {
                let result = window
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));

                if result.is_ok() {
                    window.set_cursor_visible(false);
                    self.mouse_pressed = true;
                }
            }
        } else if self.mouse_pressed {
            let _ = window.set_cursor_grab(CursorGrabMode::None);

            let size = window.inner_size();
            let center = PhysicalPosition::new(size.width as f64 / 2.0, size.height as f64 / 2.0);
            let _ = window.set_cursor_position(center);

            window.set_cursor_visible(true);

            self.mouse_pressed = false;
        }
    }

    pub fn mouse_move(&mut self, dx: f64, dy: f64) {
        if !self.mouse_pressed {
            return;
        }

        let sensitivity = 0.002;

        self.yaw += dx as f32 * sensitivity;
        self.pitch -= dy as f32 * sensitivity;

        self.pitch = self.pitch.clamp(-1.5, 1.5);
    }

    pub fn update(&mut self) {
        if self.mouse_pressed {
            let size = self.window.inner_size();
            let center = PhysicalPosition::new(size.width as f64 / 2.0, size.height as f64 / 2.0);
            let _ = self.window.set_cursor_position(center);
        }
        let now = std::time::Instant::now();

        let frame_dt = (now - self.last_frame).as_secs_f32();

        self.last_frame = now;

        // Avoid a huge simulation step after a debugger pause or stall.
        let dt = frame_dt.min(0.1);

        self.fps_timer += frame_dt;
        self.fps_frame += 1;

        if self.fps_timer >= 1.0 {
            println!("FPS: {}", self.fps_frame);

            self.fps_frame = 0;
            self.fps_timer = 0.0;
        }

        //physix

        const FIXED_DT: f32 = 1.0 / 120.0;

        self.physics_accumulator += dt;

        while self.physics_accumulator >= FIXED_DT {
            self.physics.step(FIXED_DT);

            self.physics_accumulator -= FIXED_DT;
        }

        //movement
        let forward = self.camera.forward(self.yaw, self.pitch);

        let right = forward.cross(Vec3::Y).normalize();

        let mut movement = Vec3::ZERO;

        // Forward / backward
        if self.keys.contains(&KeyCode::KeyW) {
            movement += forward;
        }
        if self.keys.contains(&KeyCode::KeyS) {
            movement -= forward;
        }

        // Left / right
        if self.keys.contains(&KeyCode::KeyA) {
            movement -= right;
        }
        if self.keys.contains(&KeyCode::KeyD) {
            movement += right;
        }

        // Up / down
        if self.keys.contains(&KeyCode::Space) {
            movement += Vec3::Y;
        }
        if self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight) {
            movement -= Vec3::Y;
        }

        // Normalize to prevent faster diagonal movement
        if movement.length_squared() > 0.0 {
            movement = movement.normalize();
        }

        let speed = 10.0;

        self.camera.eye += movement * speed * dt;

        // Update where the camera looks
        self.camera.target = self.camera.eye + forward;

        //Uniforms

        self.uniforms.view_proj = self.camera.build_view_projection();
        self.uniforms.cam_pos = self.camera.eye.extend(1.0);
        self.queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::cast_slice(&[self.uniforms]),
        );
        let sky_uniforms = SkyUniforms {
            inv_view_proj: self.camera.build_view_projection().inverse(),
            camera_position: self.camera.eye.extend(1.0),
        };

        self.queue.write_buffer(
            &self.sky.sky_uniform_buffer,
            0,
            bytemuck::bytes_of(&sky_uniforms),
        );

        let instance_data: Vec<InstanceRaw> = self
            .physics
            .bodies
            .iter()
            .map(|body| InstanceRaw {
                model: body.model_matrix(),
            })
            .collect();

        let cube_mesh = &self.meshes[0];

        self.queue.write_buffer(
            &cube_mesh.instance_buffer,
            0,
            bytemuck::cast_slice(&instance_data),
        );
    }

    pub fn render(&mut self) {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            _ => return,
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });

            // Draw sky first
            pass.set_pipeline(&self.sky.sky_pipeline);
            pass.set_bind_group(0, &self.sky.sky_bind_group, &[]);
            pass.set_bind_group(1, &self.sky.sky_uniform_bind_group, &[]);

            pass.draw(0..3, 0..1);

            // Draw normal meshes
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(1, &self.uniform_bind_group, &[]);
            pass.set_bind_group(2, &self.scene_shadow_bind_group, &[]);
            pass.set_bind_group(3, &self.sky.sky_bind_group, &[]);

            for mesh in &self.meshes {
                let material = &self.materials[mesh.material_id];

                pass.set_bind_group(0, &material.bind_group, &[]);

                pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                pass.set_vertex_buffer(1, mesh.instance_buffer.slice(..));

                pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);

                pass.draw_indexed(0..mesh.num_indices, 0, 0..mesh.num_instances);
            }
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        self.queue.present(frame);
    }
}

fn build_scene_geometry(meshes: &[Mesh]) -> (Vec<Vertex>, Vec<u32>) {
    let mut scene_vertices = Vec::new();
    let mut scene_indices = Vec::new();

    for mesh in meshes {
        for instance in &mesh.instances {
            let model = instance.model;
            let vertex_offset = scene_vertices.len() as u32;

            // Transform every vertex into world space
            for vertex in &mesh.vertices {
                let mut world_vertex = *vertex;

                let position = Vec3::from_array(vertex.position);
                world_vertex.position = model.transform_point3(position).to_array();

                // Normals are not used by the BVH, but transform them too
                let normal = Vec3::from_array(vertex.normal);
                world_vertex.normal = (model.inverse().transpose().transform_vector3(normal))
                    .normalize()
                    .to_array();

                scene_vertices.push(world_vertex);
            }

            // Append triangles with the appropriate vertex offset
            for &index in &mesh.indices {
                scene_indices.push(vertex_offset + index);
            }
        }
    }

    (scene_vertices, scene_indices)
}
