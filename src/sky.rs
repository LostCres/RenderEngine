use crate::state::Camera;
use crate::state::DEPTH_FORMAT;
use glam::{Mat4, Vec4};
use std::fs;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkyUniforms {
    pub inv_view_proj: Mat4,
    pub camera_position: Vec4,
}

pub struct Sky {
    pub sky_pipeline: wgpu::RenderPipeline,
    pub sky_uniform_buffer: wgpu::Buffer,
    pub sky_uniform_bind_group: wgpu::BindGroup,
    pub sky_bind_group: wgpu::BindGroup,
    pub sky_bind_group_layout: wgpu::BindGroupLayout,
}

pub fn setup_sky(
    path: &str,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    config: &wgpu::SurfaceConfiguration,
    camera: &Camera,
) -> Sky {
    let hdr_bytes = fs::read(path).expect("failed to read hdr file");

    let hdr_image = image::load_from_memory_with_format(&hdr_bytes, image::ImageFormat::Hdr)
        .expect("Failed to load HDRI")
        .to_rgba32f();

    let (width, height) = hdr_image.dimensions();
    let pixels = hdr_image.into_raw();

    let hdr_pixels: Vec<half::f16> = pixels
        .into_iter()
        .map(|v| {
            let clamped = if v.is_nan() {
                0.0
            } else {
                v.clamp(0.0, 65504.0)
            };
            half::f16::from_f32(clamped)
        })
        .collect();

    let hdr_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("HDRI Texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &hdr_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&hdr_pixels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 8), // 4 channels × 2 bytes
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );

    let hdr_view = hdr_texture.create_view(&wgpu::TextureViewDescriptor::default());

    let hdr_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("HDRI Sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Nearest,
        ..Default::default()
    });

    let sky_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Sky Bind Group Layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });

    let sky_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Sky Bind Group"),
        layout: &sky_bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&hdr_sampler),
            },
        ],
    });

    let sky_uniforms = SkyUniforms {
        inv_view_proj: camera.build_view_projection().inverse(),
        camera_position: camera.eye.extend(1.0),
    };

    let sky_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Sky Uniform Buffer"),
        contents: bytemuck::bytes_of(&sky_uniforms),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });

    let sky_uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Sky Uniform Layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });

    let sky_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Sky Uniform Bind Group"),
        layout: &sky_uniform_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: sky_uniform_buffer.as_entire_binding(),
        }],
    });

    let sky_shader = device.create_shader_module(wgpu::include_wgsl!("sky.wgsl"));

    let sky_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Sky Pipeline Layout"),
        bind_group_layouts: &[Some(&sky_bind_group_layout), Some(&sky_uniform_layout)],
        immediate_size: 0,
    });

    let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("Sky Pipeline"),
        layout: Some(&sky_pipeline_layout),

        vertex: wgpu::VertexState {
            module: &sky_shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },

        fragment: Some(wgpu::FragmentState {
            module: &sky_shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: config.format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),

        primitive: wgpu::PrimitiveState {
            cull_mode: None,
            ..Default::default()
        },

        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),

        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    Sky {
        sky_pipeline,
        sky_uniform_buffer,
        sky_uniform_bind_group,
        sky_bind_group,
        sky_bind_group_layout,
    }
}
