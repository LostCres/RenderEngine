use crate::state::Vertex;
use glam::Vec3;
use std::path::Path;

#[allow(dead_code)]
pub fn load_obj(
    path: impl AsRef<Path>,
) -> Result<(Vec<Vertex>, Vec<u32>), Box<dyn std::error::Error>> {
    let options = tobj::LoadOptions {
        triangulate: true,
        single_index: true,
        ..Default::default()
    };
    let path = path.as_ref();

    let (models, _materials) = tobj::load_obj(path, &options)?;

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for model in models {
        let mesh = model.mesh;

        let base_index = vertices.len() as u32;

        // Generate normals if the OBJ doesn't contain them.
        let mut normals = vec![Vec3::ZERO; mesh.positions.len() / 3];

        if !mesh.normals.is_empty() {
            for (i, normal) in mesh.normals.chunks_exact(3).enumerate() {
                normals[i] = Vec3::new(normal[0], normal[1], normal[2]);
            }
        } else {
            for triangle in mesh.indices.chunks_exact(3) {
                let get_position = |index: u32| {
                    let i = index as usize * 3;
                    Vec3::new(
                        mesh.positions[i],
                        mesh.positions[i + 1],
                        mesh.positions[i + 2],
                    )
                };

                let a = get_position(triangle[0]);
                let b = get_position(triangle[1]);
                let c = get_position(triangle[2]);

                let normal = (b - a).cross(c - a);

                for &index in triangle {
                    normals[index as usize] += normal;
                }
            }

            for normal in &mut normals {
                *normal = normal.normalize_or_zero();
            }
        }

        // Convert OBJ vertices into your Vertex structure.
        for i in 0..mesh.positions.len() / 3 {
            let p = i * 3;
            let uv = i * 2;

            let position = [
                mesh.positions[p],
                mesh.positions[p + 1],
                mesh.positions[p + 2],
            ];

            let tex_coords = if mesh.texcoords.len() >= uv + 2 {
                [mesh.texcoords[uv], 1.0 - mesh.texcoords[uv + 1]]
            } else {
                [0.0, 0.0]
            };

            vertices.push(Vertex {
                position,
                tex_coords,
                normal: normals[i].to_array(),
            });
        }

        // OBJ indices are local to each model.
        indices.extend(mesh.indices.iter().map(|&i| i + base_index));
    }

    Ok((vertices, indices))
}

#[allow(dead_code)]
pub fn load_gltf(
    path: impl AsRef<Path>,
) -> Result<(Vec<Vertex>, Vec<u32>), Box<dyn std::error::Error>> {
    let (document, buffers, _) = gltf::import(path)?;

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for mesh in document.meshes() {
        for primitive in mesh.primitives() {
            let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));

            let positions = reader.read_positions().ok_or("Missing vertex positions")?;

            let normals = reader.read_normals();
            let tex_coords = reader.read_tex_coords(0);

            let base_vertex = vertices.len() as u32;

            let positions: Vec<_> = positions.collect();
            let normals: Option<Vec<_>> = normals.map(|n| n.collect());

            let tex_coords: Option<Vec<_>> = tex_coords.map(|uv| uv.into_f32().collect());

            for i in 0..positions.len() {
                let position = positions[i];

                let normal = normals.as_ref().map(|n| n[i]).unwrap_or([0.0, 1.0, 0.0]);

                let uv = tex_coords.as_ref().map(|uv| uv[i]).unwrap_or([0.0, 0.0]);

                vertices.push(Vertex {
                    position,
                    tex_coords: uv,
                    normal,
                });
            }

            if let Some(primitive_indices) = reader.read_indices() {
                indices.extend(primitive_indices.into_u32().map(|i| i + base_vertex));
            }
        }
    }

    Ok((vertices, indices))
}
