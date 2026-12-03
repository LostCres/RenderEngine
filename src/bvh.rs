use crate::state::Vertex;
use bytemuck::Zeroable;
use glam::Vec3;
use wgpu::util::DeviceExt;

#[repr(C, align(16))]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BvhNode {
    pub min: [f32; 3],
    pub left_first: u32,

    pub max: [f32; 3],
    pub right_child: u32,

    pub tri_count: u32,
    pub padding: [u32; 3],
}

const MAX_LEAF_TRIANGLES: usize = 4;
const BIN_COUNT: usize = 12;

#[derive(Clone, Copy)]
struct Bin {
    min: Vec3,
    max: Vec3,
    count: usize,
}

impl Bin {
    fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
            count: 0,
        }
    }

    fn add(&mut self, min: Vec3, max: Vec3) {
        self.min = self.min.min(min);
        self.max = self.max.max(max);
        self.count += 1;
    }

    fn merge(&mut self, other: Self) {
        if other.count == 0 {
            return;
        }

        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
        self.count += other.count;
    }
}

pub fn triangle_bounds(vertices: &[Vertex], indices: &[u32], triangle: u32) -> (Vec3, Vec3, Vec3) {
    let offset = triangle as usize * 3;

    let a = Vec3::from_array(vertices[indices[offset] as usize].position);
    let b = Vec3::from_array(vertices[indices[offset + 1] as usize].position);
    let c = Vec3::from_array(vertices[indices[offset + 2] as usize].position);

    let min = a.min(b).min(c);
    let max = a.max(b).max(c);
    let centroid = (a + b + c) / 3.0;

    (min, max, centroid)
}

fn surface_area(min: Vec3, max: Vec3) -> f32 {
    let extent = (max - min).max(Vec3::ZERO);

    2.0 * (extent.x * extent.y + extent.y * extent.z + extent.z * extent.x)
}

fn get_bin_index(centroid: f32, min: f32, extent: f32) -> usize {
    let normalized = (centroid - min) / extent;

    ((normalized * BIN_COUNT as f32) as usize).min(BIN_COUNT - 1)
}

fn find_sah_split(
    vertices: &[Vertex],
    indices: &[u32],
    triangle_ids: &[u32],
    start: usize,
    end: usize,
    centroid_min: Vec3,
    centroid_max: Vec3,
    parent_min: Vec3,
    parent_max: Vec3,
) -> Option<(usize, usize)> {
    let parent_area = surface_area(parent_min, parent_max);

    if parent_area <= 1e-12 {
        return None;
    }

    let centroid_extent = centroid_max - centroid_min;

    let mut best_cost = f32::INFINITY;
    let mut best_split = None;

    // Evaluate all three axes.
    for axis in 0..3 {
        let extent = centroid_extent[axis];

        if extent <= 1e-6 {
            continue;
        }

        // Populate bins.
        let mut bins = [Bin::empty(); BIN_COUNT];

        for i in start..end {
            let (min, max, centroid) = triangle_bounds(vertices, indices, triangle_ids[i]);

            let bin_index = get_bin_index(centroid[axis], centroid_min[axis], extent);

            bins[bin_index].add(min, max);
        }

        // Build prefix and suffix bounds.
        let mut left_bins = [Bin::empty(); BIN_COUNT];
        let mut right_bins = [Bin::empty(); BIN_COUNT];

        let mut left = Bin::empty();

        for i in 0..BIN_COUNT {
            left.merge(bins[i]);
            left_bins[i] = left;
        }

        let mut right = Bin::empty();

        for i in (0..BIN_COUNT).rev() {
            right.merge(bins[i]);
            right_bins[i] = right;
        }

        // Evaluate each possible bin boundary.
        for split in 0..BIN_COUNT - 1 {
            let left = left_bins[split];
            let right = right_bins[split + 1];

            if left.count == 0 || right.count == 0 {
                continue;
            }

            let left_area = surface_area(left.min, left.max);
            let right_area = surface_area(right.min, right.max);

            // SAH cost without the constant traversal cost.
            let cost =
                (left_area * left.count as f32 + right_area * right.count as f32) / parent_area;

            if cost < best_cost {
                best_cost = cost;
                best_split = Some((axis, split));
            }
        }
    }

    best_split
}

fn build_bvh_node(
    vertices: &[Vertex],
    indices: &[u32],
    triangle_ids: &mut [u32],
    start: usize,
    end: usize,
    nodes: &mut Vec<BvhNode>,
) -> u32 {
    let node_index = nodes.len() as u32;
    nodes.push(BvhNode::zeroed());

    let mut bounds_min = Vec3::splat(f32::INFINITY);
    let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);

    let mut centroid_min = Vec3::splat(f32::INFINITY);
    let mut centroid_max = Vec3::splat(f32::NEG_INFINITY);

    for i in start..end {
        let (min, max, centroid) = triangle_bounds(vertices, indices, triangle_ids[i]);

        bounds_min = bounds_min.min(min);
        bounds_max = bounds_max.max(max);

        centroid_min = centroid_min.min(centroid);
        centroid_max = centroid_max.max(centroid);
    }

    let count = end - start;

    nodes[node_index as usize].min = bounds_min.to_array();
    nodes[node_index as usize].max = bounds_max.to_array();

    // Leaf node.
    if count <= MAX_LEAF_TRIANGLES {
        nodes[node_index as usize].left_first = start as u32;
        nodes[node_index as usize].tri_count = count as u32;
        return node_index;
    }

    // Find the best SAH split.
    let sah_split = find_sah_split(
        vertices,
        indices,
        triangle_ids,
        start,
        end,
        centroid_min,
        centroid_max,
        bounds_min,
        bounds_max,
    );

    let mid = if let Some((axis, split_bin)) = sah_split {
        let extent = centroid_max[axis] - centroid_min[axis];

        // Sort by bin index.
        triangle_ids[start..end].sort_by_key(|&triangle| {
            let centroid = triangle_bounds(vertices, indices, triangle).2;

            get_bin_index(centroid[axis], centroid_min[axis], extent)
        });

        // Find the boundary between the selected bins.
        let split_index = triangle_ids[start..end].partition_point(|&triangle| {
            let centroid = triangle_bounds(vertices, indices, triangle).2;

            get_bin_index(centroid[axis], centroid_min[axis], extent) <= split_bin
        });

        start + split_index
    } else {
        // Degenerate centroid bounds: use median split.
        let extent = centroid_max - centroid_min;

        let axis = if extent.x > extent.y && extent.x > extent.z {
            0
        } else if extent.y > extent.z {
            1
        } else {
            2
        };

        triangle_ids[start..end].sort_by(|a, b| {
            let ca = triangle_bounds(vertices, indices, *a).2[axis];
            let cb = triangle_bounds(vertices, indices, *b).2[axis];

            ca.total_cmp(&cb)
        });

        start + count / 2
    };

    // Safety fallback: never create an empty child.
    let mid = if mid <= start || mid >= end {
        triangle_ids[start..end].sort_by(|a, b| {
            let ca = triangle_bounds(vertices, indices, *a).2;
            let cb = triangle_bounds(vertices, indices, *b).2;

            ca.x.total_cmp(&cb.x)
        });

        start + count / 2
    } else {
        mid
    };

    let left = build_bvh_node(vertices, indices, triangle_ids, start, mid, nodes);

    let right = build_bvh_node(vertices, indices, triangle_ids, mid, end, nodes);

    nodes[node_index as usize].left_first = left;
    nodes[node_index as usize].right_child = right;

    node_index
}

pub fn build_bvh(vertices: &[Vertex], indices: &[u32]) -> (Vec<BvhNode>, Vec<u32>) {
    let triangle_count = indices.len() / 3;

    let mut triangle_ids: Vec<u32> = (0..triangle_count as u32).collect();

    let mut nodes = Vec::new();

    if triangle_count > 0 {
        build_bvh_node(
            vertices,
            indices,
            &mut triangle_ids,
            0,
            triangle_count,
            &mut nodes,
        );
    }

    (nodes, triangle_ids)
}

pub fn create_bvh_buffers(
    device: &wgpu::Device,
    vertices: &[Vertex],
    indices: &[u32],
) -> (wgpu::Buffer, wgpu::Buffer) {
    let (nodes, triangle_ids) = build_bvh(vertices, indices);

    let node_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("BVH Nodes"),
        contents: bytemuck::cast_slice(&nodes),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let triangle_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("BVH Triangle IDs"),
        contents: bytemuck::cast_slice(&triangle_ids),
        usage: wgpu::BufferUsages::STORAGE,
    });

    (node_buffer, triangle_buffer)
}
