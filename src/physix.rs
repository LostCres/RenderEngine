use crate::{
    bvh::{self, BvhNode},
    state::Vertex,
};

use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
pub struct Contact {
    pub point: Vec3,
    pub normal: Vec3,
    pub penetration: f32,
}
pub struct AABB {
    pub min: Vec3,
    pub max: Vec3,
}

pub struct Geometry {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,

    pub bvh_nodes: Vec<BvhNode>,
    pub triangle_ids: Vec<u32>,

    pub bounds: AABB,
}

impl Geometry {
    pub fn new(vertices: &[Vertex], indices: &[u32]) -> Self {
        let (bvh_nodes, triangle_ids) = bvh::build_bvh(vertices, indices);

        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);

        for vertex in vertices {
            let p = Vec3::from_array(vertex.position);

            min = min.min(p);
            max = max.max(p);
        }

        Self {
            vertices: vertices.to_vec(),
            indices: indices.to_vec(),
            bvh_nodes,
            triangle_ids,
            bounds: AABB { min, max },
        }
    }
}

pub struct RigidBody {
    pub geometry: Arc<Geometry>,

    // Transform
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,

    // Linear dynamics
    pub velocity: Vec3,
    pub force: Vec3,

    // Angular dynamics
    pub angular_velocity: Vec3,
    pub torque: Vec3,

    // Mass
    pub mass: f32,
    pub inv_mass: f32,
}

impl RigidBody {
    pub fn new(
        geometry: Arc<Geometry>,
        position: Vec3,
        rotation: Quat,
        scale: Vec3,
        mass: f32,
    ) -> Self {
        let inv_mass = if mass > 0.0 { 1.0 / mass } else { 0.0 };

        Self {
            geometry,

            position,
            rotation,
            scale,

            velocity: Vec3::ZERO,
            force: Vec3::ZERO,

            angular_velocity: Vec3::ZERO,
            torque: Vec3::ZERO,

            mass,
            inv_mass,
        }
    }

    pub fn model_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }

    pub fn apply_force(&mut self, force: Vec3) {
        self.force += force;
    }

    pub fn inverse_inertia_world(&self, v: Vec3) -> Vec3 {
        if self.inv_mass == 0.0 {
            return Vec3::ZERO;
        }

        let bounds = &self.geometry.bounds;

        // Local half-extents, including body scale.
        let half = (bounds.max - bounds.min) * 0.5 * self.scale;

        let x2 = half.x * half.x;
        let y2 = half.y * half.y;
        let z2 = half.z * half.z;

        // Inverse diagonal box inertia tensor.
        let inv_ix = 3.0 * self.inv_mass / (y2 + z2);
        let inv_iy = 3.0 * self.inv_mass / (x2 + z2);
        let inv_iz = 3.0 * self.inv_mass / (x2 + y2);

        // Transform the vector into local space.
        let local = self.rotation.conjugate() * v;

        // Apply inverse inertia in local space.
        let local_result = Vec3::new(local.x * inv_ix, local.y * inv_iy, local.z * inv_iz);

        // Transform back into world space.
        self.rotation * local_result
    }

    pub fn world_aabb(&self) -> (Vec3, Vec3) {
        let bounds = &self.geometry.bounds;
        let model = self.model_matrix();

        let min = bounds.min;
        let max = bounds.max;

        // The 8 corners of the local-space AABB.
        let corners = [
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(min.x, max.y, min.z),
            Vec3::new(max.x, max.y, min.z),
            Vec3::new(min.x, min.y, max.z),
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(min.x, max.y, max.z),
            Vec3::new(max.x, max.y, max.z),
        ];

        let mut world_min = Vec3::splat(f32::INFINITY);
        let mut world_max = Vec3::splat(f32::NEG_INFINITY);

        for corner in corners {
            let world = model.transform_point3(corner);

            world_min = world_min.min(world);
            world_max = world_max.max(world);
        }

        (world_min, world_max)
    }

    pub fn world_vertices(&self) -> Vec<Vec3> {
        let model = self.model_matrix();

        self.geometry
            .vertices
            .iter()
            .map(|vertex| model.transform_point3(Vec3::from_array(vertex.position)))
            .collect()
    }
}

fn project_vertices(vertices: &[Vec3], axis: Vec3) -> (f32, f32) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;

    for vertex in vertices {
        let projection = vertex.dot(axis);
        min = min.min(projection);
        max = max.max(projection);
    }

    (min, max)
}

fn sat_contact(a: &RigidBody, b: &RigidBody) -> Option<Contact> {
    let a_vertices = a.world_vertices();
    let b_vertices = b.world_vertices();

    let mut axes = Vec::new();
    let mut a_edges = Vec::new();
    let mut b_edges = Vec::new();

    for (body, vertices, edges) in [
        (a, &a_vertices, &mut a_edges),
        (b, &b_vertices, &mut b_edges),
    ] {
        for triangle in body.geometry.indices.chunks_exact(3) {
            let v0 = vertices[triangle[0] as usize];
            let v1 = vertices[triangle[1] as usize];
            let v2 = vertices[triangle[2] as usize];

            let e0 = v1 - v0;
            let e1 = v2 - v1;
            let e2 = v0 - v2;

            let normal = e0.cross(v2 - v0);

            if normal.length_squared() > 1e-8 {
                axes.push(normal.normalize());
            }

            for edge in [e0, e1, e2] {
                if edge.length_squared() > 1e-8 {
                    edges.push(edge.normalize());
                }
            }
        }
    }

    for edge_a in &a_edges {
        for edge_b in &b_edges {
            let axis = edge_a.cross(*edge_b);

            if axis.length_squared() > 1e-8 {
                axes.push(axis.normalize());
            }
        }
    }

    let center_a = a.position;
    let center_b = b.position;

    let mut smallest_overlap = f32::INFINITY;
    let mut best_axis = Vec3::ZERO;

    for mut axis in axes {
        if axis.length_squared() < 1e-8 {
            continue;
        }

        axis = axis.normalize();

        let (a_min, a_max) = project_vertices(&a_vertices, axis);
        let (b_min, b_max) = project_vertices(&b_vertices, axis);

        let overlap = a_max.min(b_max) - a_min.max(b_min);

        if overlap < 0.0 {
            return None;
        }

        if overlap < smallest_overlap {
            smallest_overlap = overlap;
            best_axis = axis;
        }
    }

    if best_axis == Vec3::ZERO {
        return None;
    }

    // Make the normal point from A toward B.
    if (center_b - center_a).dot(best_axis) < 0.0 {
        best_axis = -best_axis;
    }

    // Initial approximate contact point.
    let support_a = a_vertices
        .iter()
        .copied()
        .max_by(|x, y| x.dot(best_axis).total_cmp(&y.dot(best_axis)))?;

    let support_b = b_vertices
        .iter()
        .copied()
        .min_by(|x, y| x.dot(best_axis).total_cmp(&y.dot(best_axis)))?;

    Some(Contact {
        point: (support_a + support_b) * 0.5,
        normal: best_axis,
        penetration: smallest_overlap,
    })
}

fn aabb_overlap(a_min: Vec3, a_max: Vec3, b_min: Vec3, b_max: Vec3) -> bool {
    a_min.x <= b_max.x
        && a_max.x >= b_min.x
        && a_min.y <= b_max.y
        && a_max.y >= b_min.y
        && a_min.z <= b_max.z
        && a_max.z >= b_min.z
}

pub struct PhysicsWorld {
    pub bodies: Vec<RigidBody>,
    pub gravity: Vec3,
    pub floor_y: f32,
}

impl PhysicsWorld {
    pub fn new() -> Self {
        Self {
            bodies: Vec::new(),
            gravity: Vec3::new(0.0, -9.81, 0.0),
            floor_y: -0.5,
        }
    }

    pub fn add_body(&mut self, body: RigidBody) {
        self.bodies.push(body);
    }

    pub fn step(&mut self, dt: f32) {
        // 1. Integrate all bodies.
        for body in &mut self.bodies {
            integrate(body, self.gravity, dt);
        }

        // 2. Resolve floor collisions.
        for body in &mut self.bodies {
            resolve_floor(body, self.floor_y);
        }

        // 3. Find potentially colliding pairs.
        let pairs = self.broadphase_pairs();

        // 4. Run narrow phase and resolve actual collisions.
        for (i, j) in pairs {
            let contact = {
                let a = &self.bodies[i];
                let b = &self.bodies[j];

                sat_contact(a, b)
            };

            if let Some(contact) = contact {
                let (left, right) = self.bodies.split_at_mut(j);

                let a = &mut left[i];
                let b = &mut right[0];

                resolve_pair(a, b, contact);
            }
        }
    }

    pub fn broadphase_pairs(&self) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();

        for i in 0..self.bodies.len() {
            for j in (i + 1)..self.bodies.len() {
                let a = &self.bodies[i];
                let b = &self.bodies[j];

                // Static bodies cannot collide with other static bodies.
                if a.inv_mass == 0.0 && b.inv_mass == 0.0 {
                    continue;
                }

                let (a_min, a_max) = a.world_aabb();
                let (b_min, b_max) = b.world_aabb();

                if aabb_overlap(a_min, a_max, b_min, b_max) {
                    pairs.push((i, j));
                }
            }
        }

        pairs
    }
}

pub fn integrate(body: &mut RigidBody, gravity: Vec3, dt: f32) {
    if body.inv_mass == 0.0 {
        body.force = Vec3::ZERO;
        body.torque = Vec3::ZERO;
        return;
    }

    // Linear integration
    let acceleration = gravity + body.force * body.inv_mass;

    body.velocity += acceleration * dt;
    body.position += body.velocity * dt;

    // Angular integration
    body.rotation =
        (Quat::from_scaled_axis(body.angular_velocity * dt) * body.rotation).normalize();

    // Clear accumulated forces
    body.force = Vec3::ZERO;
    body.torque = Vec3::ZERO;
}

fn resolve_floor(body: &mut RigidBody, floor_y: f32) {
    if body.inv_mass == 0.0 {
        return;
    }

    let model = body.model_matrix();

    // Transform geometry vertices into world space.
    let world_vertices: Vec<Vec3> = body
        .geometry
        .vertices
        .iter()
        .map(|vertex| model.transform_point3(Vec3::from_array(vertex.position)))
        .collect();

    let lowest_y = world_vertices
        .iter()
        .map(|v| v.y)
        .fold(f32::INFINITY, f32::min);

    let slop = 0.01;

    if lowest_y > floor_y + slop {
        return;
    }

    // Find the vertices belonging to the bottom contact face.
    let epsilon = 0.001;

    let contact_points: Vec<Vec3> = world_vertices
        .iter()
        .filter(|v| v.y <= lowest_y + epsilon)
        .copied()
        .collect();

    if contact_points.is_empty() {
        return;
    }

    let mut contact = contact_points
        .iter()
        .copied()
        .fold(Vec3::ZERO, |sum, p| sum + p)
        / contact_points.len() as f32;

    // Positional correction.
    let penetration = (floor_y - lowest_y).max(0.0);

    if penetration > 0.0 {
        body.position.y += penetration;
        contact.y += penetration;
    }

    let normal = Vec3::Y;
    let r = contact - body.position;

    // Velocity at the contact point.
    let contact_velocity = body.velocity + body.angular_velocity.cross(r);

    let normal_velocity = contact_velocity.dot(normal);

    // Only apply an impulse if moving into the floor.
    if normal_velocity >= 0.0 {
        return;
    }

    // Reduce restitution for slow impacts to prevent jitter.
    let restitution = if normal_velocity.abs() > 1.0 {
        0.05
    } else {
        0.0
    };

    let r_cross_n = r.cross(normal);
    let angular_effect = body.inverse_inertia_world(r_cross_n);

    let denominator = body.inv_mass + normal.dot(angular_effect.cross(r));

    if denominator <= 0.0 {
        return;
    }

    let impulse_magnitude = -(1.0 + restitution) * normal_velocity / denominator;

    let impulse = normal * impulse_magnitude;

    // Apply linear and angular impulses.
    // Apply normal impulse.
    body.velocity += impulse * body.inv_mass;

    body.angular_velocity += body.inverse_inertia_world(r.cross(impulse));

    // Calculate velocity after normal impulse.
    let velocity_after_normal = body.velocity + body.angular_velocity.cross(r);

    // Remove the normal component to get tangential velocity.
    let tangent_velocity = velocity_after_normal - normal * velocity_after_normal.dot(normal);

    let tangent_speed = tangent_velocity.length();

    if tangent_speed > 0.0001 {
        let tangent = tangent_velocity / tangent_speed;

        let r_cross_t = r.cross(tangent);
        let angular_effect = body.inverse_inertia_world(r_cross_t);

        let tangent_denominator = body.inv_mass + tangent.dot(angular_effect.cross(r));

        if tangent_denominator > 0.0 {
            let friction_impulse_magnitude = -tangent_speed / tangent_denominator;

            let mu = 0.8;

            // Coulomb friction: clamp friction to the normal impulse.
            let max_friction = mu * impulse_magnitude;

            let friction_magnitude = friction_impulse_magnitude.clamp(-max_friction, max_friction);

            let friction_impulse = tangent * friction_magnitude;

            body.velocity += friction_impulse * body.inv_mass;

            body.angular_velocity += body.inverse_inertia_world(r.cross(friction_impulse));
        }
    }
    // Remove tiny residual velocities while resting on the floor.
    if body.velocity.length_squared() < 0.0001 {
        body.velocity = Vec3::ZERO;
    }

    if body.angular_velocity.length_squared() < 0.0001 {
        body.angular_velocity = Vec3::ZERO;
    }
}

fn resolve_pair(a: &mut RigidBody, b: &mut RigidBody, contact: Contact) {
    let normal = contact.normal;
    let point = contact.point;

    let ra = point - a.position;
    let rb = point - b.position;

    // Velocity at the contact point on each body.
    let va = a.velocity + a.angular_velocity.cross(ra);
    let vb = b.velocity + b.angular_velocity.cross(rb);

    let relative_velocity = vb - va;
    let normal_speed = relative_velocity.dot(normal);

    // Correct positional penetration.
    let slop = 0.01;
    let percent = 0.4;

    let inverse_mass_sum = a.inv_mass + b.inv_mass;

    if inverse_mass_sum > 0.0 {
        let correction =
            normal * ((contact.penetration - slop).max(0.0) * percent / inverse_mass_sum);

        a.position -= correction * a.inv_mass;
        b.position += correction * b.inv_mass;
    }

    // Bodies are already separating.
    if normal_speed > 0.0 {
        return;
    }

    let ra_cross_n = ra.cross(normal);
    let rb_cross_n = rb.cross(normal);

    let angular_a = a.inverse_inertia_world(ra_cross_n);
    let angular_b = b.inverse_inertia_world(rb_cross_n);

    let denominator =
        a.inv_mass + b.inv_mass + normal.dot(angular_a.cross(ra) + angular_b.cross(rb));

    if denominator <= 1e-8 {
        return;
    }

    let restitution = 0.15;

    let j = -(1.0 + restitution) * normal_speed / denominator;
    let impulse = normal * j;

    // Apply opposite impulses.
    a.velocity -= impulse * a.inv_mass;
    b.velocity += impulse * b.inv_mass;

    a.angular_velocity -= a.inverse_inertia_world(ra.cross(impulse));

    b.angular_velocity += b.inverse_inertia_world(rb.cross(impulse));

    // Friction impulse.
    let va = a.velocity + a.angular_velocity.cross(ra);
    let vb = b.velocity + b.angular_velocity.cross(rb);

    let relative_velocity = vb - va;
    let tangent_velocity = relative_velocity - normal * relative_velocity.dot(normal);

    if tangent_velocity.length_squared() > 1e-8 {
        let tangent = tangent_velocity.normalize();

        let ra_cross_t = ra.cross(tangent);
        let rb_cross_t = rb.cross(tangent);

        let angular_a = a.inverse_inertia_world(ra_cross_t);
        let angular_b = b.inverse_inertia_world(rb_cross_t);

        let tangent_denominator =
            a.inv_mass + b.inv_mass + tangent.dot(angular_a.cross(ra) + angular_b.cross(rb));

        if tangent_denominator > 1e-8 {
            let jt = -relative_velocity.dot(tangent) / tangent_denominator;

            let friction = 0.6;
            let jt = jt.clamp(-friction * j, friction * j);

            let friction_impulse = tangent * jt;

            a.velocity -= friction_impulse * a.inv_mass;
            b.velocity += friction_impulse * b.inv_mass;

            a.angular_velocity -= a.inverse_inertia_world(ra.cross(friction_impulse));

            b.angular_velocity += b.inverse_inertia_world(rb.cross(friction_impulse));
        }
    }
}
