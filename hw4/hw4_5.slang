[shader("compute")]
[numthreads(64, 1, 1)]
void detect_collision(uint tid : SV_DispatchThreadID,
                      StructuredBuffer<float3> positions,
                      StructuredBuffer<float> inv_masses,
                      // Plane stores (a, b, c, d) where ax+by+cz=d
                      // a, b, c are normalized to a unit 3D vector
                      StructuredBuffer<float4> planes,
                      // Sphere stores center (xyz) + radius (w)
                      StructuredBuffer<float4> spheres,
                      // Contact plane: dot(n, x) = d, with unit normal n
                      // Set to (0, 0, 0, 0) if there is no contact
                      RWStructuredBuffer<float4> contact_planes,
                      uniform uint num_particles,
                      uniform uint num_planes,
                      uniform uint num_spheres,
                      // How much should we shift the generated 
                      // contact plane in the normal direction
                      // (similar to how we shifted the floor by 0.03
                      //  earlier)
                      uniform float collision_distance,
                      // When the signed distance function
                      // evaluates to a value below 
                      // contact_margin + collision_distance
                      // (even when it's positive), we count the
                      // particle to be inside the collider and
                      // a collision event has happened.
                      uniform float contact_margin) {
    if (tid >= num_particles) {
        return;
    }

    float3 particle = positions[tid];
    float min_dist = contact_margin + collision_distance;
    float4 contact_plane = float4(0.0);

    for (int i = 0; i < num_planes; i++) {
        float4 plane = planes[i];
        float3 normal = plane.xyz;
        float signed_dist = plane_signed_dist(particle, plane);
        if (signed_dist < min_dist) {
            min_dist = signed_dist;
            contact_plane = float4(normal, plane.w + collision_distance);
        }
    }

    for (int i = 0; i < num_spheres; i++) {
        float4 sphere = spheres[i];
        float signed_dist = length(particle - sphere.xyz) - sphere.w;
        if (signed_dist < min_dist) {
            min_dist = signed_dist;
            float3 normal = normalize(particle - sphere.xyz);
            float3 contact_point = sphere.xyz + normal * sphere.w;
            contact_plane = float4(normal, dot(contact_point, normal) + collision_distance);
        }
    }

    contact_planes[tid] = contact_plane;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         StructuredBuffer<float3> old_positions,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         StructuredBuffer<uint> row_ptr,
                         StructuredBuffer<uint> neighbors,
                         StructuredBuffer<float> neighbor_rest,
                         // Contact plane: dot(n, x) = d, with unit normal n
                         StructuredBuffer<float4> contact_planes,
                         uniform uint num_particles,
                         uniform float static_friction,
                         uniform float kinetic_friction) {
    if (tid >= num_particles) {
        return;
    }
    
    float3 sum = float3(0.0);
    float directions = 0.0;

    for (uint i = row_ptr[tid]; i < row_ptr[tid + 1]; i++) {
        uint neighbor = neighbors[i];
        float l = neighbor_rest[i];
        sum += spring_calculation(positions_in[tid], positions_in[neighbor], inv_masses[tid], inv_masses[neighbor], l);
        directions++;
    }

    float3 new_position;
    if (directions == 0.0) {
        new_position = positions_in[tid];
    } else {
        new_position = positions_in[tid] + sum / directions;
    }

    float4 contact_plane = contact_planes[tid];

    float penetration = -plane_signed_dist(new_position, contact_plane);
    if (penetration > 0) {
        float3 normal_correction = contact_plane.xyz * penetration;
        float3 tangent = new_position - old_positions[tid] - dot(new_position - old_positions[tid], contact_plane.xyz) * contact_plane.xyz;
        float3 tangent_correction;
        if (length(tangent) <= static_friction * penetration) {
            tangent_correction = -tangent;
        } else {
            tangent_correction = kinetic_friction * penetration * -normalize(tangent);
        }
        new_position += normal_correction + tangent_correction;
    }

    positions_out[tid] = new_position;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void update_velocity(uint tid : SV_DispatchThreadID,
                     RWStructuredBuffer<float3> positions,
                     StructuredBuffer<float3> old_positions,
                     RWStructuredBuffer<float3> velocities,
                     StructuredBuffer<float> inv_masses,
                     uniform uint num_particles,
                     uniform float dt) {
    if (tid >= num_particles) {
        return;
    }

    velocities[tid] = (positions[tid] - old_positions[tid]) / dt;
}

float3 spring_calculation(float3 xi, float3 xj, float wi, float wj, float l) {
    if (wi == 0.0) {
        return float3(0.0);
    }
    float3 d = xj - xi;
    return (wi / (wi + wj)) * (length(d) - l) * (normalize(d));
}

float plane_signed_dist(float3 point, float4 plane) {
    return dot(point, plane.xyz) - plane.w;
}
