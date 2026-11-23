struct BVHNode {
    float3 bbox_min;
    float3 bbox_max;

    // which BVH node we should skip
    // to if this node is totally not
    // intersecting the ray
    // if next_index < 0, then we don't
    // have the next node to skip to
    int next_index;

    uint triangle_begin;
    uint triangle_end;

    bool is_leaf;
};

float point_aabb_distance(float3 x, float3 bmin, float3 bmax) {
    return length(x - clamp(x, bmin, bmax));
}

struct ClosestPoint {
    float3 position;
    float3 bary;
};

// From https://iquilezles.org/articles/distfunctions/
ClosestPoint closest_point_triangle(
        float3 p, float3 a, float3 b, float3 c) {
    float3 ba = b - a, pa = p - a;
    float3 cb = c - b, pb = p - b;
    float3 ac = a - c, pc = p - c;
    float3 nor = cross(ba, ac);

    float t0 = clamp(dot(ba, pa) / dot(ba, ba), 0.0, 1.0);
    float t1 = clamp(dot(cb, pb) / dot(cb, cb), 0.0, 1.0);
    float t2 = clamp(dot(ac, pc) / dot(ac, ac), 0.0, 1.0);

    float3 q0 = a + ba * t0;
    float3 q1 = b + cb * t1;
    float3 q2 = c + ac * t2;

    if (sign(dot(cross(ba, nor), pa)) +
        sign(dot(cross(cb, nor), pb)) +
        sign(dot(cross(ac, nor), pc)) < 2.0) {

        float d0 = dot(p - q0, p - q0);
        float d1 = dot(p - q1, p - q1);
        float d2 = dot(p - q2, p - q2);

        if (d0 < d1 && d0 < d2)
            return {q0, float3(1.0 - t0, t0, 0.0)};
        if (d1 < d2)
            return {q1, float3(0.0, 1.0 - t1, t1)};
        return {q2, float3(t2, 0.0, 1.0 - t2)};
    }

    float inv_nor2 = 1.0 / dot(nor, nor);
    float3 q = p - nor * (dot(nor, pa) * inv_nor2);

    float wb = dot(cross(pa, ac), nor) * inv_nor2;
    float wc = dot(cross(pa, ba), nor) * inv_nor2;
    return {q, float3(1.0 - wb - wc, wb, wc)};
}


[shader("compute")]
[numthreads(64, 1, 1)]
void detect_collision(uint tid : SV_DispatchThreadID,
                      StructuredBuffer<float3> positions,
                      StructuredBuffer<float> inv_masses,
                      StructuredBuffer<float4> planes,
                      StructuredBuffer<float4> spheres,
                      StructuredBuffer<float3> mesh_vertices,
                      StructuredBuffer<float3> mesh_vertex_normals,
                      StructuredBuffer<uint3> mesh_triangles,
                      StructuredBuffer<BVHNode> bvh_nodes,
                      RWStructuredBuffer<float4> contact_planes,
                      uniform uint num_particles,
                      uniform uint num_planes,
                      uniform uint num_spheres,
                      uniform uint num_bvh_nodes,
                      uniform float collision_distance,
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

    uint bvh_index = 0;
    uint outside_index = bvh_nodes[bvh_index].next_index;
    float min_tri_dist = contact_margin + collision_distance;
    int closest_tri_idx = -1;
    ClosestPoint closest_closest_point;
    while (bvh_index < outside_index) {
        BVHNode current_node = bvh_nodes[bvh_index];
        float bbox_dist = point_aabb_distance(particle, current_node.bbox_min, current_node.bbox_max);
        if (bbox_dist <= min_tri_dist) {
            if (current_node.is_leaf) {
                for (int j = current_node.triangle_begin; j < current_node.triangle_end; j++) {
                    uint3 tri = mesh_triangles[j];
                    ClosestPoint closest_point = closest_point_triangle(particle, mesh_vertices[tri[0]], mesh_vertices[tri[1]], mesh_vertices[tri[2]]);
                    if (length(closest_point.position - particle) < min_tri_dist) {
                        closest_closest_point = closest_point;
                        closest_tri_idx = j;
                        min_tri_dist = length(closest_point.position - particle);
                    }
                }
            }
            bvh_index++;
        } else {
            bvh_index = current_node.next_index;
        }
    }
    if (closest_tri_idx != -1) {
        uint3 closest_tri = mesh_triangles[closest_tri_idx];
        float3 normal = mesh_vertex_normals[closest_tri[0]] * closest_closest_point.bary[0] + mesh_vertex_normals[closest_tri[1]] * closest_closest_point.bary[1] + mesh_vertex_normals[closest_tri[2]] * closest_closest_point.bary[2];
        float4 fake_plane = float4(normal, dot(normal, closest_closest_point.position));
        float signed_dist = plane_signed_dist(particle, fake_plane);
        if (signed_dist < min_dist) {
            min_dist = signed_dist;
            contact_plane = float4(normal, fake_plane.w + collision_distance);
        }
    }

    contact_planes[tid] = contact_plane;
}

float plane_signed_dist(float3 point, float4 plane) {
    return dot(point, plane.xyz) - plane.w;
}
