[shader("compute")]
[numthreads(64, 1, 1)]
void clear_buffers(uint tid : SV_DispatchThreadID,
                   uniform uint num_pixels,
                   RWStructuredBuffer<uint> depth_buffer,
                   RWStructuredBuffer<uint> triangle_id_buffer) {
    if (tid >= num_pixels)
        return;

    depth_buffer[tid] = 0xffffffff;
    triangle_id_buffer[tid] = 0xffffffff;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void transform_vertices(
    uint tid : SV_DispatchThreadID,
    uniform uint num_vertices,
    uniform uint vertex_offset,
    uniform float4x4 MVP,
    StructuredBuffer<float3> vertices,
    RWStructuredBuffer<float3> projected_vertices)
{
    if (tid >= num_vertices)
        return;

    uint i = vertex_offset + tid;
    float4 p = mul(MVP, float4(vertices[i], 1.0));
    projected_vertices[i] = p.xyz / p.w;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void rasterize_depth(
        uint tid : SV_DispatchThreadID,
        uniform uint num_triangles,
        uniform uint width,
        uniform uint height,
        uniform float s,
        uniform float a,
        StructuredBuffer<uint3> faces,
        // A projected vertex store the screen space coordinates
        // in xy, and the inverse depth in z.
        StructuredBuffer<float3> projected_vertices,
        RWStructuredBuffer<uint> depth_buffer) {
    // HW 2.5 TODO
    if (tid >= num_triangles)
        return;
    
    uint3 tri = faces[tid];
    float3[3] scrn_verts = { projected_vertices[tri[0]], projected_vertices[tri[1]], projected_vertices[tri[2]] };

    float3[3] cam_verts;
    float[3] inv_depths;
    for (int i = 0; i < 3; i++) {
        cam_verts[i] = screen_to_camera(float2(scrn_verts[i][0], scrn_verts[i][1]), s, a, width, height);
        inv_depths[i] = scrn_verts[i][2];
    }
    float tri_area = get_tri_area(cam_verts);
    if (tri_area == 0) {
        return;
    }

    uint2 aabb_min = uint2(width, height);
    uint2 aabb_max = uint2(0, 0);
    calculate_aabb(aabb_min, aabb_max, scrn_verts, uint2(width, height));
    for (uint x = aabb_min.x; x < aabb_max.x; x++) {
        for (uint y = aabb_min.y; y < aabb_max.y; y++) {
            float2 q = float2(x + 0.5, y + 0.5);

            float2[3] scrn_pts;
            for (int i = 0; i < 3; i++) {
                scrn_pts[i] = float2(scrn_verts[i].x, scrn_verts[i].y);
            }
            if (!is_inside_tri(q, scrn_pts)) {
                continue;
            }

            float3 p = screen_to_camera(q, s, a, width, height);
            float[3] b_prime;

            for (int i = 0; i < 3; i++) {
                float3[3] subtri_points = { p, cam_verts[(i + 1) % 3], cam_verts[(i + 2) % 3] };
                b_prime[i] = get_tri_area(subtri_points) / tri_area;
            }

            float[3] b_over_z;
            float denom = 0.0;
            for (int i = 0; i < 3; i++) {
                if (inv_depths[i] == 0) return;
                b_over_z[i] = b_prime[i] * inv_depths[i];
                denom += b_over_z[i];
            }
            if (denom == 0) return;

            float[3] b;
            for (int i = 0; i < 3; i++) {
                b[i] = b_over_z[i] / denom;
            }

            float depth = 0.0;
            for (int i = 0; i < 3; i++) {
                depth += inv_depths[i] * b[i];
            }
            uint depth_bits = asuint(1 / depth);
            InterlockedMin(depth_buffer[x + y * width], depth_bits);
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void rasterize_id(
        uint tid : SV_DispatchThreadID,
        uniform uint num_triangles,
        uniform uint width,
        uniform uint height,
        uniform float s,
        uniform float a,
        StructuredBuffer<uint3> faces,
        StructuredBuffer<float3> projected_vertices,
        RWStructuredBuffer<uint> depth_buffer,
        RWStructuredBuffer<uint> triangle_id_buffer) {
    // HW 2.5 TODO
    if (tid >= num_triangles)
        return;

    uint3 tri = faces[tid];
    float3[3] scrn_verts = { projected_vertices[tri[0]], projected_vertices[tri[1]], projected_vertices[tri[2]] };

    float3[3] cam_verts;
    float[3] inv_depths;
    for (int i = 0; i < 3; i++) {
        cam_verts[i] = screen_to_camera(float2(scrn_verts[i][0], scrn_verts[i][1]), s, a, width, height);
        inv_depths[i] = scrn_verts[i][2];
    }
    float tri_area = get_tri_area(cam_verts);
    if (tri_area == 0) {
        return;
    }

    uint2 aabb_min = uint2(width, height);
    uint2 aabb_max = uint2(0, 0);
    calculate_aabb(aabb_min, aabb_max, scrn_verts, uint2(width, height));
    for (uint x = aabb_min.x; x < aabb_max.x; x++) {
        for (uint y = aabb_min.y; y < aabb_max.y; y++) {
            float2 q = float2(x + 0.5, y + 0.5);

            float2[3] scrn_pts;
            for (int i = 0; i < 3; i++) {
                scrn_pts[i] = float2(scrn_verts[i].x, scrn_verts[i].y);
            }
            if (!is_inside_tri(q, scrn_pts)) {
                continue;
            }

            float3 p = screen_to_camera(q, s, a, width, height);
            float[3] b_prime;

            for (int i = 0; i < 3; i++) {
                float3[3] subtri_points = { p, cam_verts[(i + 1) % 3], cam_verts[(i + 2) % 3] };
                b_prime[i] = get_tri_area(subtri_points) / tri_area;
            }

            float[3] b_over_z;
            float denom = 0.0;
            for (int i = 0; i < 3; i++) {
                if (inv_depths[i] == 0) return;
                b_over_z[i] = b_prime[i] * inv_depths[i];
                denom += b_over_z[i];
            }
            if (denom == 0) return;

            float[3] b;
            for (int i = 0; i < 3; i++) {
                b[i] = b_over_z[i] / denom;
            }

            float depth = 0.0;
            for (int i = 0; i < 3; i++) {
                depth += inv_depths[i] * b[i];
            }
            uint depth_bits = asuint(1 / depth);
            if (depth_bits == depth_buffer[x + y * width]) {
                InterlockedMin(triangle_id_buffer[x + y * width], tid);
            }
            // InterlockedMin(triangle_id_buffer[x + y * width], tid);
        }
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void shade(
        uint2 tid : SV_DispatchThreadID,
        uniform uint width,
        uniform uint height,
        uniform float s,
        uniform float a,
        StructuredBuffer<uint3> faces,
        StructuredBuffer<float3> vertex_colors,
        StructuredBuffer<float3> projected_vertices,
        StructuredBuffer<uint> triangle_id_buffer,
        RWTexture2D<float4> image) {
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    // HW 2.5 TODO
    uint id = tid.x + tid.y * width;
    uint face_id = triangle_id_buffer[id];
    if (face_id == 0xFFFFFFFF) {
        return;
    }

    uint3 tri = faces[face_id];
    float3[3] scrn_verts = { projected_vertices[tri[0]], projected_vertices[tri[1]], projected_vertices[tri[2]] };

    float3[3] cam_verts;
    float[3] inv_depths;
    for (int i = 0; i < 3; i++) {
        cam_verts[i] = screen_to_camera(float2(scrn_verts[i][0], scrn_verts[i][1]), s, a, width, height);
        inv_depths[i] = scrn_verts[i][2];
    }
    float tri_area = get_tri_area(cam_verts);
    if (tri_area == 0) {
        return;
    }

    float2 q = float2(tid.x + 0.5, tid.y + 0.5);

    float3 p = screen_to_camera(q, s, a, width, height);
    float[3] b_prime;

    for (int i = 0; i < 3; i++) {
        float3[3] subtri_points = { p, cam_verts[(i + 1) % 3], cam_verts[(i + 2) % 3] };
        b_prime[i] = get_tri_area(subtri_points) / tri_area;
    }

    float[3] b_over_z;
    float denom = 0.0;
    for (int i = 0; i < 3; i++) {
        if (inv_depths[i] == 0) return;
        b_over_z[i] = b_prime[i] * inv_depths[i];
        denom += b_over_z[i];
    }
    if (denom == 0) return;

    float[3] b;
    for (int i = 0; i < 3; i++) {
        b[i] = b_over_z[i] / denom;
    }

    float3[3] colors;
    for (int i = 0; i < 3; i++) {
        colors[i] = vertex_colors[tri[i]];
    }
    image[tid] = float4(calculate_color(colors, b), 1.0);
    // image[tid] = float4(1.0, 0.0, 0.0, 1.0);
}

void calculate_aabb(inout uint2 aabb_min, inout uint2 aabb_max, float3[3] vertices, uint2 dim) {
    for (int i = 0; i < 3; i++) {
        if (vertices[i].x < aabb_min.x) {
            aabb_min.x = max(uint(floor(vertices[i].x)), 0);
        }
        if (vertices[i].y < aabb_min.y) {
            aabb_min.y = max(uint(floor(vertices[i].y)), 0);
        }
        if (vertices[i].x > aabb_max.x) {
            aabb_max.x = min(uint(ceil(vertices[i].x)), dim.x);
        }
        if (vertices[i].y > aabb_max.y) {
            aabb_max.y = min(uint(ceil(vertices[i].y)), dim.y);
        }
    }
}

float3 screen_to_camera(float2 p, float s, float a, uint w, uint h) {
    float2 pc = p;
    pc *= float2(2 * s * a / w, -2 * s / h);
    pc -= float2(s * a, -s);
    return float3(pc, -1);
}

float get_tri_area(float3[3] vertices) {
    return 0.5 * length(cross(vertices[1] - vertices[0], vertices[2] - vertices[0]));
}

bool is_inside_tri(float2 q, float2[3] points) {
    float2[3] normals;
    for (int i = 0; i < 3; i++) {
        float2 edge = points[(i + 1) % 3] - points[i];
        normals[i] = float2(edge.y, -edge.x);
    }

    int running_sign = 0;
    for (int i = 0; i < 3; i++) {
        float2 normal = normals[i];
        float dot_prod = dot(q - points[i], normal);
        // int sign;
        // if (dot_prod > 0) {
        //     sign = 1;
        // } else if (dot_prod < 0) {
        //     sign = -1;
        // } else {
        //     sign = 0;
        // }
        int sign = int(round(dot_prod / fabs(dot_prod)));

        if (running_sign == 0) {
            running_sign = sign;
        } else if (sign != running_sign) {
            return false;
        }
    }

    return true;
}

float3 calculate_color(float3[3] vertex_colors, float[3] b) {
    float3 final_color = float3(0.0);
    for (int i = 0; i < 3; i++) {
        final_color += vertex_colors[i] * b[i];
    }
    return final_color;
}