[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid : SV_DispatchThreadID,
                  uniform float2 sp0, // vertex at screen space
                  uniform float2 sp1,
                  uniform float2 sp2,
                  uniform float inv_depth0, // inverse depth in camera space
                  uniform float inv_depth1,
                  uniform float inv_depth2,
                  uniform int2 aabb_min,
                  uniform float3 c0, // vertex color
                  uniform float3 c1,
                  uniform float3 c2,
                  uniform float s,
                  uniform float a,
                  RWTexture2D<float4> color_image,
                  RWTexture2D<float> depth_image) {
    int2 ipixel = int2(tid) + int2(aabb_min);
    uint width, height;
    color_image.GetDimensions(width, height);
    if (ipixel.x < 0 || ipixel.y < 0 || ipixel.x >= width || ipixel.y >= height) {
        return;
    }

    // TODO: HW 2.2

    // color_image[ipixel] = float4(float3(0.0), 1.0);
    float2 q = float2(ipixel.x + 0.5, ipixel.y + 0.5);
    float2[3] screen_points = { sp0, sp1, sp2 };
    if (!is_inside_tri(q, screen_points)) {
        return;
    }

    float3 p = screen_to_camera(q, s, a, width, height);\
    float[3] b_prime;
    float3[3] points = { screen_to_camera(sp0, s, a, width, height),
                         screen_to_camera(sp1, s, a, width, height),
                         screen_to_camera(sp2, s, a, width, height) };\
    float tri_area = get_tri_area(points);
    for (int i = 0; i < 3; i++) {
        float3[3] subtri_points = { p, points[(i + 1) % 3], points[(i + 2) % 3] };
        b_prime[i] = get_tri_area(subtri_points) / tri_area;
    }

    float[3] inv_depths = { inv_depth0, inv_depth1, inv_depth2 };
    float[3] b_over_z;
    float denom = 0.0;
    for (int i = 0; i < 3; i++) {
        b_over_z[i] = b_prime[i] / inv_depths[i];
        denom += b_over_z[i];
    }

    float[3] b;
    for (int i = 0; i < 3; i++) {
        b[i] = b_over_z[i] / denom;
    }
    
    float depth = 0.0;
    for (int i = 0; i < 3; i++) {
        depth += inv_depths[i] * b[i];
    }

    if (depth < depth_image[ipixel]) {
        depth_image[ipixel] = depth;
        float3[3] vertex_colors = { c0, c1, c2 };
        color_image[ipixel] = float4(calculate_color(vertex_colors, b), 1.0);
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

float3 calculate_color(float3[3] vertex_colors, float[3] b) {
    float3 final_color = float3(0.0);
    for (int i = 0; i < 3; i++) {
        final_color += vertex_colors[i] * b[i];
    }
    return final_color;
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
        int sign = int(round(dot_prod / fabs(dot_prod)));

        if (running_sign == 0) {
            running_sign = sign;
        } else if (sign != running_sign) {
            return false;
        }
    }

    return true;
}