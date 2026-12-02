[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid : SV_DispatchThreadID,
                  uniform float2 sp0,
                  uniform float2 sp1,
                  uniform float2 sp2,
                  uniform int2 aabb_min,
                  uniform float3 color,
                  RWTexture2D<float4> image) {
    int2 ipixel = int2(tid) + int2(aabb_min);
    uint width, height;
    image.GetDimensions(width, height);
    if (ipixel.x < 0 || ipixel.y < 0 || ipixel.x >= width || ipixel.y >= height) {
        return;
    }

    // TODO: HW 2.1
    // image[ipixel] = float4(float3(0.0), 1.0);

    float2 q = float2(ipixel.x + 0.5, ipixel.y + 0.5);
    float2[3] points = { sp0, sp1, sp2 };

    if (is_inside_tri(q, points)) {
        image[ipixel] = float4(color, 1.0);
    }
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