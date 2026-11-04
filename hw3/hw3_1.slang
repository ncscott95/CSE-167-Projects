import hw3_common;

[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid : SV_DispatchThreadID,
                  uniform float3 background,
                  StructuredBuffer<Sphere> spheres,
                  uniform int num_spheres,
                  RWTexture2D<float4> image) {
    uint width, height;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    float a = float(width) / float(height);
    float3 d = normalize(float3((((tid.x + 0.5) / width) * 2 - 1) * a, ((tid.y + 0.5) / height) * -2 + 1, -1));

    // (o.x + td.x - xc.x)^2 + (o.y + td.y - xc.y)^2 + (o.z + td.z - xc.z)^2 - r^2 = 0
    // (td)^2 + 2(o-xc)td + (o-xc)^2
    // d^2 = dot(d,d) = 1

    float min_t = asfloat(0x7F000000);
    int min_sphere = -1;

    for (int i = 0; i < num_spheres; i++) {
        Sphere sphere = spheres[i];
        float3 xc = sphere.center;
        float r = sphere.radius;
        float coeff2 = 2 * dot(-xc, d);
        float coeff3 = dot(-xc, -xc) - r * r;
        float2 t;
        if (solve_quadratic(1, coeff2, coeff3, t)) {
            for (int j = 0; j < 2; j++) {
                if (t[j] > 0 && t[j] < min_t) {
                    min_t = t[j];
                    min_sphere = i;
                }
            }
        }
    }

    if (min_sphere >= 0) {
        float3 intersection = min_t * d;
        float3 normal = normalize(intersection - spheres[min_sphere].center);
        float3 color = (normal + 1) / 2;
        image[tid] = float4(color, 1.0);
    } else {
        image[tid] = float4(background, 1.0);
    }
}
