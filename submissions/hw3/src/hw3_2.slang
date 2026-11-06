import hw3_common;

[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid : SV_DispatchThreadID,
                  uniform float3 background,
                  StructuredBuffer<Shape> shapes,
                  uniform int num_shapes,
                  StructuredBuffer<Sphere> spheres,
                  StructuredBuffer<PointLight> lights,
                  uniform int num_lights,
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
    Shape min_shape;
    bool hit_shape = false;

    for (int i = 0; i < num_shapes; i++) {
        Shape shape = shapes[i];
        Sphere sphere = spheres[shape.index];
        float3 xc = sphere.center;
        float r = sphere.radius;
        float coef2 = 2 * dot(-xc, d);
        float coef3 = dot(-xc, -xc) - r * r;
        float2 t;
        if (solve_quadratic(1, coef2, coef3, t)) {
            for (int j = 0; j < 2; j++) {
                if (t[j] > 0 && t[j] < min_t) {
                    min_t = t[j];
                    min_shape = shape;
                    hit_shape = true;
                }
            }
        }
    }

    if (hit_shape) {
        float3 intersection = min_t * d;
        float3 normal = normalize(intersection - spheres[min_shape.index].center);
        float3 reflected_intensity = float3(0.0);
        for (int i = 0; i < num_lights; i++) {
            PointLight light = lights[i];
            float3 diff = light.position - intersection;
            float dist = length(diff);
            float3 l = diff / dist;

            bool shadowed = false;

            for (int j = 0; j < num_shapes; j++) {
                Shape shape = shapes[j];
                Sphere sphere = spheres[shape.index];
                float3 xc = sphere.center;
                float r = sphere.radius;
                float coef2 = 2 * dot(intersection - xc, l);
                float coef3 = dot(intersection - xc, intersection - xc) - r * r;
                float2 t;
                if (solve_quadratic(1, coef2, coef3, t)) {
                    for (int k = 0; k < 2; k++) {
                        if (t[k] >= EPSILON && t[k] < dist) {
                            shadowed = true;
                            break;
                        }
                    }
                }
            }

            if (shadowed) {
                continue;
            }

            float3 light_color = light.intensity / (dist * dist);
            float nl = dot(normal, l);
            float3 cd = min_shape.Kd * light_color * max(0, nl);
            reflected_intensity += cd;
        }
        image[tid] = float4(reflected_intensity, 1.0);
    } else {
        image[tid] = float4(background, 1.0);
    }
}
