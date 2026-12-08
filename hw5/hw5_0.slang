import hw5_common;

[shader("compute")]
[numthreads(8, 8, 1)]
void clear_buffers(uint2 tid: SV_DispatchThreadID,
                   RWTexture2D<float> shadow_buffer,
                   RWTexture2D<float> depth_buffer,
                   RWTexture2D<float3> normal_buffer,
                   RWTexture2D<float3> border_map) {
    shadow_buffer[tid] = 1.0;
    depth_buffer[tid] = 1.0 / 0.0;
    normal_buffer[tid] = float3(1.0 / 0.0);
    border_map[tid] = float3(0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid: SV_DispatchThreadID,
                  uniform float3 background,
                  uniform float3 global_light,
                  uniform float3 border_color,
                  uniform Camera camera,
                  StructuredBuffer<Shape> shapes,
                  uniform int num_shapes,
                  StructuredBuffer<Sphere> spheres,
                  StructuredBuffer<TriangleMesh> meshes,
                  StructuredBuffer<float3> vertices,
                  StructuredBuffer<float3> vertex_normals,
                  StructuredBuffer<uint3> triangles,
                  StructuredBuffer<BVHNode> bvh_nodes,
                  StructuredBuffer<PointLight> lights,
                  uniform int num_lights,
                  uniform int max_depth,
                  RWTexture2D<float4> image,
                  RWTexture2D<float> shadow_buffer,
                  RWTexture2D<float> depth_buffer,
                  RWTexture2D<float3> normal_buffer,
                  RWTexture2D<float3> border_map) {
    uint width, height;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    float plane_width = tan(radians(camera.fov_x) / 2.0);

    float a = float(width) / float(height);
    float3 d = normalize(float3((((tid.x + 0.5) / width) * 2 - 1) * plane_width, (((tid.y + 0.5) / height) * -2 + 1) * plane_width / a, -1));
    float3 d_world = xform_vec(camera.cam_to_world, d);
    float3 cam_origin = xform_pt(camera.cam_to_world, float3(0.0));

    float light_extend = 0.5; // Between 0 and 1

    // (o.x + td.x - xc.x)^2 + (o.y + td.y - xc.y)^2 + (o.z + td.z - xc.z)^2 - r^2 = 0
    // (td)^2 + 2(o-xc)td + (o-xc)^2

    float min_t = 1.0 / 0.0;
    Shape min_shape;
    int min_shape_idx;
    float3 normal;
    if (cast_ray(num_shapes, shapes, spheres, meshes, vertices, vertex_normals, triangles, bvh_nodes, d_world, min_t, min_shape, min_shape_idx, normal, cam_origin, true)) {
        float3 intersection = cam_origin + min_t * d_world;
        bool found_light = false;
        PointLight closest_light;
        float closest_light_dist = 1.0 / 0.0;
        for (int i = 0; i < num_lights; i++) {
            PointLight light = lights[i];
            float3 diff = light.position - intersection;
            float dist = length(diff);

            if (dist <= light.radius && dist < closest_light_dist) {
                closest_light_dist = dist;
                closest_light = light;
                found_light = true;
            }
        }
        float3 diff = closest_light.position - intersection;
        float3 l = diff / closest_light_dist;

        float3 up = all(l == float3(0.0, -1.0, 0.0)) ? float3(1.0, 0.0, 0.0) : float3(0.0, -1.0, 0.0);
        uint seed = tid.x;
        float rand = randFloat01(seed);
        seed += tid.y;
        rand = randFloat01(seed);
        float base_radius = 3;
        float noisy_radius = base_radius * sqrt(rand);
        rand = randFloat01(seed);
        float noisy_direction = 2 * PI * rand;
        float3 u = cross(l, up);
        float3 v = cross(l, u);
        float3 light_noise = u * noisy_radius * sin(noisy_direction) + v * noisy_radius * cos(noisy_direction);
        float3 noisy_position = closest_light.position + light_noise;
        float3 noisy_diff = noisy_position - intersection;
        float noisy_dist = length(noisy_diff);
        float3 noisy_l = noisy_diff / noisy_dist;
        shadow_buffer[tid] = cast_ray(num_shapes, shapes, spheres, meshes, vertices, vertex_normals, triangles, bvh_nodes, noisy_l, noisy_dist, min_shape, min_shape_idx, normal, intersection + noisy_l * EPSILON, false) ? 0 : 1;

        depth_buffer[tid] = min_t;
        normal_buffer[tid] = normal;

        float3 color;

        if (found_light) {
            float3 min_color = min_shape.Kd * global_light;
            float3 max_color = min_shape.Kd * closest_light.intensity;
            float nl = dot(normal, l);
            float pos_nl = max(0, nl * (1 - light_extend) + light_extend);
            // pos_nl = 3 * pow(pos_nl, 2) - 2 * pow(pos_nl, 3);
            border_map[tid] = max_color;

            color = lerp(min_color, max_color, pos_nl);
        }
        else {
            color = min_shape.Kd * global_light;
        }

        image[tid] = float4(color, 1.0);
    } else {
        image[tid] = float4(background, 1.0);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void dither_pass(uint2 tid: SV_DispatchThreadID,
                 RWTexture2D<float4> image,
                 RWTexture2D<float> shadow_buffer,
                 RWTexture2D<float> depth_buffer,
                 RWTexture2D<float3> normal_buffer,
                 uniform float3 border_color,
                 RWTexture2D<float3> border_map) {
    uint width, height;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    float dither_map[16] = {
        0.02083333333, 0.3541666667, 0.1041666667, 0.4375,
        0.5208333333, 0.1875, 0.6041666667, 0.2708333333,
        0.1458333333, 0.4791666667, 0.0625, 0.3958333333,
        0.6458333333, 0.3125, 0.5625, 0.2291666667
    };
    int dither_width = 4;
    int dither_height = 4;

    float delta_d = 5.0;
    float delta_r = 50.0;

    uint kernel_rad = 4;

    float numerator = 0.0;
    float denominator = 0.0;

    // old lower bound max(tid - kernel_rad, 0) broke because tid is uint2, so subtraction would underflow
    uint x_start = tid.x >= kernel_rad ? tid.x - kernel_rad : 0;
    uint y_start = tid.y >= kernel_rad ? tid.y - kernel_rad : 0;

    for (uint k = x_start; k < min(tid.x + kernel_rad + 1, width); k++) {
        for (uint l = y_start; l < min(tid.y + kernel_rad + 1, height); l++) {
            uint2 target = uint2(k, l);
            uint2 offset = tid - target;
            // shadow_buffer[tid] - shadow_buffer[target] should always be 0 or 1, does not need to be squared
            float w = exp(-((dot(offset, offset) / (2 * delta_d * delta_d)) + ((shadow_buffer[tid] - shadow_buffer[target]) / (2 * delta_r * delta_r))));

            numerator += shadow_buffer[target] * w;
            denominator += w;
        }
    }

    float shadow = numerator / denominator;
    float3 rgb = image[tid].xyz * shadow;
    
    float depth_border_threshold = 0.5;
    float normal_border_threshold = 0.8;
    for (int x = max(tid.x - 1, 0); x < min(tid.x + 1, width); x++) {
        for (int y = max(tid.y - 1, 0); y < min(tid.y + 1, height); y++) {
            uint2 other = uint2(x, y);
            if (abs(depth_buffer[tid] - depth_buffer[other]) > depth_border_threshold ||
                    dot(normal_buffer[tid], normal_buffer[other]) < normal_border_threshold) {
                uint2 closer_index = depth_buffer[tid] < depth_buffer[other] ? tid : other;
                rgb = border_map[closer_index];
            }

            // for debugging purposes
            // if (abs(depth_buffer[tid] - depth_buffer[other]) > depth_border_threshold) {
            //     rgb = float3(1.0, 0.0, 0.0);
            // }
            // if (dot(normal_buffer[tid], normal_buffer[other]) < normal_border_threshold) {
            //     rgb = float3(0.0, 1.0, 0.0);
            // }
        }
    }

    float3 cmy = 1.0 - rgb;
    float dither_threshold = dither_map[((tid.y) % dither_height) * dither_width + ((tid.x) % dither_width)];

    for (int i = 0; i < 3; i++) {
        cmy[i] = cmy[i] >= dither_threshold ? 1.0 : 0.0;
    }

    image[tid] = float4(1.0 - cmy, 1.0);
}

bool cast_ray(int num_shapes,
              StructuredBuffer<Shape> shapes,
              StructuredBuffer<Sphere> spheres,
              StructuredBuffer<TriangleMesh> meshes,
              StructuredBuffer<float3> vertices,
              StructuredBuffer<float3> vertex_normals,
              StructuredBuffer<uint3> triangles,
              StructuredBuffer<BVHNode> bvh_nodes,
              float3 ray,
              inout float min_t,
              inout Shape min_shape,
              inout int min_shape_idx,
              inout float3 normal,
              float3 origin,
              bool want_min) {
    bool hit_shape = false;

    for (int i = 0; i < num_shapes; i++) {
        Shape shape = shapes[i];
        float3 ray_obj = xform_vec(shape.world_to_obj, ray);
        float3 origin_obj = xform_pt(shape.world_to_obj, origin);

        if (shape.type == ShapeType.Sphere) {
            Sphere sphere = spheres[shape.index];
            float3 xc = sphere.center;
            float r = sphere.radius;

            float coef1 = dot(ray_obj, ray_obj);
            float coef2 = 2 * dot(origin_obj - xc, ray_obj);
            float coef3 = dot(origin_obj - xc, origin_obj - xc) - r * r;

            float2 t;
            if (solve_quadratic(coef1, coef2, coef3, t)) {
                for (int j = 0; j < 2; j++) {
                    if (t[j] > 0 && t[j] < min_t) {
                        if (want_min) {
                            min_t = t[j];
                            min_shape = shape;
                            min_shape_idx = i;
                            float3 intersection = origin_obj + min_t * ray_obj;
                            float3 normal_obj = intersection - sphere.center;
                            normal = normalize(xform_vec(transpose(shape.world_to_obj), normal_obj));
                            hit_shape = true;
                        }
                        else {
                            // return true;
                            if (i != min_shape_idx) {
                                return true;
                            }
                        }
                    }
                }
            }
        } else {
            TriangleMesh mesh = meshes[shape.index];
            uint bvh_index = mesh.bvh_root_index;
            uint outside_index = bvh_nodes[bvh_index].next_index;
            while (bvh_index < outside_index) {
                BVHNode current_node = bvh_nodes[bvh_index];
                if (intersect_aabb(current_node.bbox_min, current_node.bbox_max, origin_obj, ray_obj, EPSILON, min_t)) {
                    if (current_node.is_leaf) {
                        for (int j = current_node.triangle_begin; j < current_node.triangle_end; j++) {
                            uint3 tri = triangles[j] + mesh.vertex_offset;
                            float3 b;
                            float t;
                            if (intersect_tri(vertices[tri[0]], vertices[tri[1]], vertices[tri[2]], origin_obj, ray_obj, EPSILON, min_t, b, t)) {
                                if (want_min) {
                                    min_t = t;
                                    min_shape = shape;
                                    min_shape_idx = i;
                                    float3x3 tri_vertex_normals = float3x3(vertex_normals[tri[0]], vertex_normals[tri[1]], vertex_normals[tri[2]]);
                                    float3 normal_obj = b[0] * vertex_normals[tri[0]] + b[1] * vertex_normals[tri[1]] + b[2] * vertex_normals[tri[2]];
                                    normal = normalize(xform_vec(transpose(shape.world_to_obj), normal_obj));
                                    hit_shape = true;
                                }
                                else {
                                    // return true;
                                    if (i != min_shape_idx) {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                    bvh_index++;
                } else {
                    bvh_index = current_node.next_index;
                }
            }
        }
    }

    return hit_shape;
}

float psuedorandom(float seed, float m) {
    float a = 1664526;
    float c = 1013904222;
    return ((a * seed + c) % m);
}

uint hashUInt(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float randFloat01(inout uint state)
{
    state = hashUInt(state);
    return float(state >> 8) * (1.0 / 16777216.0);
}

