import hw3_common;

[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid : SV_DispatchThreadID,
                  uniform float3 background,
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
                  RWTexture2D<float4> image) {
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

    // (o.x + td.x - xc.x)^2 + (o.y + td.y - xc.y)^2 + (o.z + td.z - xc.z)^2 - r^2 = 0
    // (td)^2 + 2(o-xc)td + (o-xc)^2

    float min_t = 1.0 / 0.0;
    Shape min_shape;
    float3 normal;
    if (cast_ray(num_shapes, shapes, spheres, meshes, vertices, vertex_normals, triangles, bvh_nodes, d_world, min_t, min_shape, normal, cam_origin, true)) {
        float3 color = 0.0;
        float3 throughput = 1.0;
        float3 ray = d_world;
        bool missed = false;
        Shape reflect_shape = min_shape;
        float3 intersection = cam_origin;

        for (int b = 0; b < max_depth; b++) {
            intersection += min_t * ray;
            // Sphere reflect_sphere = spheres[reflect_shape.index];
            // float3 normal = normalize(xform_vec(transpose(reflect_shape.world_to_obj), xform_pt(reflect_shape.world_to_obj, intersection) - reflect_sphere.center));

            if (missed) {
                color += background * throughput;
                break;
            }

            for (int i = 0; i < num_lights; i++) {
                PointLight light = lights[i];
                float3 diff = light.position - intersection;
                float dist = length(diff);
                float3 l = diff / dist;

                if (cast_ray(num_shapes, shapes, spheres, meshes, vertices, vertex_normals, triangles, bvh_nodes, l, dist, reflect_shape, normal, intersection + l * EPSILON, false)) {
                    continue;
                }

                float3 light_color = light.intensity / (dist * dist);
                float nl = dot(normal, l);
                float3 cd = reflect_shape.Kd * light_color * max(0, nl);
                color += cd * throughput;
            }

            throughput *= reflect_shape.Kr;
            if (dot(throughput, throughput) == 0.0) {
                break;
            }

            ray = reflect(ray, normal);

            min_t = 1.0 / 0.0;
            if (!cast_ray(num_shapes, shapes, spheres, meshes, vertices, vertex_normals, triangles, bvh_nodes, ray, min_t, reflect_shape, normal, intersection + ray * EPSILON, true)) {
                missed = true;
            }
            min_t += EPSILON;
        }

        image[tid] = float4(color, 1.0);
    } else {
        image[tid] = float4(background, 1.0);
    }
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
                            float3 intersection = origin_obj + min_t * ray_obj;
                            float3 normal_obj = intersection - sphere.center;
                            normal = normalize(xform_vec(transpose(shape.world_to_obj), normal_obj));
                            hit_shape = true;
                        }
                        else {
                            return true;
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
                                    float3x3 tri_vertex_normals = float3x3(vertex_normals[tri[0]], vertex_normals[tri[1]], vertex_normals[tri[2]]);
                                    float3 normal_obj = b[0] * vertex_normals[tri[0]] + b[1] * vertex_normals[tri[1]] + b[2] * vertex_normals[tri[2]];
                                    normal = normalize(xform_vec(transpose(shape.world_to_obj), normal_obj));
                                    hit_shape = true;
                                }
                                else {
                                    return true;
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