import hw1_common;

[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid: SV_DispatchThreadID,
                  uniform float3 background,
                  uniform int samples_per_axis,
                  StructuredBuffer<Shape> shapes,
                  uniform int num_shapes,
                  StructuredBuffer<Circle> circles,
                  StructuredBuffer<Polyline> polylines,
                  StructuredBuffer<QuadraticBezier> /*quadratic_beziers*/, // ignore for now
                  StructuredBuffer<float2> points,
                  RWTexture2D<float4> image) {
    uint width, height;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    image[tid] = float4(1.0);
    // TODO: your code here

    int totalCells = samples_per_axis * samples_per_axis;

    float4 avgColor = float4(0.0, 0.0, 0.0, 0.0);

    for (int n = 0; n < samples_per_axis; n++) {
        for (int m = 0; m < samples_per_axis; m++) {
            float2 q = float2(tid.x + (float(n) / float(samples_per_axis)) + 0.5 / float(samples_per_axis),
                              height - tid.y + (float(m) / float(samples_per_axis)) + 0.5 / float(samples_per_axis));

            float3 cellColor = float3(0.0);
            float inverseAlpha = 1.0;

            for (int i = 0; i < num_shapes; i++) {
                float3 qTransformedExtra = mul(shapes[i].world_to_obj, float3(q, 1));
                float2 qTransformed = float2(qTransformedExtra[0], qTransformedExtra[1]);
                float4 layerColor = float4(0.0, 0.0, 0.0, 0.0);

                if (shapes[i].type == ShapeType.Circle) {
                    draw_circle(cellColor, inverseAlpha, qTransformed, shapes[i], circles, image);
                } else if (shapes[i].type == ShapeType.Polyline) {
                    draw_polyline(cellColor, inverseAlpha, qTransformed, shapes[i], polylines, points, image, height);
                }
            }

            cellColor += background * inverseAlpha;

            avgColor += float4(cellColor, 1.0);
        }
    }

    avgColor /= totalCells;
    image[tid] = avgColor;
}

void update_color(inout float3 cellColor, inout float inverseAlpha, float4 layerColor) {
    cellColor += layerColor.rgb * layerColor.a * inverseAlpha;
    inverseAlpha *= 1.0 - layerColor.a;
}

void draw_circle(inout float3 cellColor, inout float inverseAlpha, float2 q, Shape shape, StructuredBuffer<Circle> circles, RWTexture2D<float4> image) {
    Circle circle = circles[shape.index];
    if (shape.use_stroke &&
        length(q - circle.center) < circle.radius + shape.stroke_width / 2 &&
        length(q - circle.center) > circle.radius - shape.stroke_width / 2) {
        update_color(cellColor, inverseAlpha, shape.stroke_rgba);
    }
    if (shape.use_fill &&
        length(q - circle.center) < circle.radius) {
        update_color(cellColor, inverseAlpha, shape.fill_rgba);
    }
}

void draw_polyline(inout float3 cellColor,
                   inout float inverseAlpha,
                   float2 q,
                   Shape shape,
                   StructuredBuffer<Polyline> polylines,
                   StructuredBuffer<float2> points,
                   RWTexture2D<float4> image,
                   uint height) {
    Polyline polyline = polylines[shape.index];

    if (draw_polyline_stroke(q, polyline, points, polyline.closed, shape.use_stroke, shape.stroke_width, height)) {
        update_color(cellColor, inverseAlpha, shape.stroke_rgba);
    }
    if (draw_polyline_fill(q, polyline, points, polyline.closed, shape.use_fill, height)) {
        update_color(cellColor, inverseAlpha, shape.fill_rgba);
    }
}

bool draw_polyline_stroke(float2 q,
                          Polyline polyline,
                          StructuredBuffer<float2> points,
                          uniform bool is_closed,
                          uniform bool use_stroke_color,
                          uniform float stroke_width,
                          uint height) {
    if (!use_stroke_color) {
        return false;
    }

    int num_polyline = polyline.pts_end - polyline.pts_begin;
    int vertCount = num_polyline;

    if (!is_closed) {
        vertCount--;
    }
    for (int i = 0; i < vertCount; i++) {
        float2 p0, p1;
        p0 = points[polyline.pts_begin + i];
        p1 = points[polyline.pts_begin + (i + 1) % num_polyline];

        float l = dot(p1 - p0, q - p0) / length(p1 - p0);
        float2 qPrime = p0 + l * ((p1 - p0) / length(p1 - p0));

        bool drawJoin = is_closed || i > 0;

        if ((l > 0 && l < length(p1 - p0) && length(q - qPrime) < stroke_width / 2)
            || (drawJoin && length(q - p0) < stroke_width / 2)) {

            return true;
        }
    }
    return false;
}

bool draw_polyline_fill(float2 q,
                        Polyline polyline,
                        StructuredBuffer<float2> points,
                        uniform bool is_closed,
                        uniform bool use_fill_color,
                        uint height) {
    if (!is_closed || !use_fill_color) {
        return false;
    }

    float qx, qy;
    qx = q.x;
    qy = q.y;

    int num_polyline = polyline.pts_end - polyline.pts_begin;

    int lineCount = 0;

    for (int i = 0; i < num_polyline; i++) {
        float p0x, p0y, p1x, p1y, p_1x, p_1y;
        p0x = points[polyline.pts_begin + i].x;
        p0y = points[polyline.pts_begin + i].y;

        p1x = points[polyline.pts_begin + (i + 1) % num_polyline].x;
        p1y = points[polyline.pts_begin + (i + 1) % num_polyline].y;

        int j = 1;
        do {
            p_1x = points[polyline.pts_begin + (i + num_polyline - j) % num_polyline].x;
            p_1y = points[polyline.pts_begin + (i + num_polyline - j) % num_polyline].y;
            j++;
        } while (p_1y == p0y);

        // skip if horizontal line
        if (p1y == p0y) {
            continue;
        }

        bool isUp = p1y > p0y;
        bool prevIsUp = p0y > p_1y;

        if (qy == p0y && isUp == prevIsUp) {
            // skip corner
            continue;
        }

        if ((qy < p0y && qy < p1y) || (qy > p0y && qy > p1y)) {
            // qy outside of p0 and p1
            continue;
        }

        float t = (qy - p0y) / (p1y - p0y);
        float s = p0x + t * (p1x - p0x) - qx;
        if (s < 0) {
            // invalid s
            continue;
        }

        if (isUp) {
            lineCount++;
        } else {
            lineCount--;
        }
    }

    return lineCount != 0;
}
