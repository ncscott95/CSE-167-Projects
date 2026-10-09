import hw1_common;

[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid : SV_DispatchThreadID,
                  StructuredBuffer<float2> polyline,
                  uniform int num_polyline,
                  uniform bool is_closed,
                  uniform bool use_fill_color,
                  uniform float3 fill_color,
                  uniform bool use_stroke_color,
                  uniform float3 stroke_color,
                  uniform float stroke_width,
                  RWTexture2D<float4> image) {
    uint width, height;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    image[tid] = float4(1.0);
    // TODO: your code here
    if (StrokeColor(tid, polyline, num_polyline, is_closed, use_stroke_color, stroke_width, height)) {
        image[tid] = float4(stroke_color, 1.0);
    } else if (FillColor(tid, polyline, num_polyline, is_closed, use_fill_color, height)) {
        image[tid] = float4(fill_color, 1.0);
    } else {
        image[tid] = float4(0.5, 0.5, 0.5, 1.0);
    }
}

bool StrokeColor(uint2 tid,
                 StructuredBuffer<float2> polyline,
                 uniform int num_polyline,
                 uniform bool is_closed,
                 uniform bool use_stroke_color,
                 uniform float stroke_width,
                 uint height) {
    if (!use_stroke_color) {
        return false;
    }

    int vertCount = num_polyline;

    if (!is_closed) {
        vertCount--;
    }
    for (int i = 0; i < vertCount; i++) {
        float2 p0, p1;
        p0 = polyline[i];
        p1 = polyline[(i + 1) % num_polyline];

        float2 q = float2(tid.x + 0.5, height - tid.y + 0.5);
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

bool FillColor(uint2 tid,
               StructuredBuffer<float2> polyline,
               uniform int num_polyline,
               uniform bool is_closed,
               uniform bool use_fill_color,
               uint height) {
    if (!is_closed || !use_fill_color) {
        return false;
    }

    float qx, qy;
    qx = tid.x + 0.5;
    qy = height - tid.y + 0.5;

    int lineCount = 0;

    for (int i = 0; i < num_polyline; i++) {
        float p0x, p0y, p1x, p1y, p_1x, p_1y;
        p0x = polyline[i].x;
        p0y = polyline[i].y;

        p1x = polyline[(i + 1) % num_polyline].x;
        p1y = polyline[(i + 1) % num_polyline].y;

        int j = 1;
        do {
            p_1x = polyline[(i + num_polyline - j) % num_polyline].x;
            p_1y = polyline[(i + num_polyline - j) % num_polyline].y;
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

        float t = (qy - p0y) / (p1y - p0y);
        if (t < 0 || t > 1) {
            // invalid t
            continue;
        }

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