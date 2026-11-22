[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         uniform int2 grid_size,
                         uniform float2 spacing) {
    if (tid >= grid_size.x * grid_size.y) {
        return;
    }

    float3 sum = float3(0.0);
    float directions = 0.0;

    uint2 gridPos = uint2(tid % grid_size.x, tid / grid_size.x);

    // structural and shearing constraints
    for (int x = -1; x < 2; x++) {
        for (int y = -1; y < 2; y++) {
            if (x == 0 && y == 0) {
                continue;
            }
            uint2 otherPos = uint2(gridPos.x + x, gridPos.y + y);
            if (otherPos.x < 0 || otherPos.y < 0 || otherPos.x >= grid_size.x || otherPos.y >= grid_size.y) {
                continue;
            }
            uint otherIndex = otherPos.x + otherPos.y * grid_size.x;
            float l = length(float2(x, y) * spacing);
            sum += spring_calculation(positions_in[tid], positions_in[otherIndex], inv_masses[tid], inv_masses[otherIndex], l);
            directions++;
        }
    }

    // bending constraint
    for (int x = -2; x < 3; x += 2) {
        for (int y = -2; y < 3; y += 2) {
            if (abs(x) == abs(y)) {
                continue;
            }
            uint2 otherPos = uint2(gridPos.x + x, gridPos.y + y);
            if (otherPos.x < 0 || otherPos.y < 0 || otherPos.x >= grid_size.x || otherPos.y >= grid_size.y) {
                continue;
            }
            uint otherIndex = otherPos.x + otherPos.y * grid_size.x;
            float l = length(float2(x, y) * spacing);
            sum += spring_calculation(positions_in[tid], positions_in[otherIndex], inv_masses[tid], inv_masses[otherIndex], l);
            directions++;
        }
    }

    if (directions == 0.0) {
        positions_out[tid] = positions_in[tid];
    } else {
        positions_out[tid] = positions_in[tid] + sum / directions;
    }
}

float3 spring_calculation(float3 xi, float3 xj, float wi, float wj, float l) {
    if (wi == 0.0) {
        return float3(0.0);
    }
    float3 d = xj - xi;
    return (wi / (wi + wj)) * (length(d) - l) * (normalize(d));
}
