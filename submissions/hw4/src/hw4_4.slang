[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         // The CSR matrix data structure
                         StructuredBuffer<uint> row_ptr,
                         StructuredBuffer<uint> neighbors,
                         // Rest lengthes of the neighbor edges
                         StructuredBuffer<float> neighbor_rest,
                         uniform uint num_particles) {
    if (tid >= num_particles) {
        return;
    }

    float3 sum = float3(0.0);
    float directions = 0.0;

    for (uint i = row_ptr[tid]; i < row_ptr[tid + 1]; i++) {
        uint neighbor = neighbors[i];
        float l = neighbor_rest[i];
        sum += spring_calculation(positions_in[tid], positions_in[neighbor], inv_masses[tid], inv_masses[neighbor], l);
        directions++;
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
