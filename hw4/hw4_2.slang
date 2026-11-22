[shader("compute")]
[numthreads(64, 1, 1)]
void predict(uint tid : SV_DispatchThreadID,
             // Updated position
             RWStructuredBuffer<float3> positions,
             // Store the position before update
             RWStructuredBuffer<float3> old_positions,
             RWStructuredBuffer<float3> velocities,
             StructuredBuffer<float> inv_masses,
             uniform uint num_particles,
             // time step size
             uniform float dt) {
    if (tid >= num_particles) {
        return;
    }

    old_positions[tid] = positions[tid];

    if (inv_masses[tid] == 0) {
        return;
    }

    float3 new_velocity = velocities[tid] + dt * float3(0.0, -9.8, 0.0);
    float3 new_position = positions[tid] + dt * new_velocity;

    positions[tid] = new_position;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         StructuredBuffer<float> rest_lengths,
                         uniform uint num_particles) {
    if (tid >= num_particles) {
        return;
    }

    if (num_particles == 1) {
        positions_out[tid] = positions_in[tid];
        return;
    }

    float3 previous_delta = float3(0.0);
    float3 next_delta = float3(0.0);
    float directions = 0.0;

    if (tid > 0) {
        previous_delta = spring_calculation(positions_in[tid], positions_in[tid - 1], inv_masses[tid], inv_masses[tid - 1], rest_lengths[tid - 1]);
        directions++;
    }

    if (tid < num_particles - 1) {
        next_delta = spring_calculation(positions_in[tid], positions_in[tid + 1], inv_masses[tid], inv_masses[tid + 1], rest_lengths[tid]);
        directions++;
    }

    positions_out[tid] = positions_in[tid] + (previous_delta + next_delta) / directions;
}

float3 spring_calculation(float3 xi, float3 xj, float wi, float wj, float l) {
    float3 d = xj - xi;
    return (wi / (wi + wj)) * (length(d) - l) * (normalize(d));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void update_velocity(uint tid : SV_DispatchThreadID,
                     RWStructuredBuffer<float3> positions,
                     StructuredBuffer<float3> old_positions,
                     RWStructuredBuffer<float3> velocities,
                     StructuredBuffer<float> inv_masses,
                     uniform uint num_particles,
                     // time step size
                     uniform float dt) {
    if (tid >= num_particles) {
        return;
    }

    positions[tid].y = max(positions[tid].y, -0.97);
    velocities[tid] = (positions[tid] - old_positions[tid]) / dt;
}
