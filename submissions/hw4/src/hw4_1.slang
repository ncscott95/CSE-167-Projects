[shader("compute")]
[numthreads(64, 1, 1)]
void compute_main(uint tid : SV_DispatchThreadID,
                  RWStructuredBuffer<float3> positions,
                  RWStructuredBuffer<float3> velocities,
                  uniform uint num_particles,
                  // time step size
                  uniform float dt) {
    if (tid >= num_particles) {
        return;
    }

    float3 new_velocity = velocities[tid] + dt * float3(0.0, -9.8, 0.0);
    float3 new_position = positions[tid] + dt * new_velocity;
    if (new_position.y < -0.97) {
        new_velocity.y = -new_velocity.y;
        new_position.y = -0.97;
    }

    positions[tid] = new_position;
    velocities[tid] = new_velocity;
}
