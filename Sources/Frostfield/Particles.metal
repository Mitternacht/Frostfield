#include <metal_stdlib>
using namespace metal;

// Each particle occupies two float4 records shared with ParticleEmitter.swift.
kernel void frostfield_particles_update(
    device float4* particles [[buffer(0)]],
    constant float& deltaTime [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= count) {
        return;
    }

    float4 velocityLifetime = particles[id * 2 + 1];
    float age = fmod(particles[id * 2].w + deltaTime, velocityLifetime.w);
    float3 position = velocityLifetime.xyz * age + float3(0, -0.7f * age * age, 0);
    particles[id * 2] = float4(position, age);
}

struct ParticleVaryings {
    float4 position [[position]];
    float size [[point_size]];
    float lifetimeProgress;
};

vertex ParticleVaryings frostfield_particles_vertex(
    uint id [[vertex_id]],
    const device float4* particles [[buffer(0)]],
    constant float4x4& clipFromWorld [[buffer(1)]]
) {
    float4 positionAge = particles[id * 2];
    float progress = positionAge.w / particles[id * 2 + 1].w;
    return {clipFromWorld * float4(positionAge.xyz, 1), mix(10.0f, 4.0f, progress), progress};
}

fragment float4 frostfield_particles_fragment(
    ParticleVaryings input [[stage_in]],
    float2 point [[point_coord]]
) {
    float radius = length(point * 2.0f - 1.0f);
    float edge = 1.0f - smoothstep(0.55f, 1.0f, radius);
    float progress = input.lifetimeProgress;
    float envelope = smoothstep(0.0f, 0.12f, progress) * (1.0f - smoothstep(0.65f, 1.0f, progress));
    float alpha = edge * envelope * 0.8f;
    float3 color = mix(float3(0.3f, 0.85f, 1.0f), float3(0.72f, 0.35f, 1.0f), progress);
    return float4(color * alpha, alpha);
}
