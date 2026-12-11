#include <metal_stdlib>
using namespace metal;

struct FrostfieldMeshVaryings {
    float4 position [[position]];
    float3 normal [[user(frostfield_normal)]];
    float2 uv [[user(frostfield_uv)]];
    float3 worldPosition [[user(frostfield_world_position)]];
};

vertex FrostfieldMeshVaryings frostfield_mesh_vertex(
    uint id [[vertex_id]],
    const device float4* vertices [[buffer(0)]],
    constant float4x4& clip [[buffer(1)]],
    constant float4x4& normal [[buffer(2)]],
    constant float4x4& world [[buffer(3)]]
) {
    uint base = id * 3;
    return {
        clip * vertices[base],
        (normal * vertices[base + 1]).xyz,
        vertices[base + 2].xy,
        (world * vertices[base]).xyz
    };
}

fragment float4 frostfield_mesh_unlit(
    FrostfieldMeshVaryings input [[stage_in]],
    constant float4& parameters [[buffer(0)]]
) {
    float3 color = (0.22 + 0.78 * abs(normalize(input.normal))) * parameters.rgb;
    float alpha = saturate(parameters.a);
    return float4(color * alpha, alpha);
}

fragment float4 frostfield_mesh_textured(
    FrostfieldMeshVaryings input [[stage_in]],
    constant float4& parameters [[buffer(0)]],
    texture2d<float> colorTexture [[texture(0)]]
) {
    constexpr sampler colorSampler(coord::normalized, address::repeat, filter::linear, mip_filter::linear);
    float4 sampled = colorTexture.sample(colorSampler, input.uv);
    float alpha = saturate(sampled.a * parameters.a);
    return float4(sampled.rgb * parameters.rgb * alpha, alpha);
}

fragment float4 frostfield_mesh_lambert(
    FrostfieldMeshVaryings input [[stage_in]],
    constant float4& parameters [[buffer(0)]]
) {
    float maxComponent = max(max(abs(parameters.x), abs(parameters.y)), abs(parameters.z));
    float3 direction = maxComponent > 0 ? normalize(parameters.xyz / maxComponent) : float3(0);
    float diffuse = saturate(dot(normalize(input.normal), direction)) * max(parameters.w, 0.0);
    return float4(float3(diffuse), 1);
}

fragment float4 frostfield_mesh_shadowed(
    FrostfieldMeshVaryings input [[stage_in]],
    constant float4& tint [[buffer(0)]],
    constant float4x4& lightClipFromWorld [[buffer(1)]],
    constant float4& light [[buffer(2)]],
    constant float& bias [[buffer(3)]],
    depth2d<float> shadowMap [[texture(1)]]
) {
    constexpr sampler shadowSampler(
        coord::normalized, address::clamp_to_edge, filter::linear, compare_func::less_equal
    );
    float4 lightClip = lightClipFromWorld * float4(input.worldPosition, 1);
    float3 lightNDC = lightClip.xyz / lightClip.w;
    float2 uv = float2(lightNDC.x * 0.5 + 0.5, 0.5 - lightNDC.y * 0.5);
    float facing = saturate(dot(normalize(input.normal), light.xyz));
    float visibility = 1;
    if (facing > 0 && all(uv >= 0) && all(uv <= 1) && lightNDC.z >= 0 && lightNDC.z <= 1) {
        // Linear comparison samples neighboring texels. Allow for depth variation
        // across that footprint on tilted receivers and cap the grazing-angle offset.
        float slope = sqrt(1 - facing * facing) / max(facing, 0.25);
        float texelBias = M_SQRT2_F * slope / float(shadowMap.get_width());
        visibility = shadowMap.sample_compare(shadowSampler, uv, lightNDC.z - max(bias, texelBias));
    }
    float diffuse = facing * light.w * visibility;
    float alpha = saturate(tint.a);
    return float4(tint.rgb * (0.16 + 0.84 * diffuse) * alpha, alpha);
}
