#include <metal_stdlib>
using namespace metal;

struct FrostfieldPBRVaryings {
    float4 position [[position]];
    float3 normal [[user(frostfield_normal)]];
    float2 uv [[user(frostfield_uv)]];
    float3 worldPosition [[user(frostfield_world_position)]];
};

static float3 unitOr(float3 value, float3 fallback) {
    float largest = max(abs(value.x), max(abs(value.y), abs(value.z)));
    return largest > 0.0f && isfinite(largest) ? normalize(value / largest) : fallback;
}

fragment float4 frostfield_mesh_pbr(
    FrostfieldPBRVaryings input [[stage_in]],
    constant float4& tint [[buffer(0)]],
    constant float4& light [[buffer(1)]],
    constant float4& settings [[buffer(2)]],
    constant float4& camera [[buffer(3)]],
    texture2d<float> colorTexture [[texture(0)]]
) {
    constexpr sampler colorSampler(coord::normalized, address::repeat, filter::linear, mip_filter::linear);
    constexpr float inversePi = 0.31830988618f;
    constexpr float maxHalf = 65504.0f;

    float4 texel = colorTexture.sample(colorSampler, input.uv);
    float3 base = saturate(texel.rgb) * saturate(tint.rgb);
    float opacity = saturate(texel.a) * saturate(tint.a);
    float metallic = settings.y;
    float3 f0 = mix(float3(0.04f), base, metallic);
    float3 diffuseColor = base * (1.0f - metallic);

    float3 n = unitOr(input.normal, float3(0, 0, 1));
    float3 v = unitOr(camera.xyz - input.worldPosition, n);
    float3 l = light.xyz;
    float noL = saturate(dot(n, l));
    float noV = saturate(dot(n, v));
    float3 direct = float3(0);

    if (noL > 0.0f && noV > 0.0f && light.w > 0.0f) {
        float3 h = unitOr(v + l, n);
        float noH = saturate(dot(n, h));
        float voH = saturate(dot(v, h));

        // GGX and height-correlated Smith visibility. Perceptual roughness is
        // squared to obtain the microfacet roughness parameter.
        // https://google.github.io/filament/Filament.html#materialsystem/specularbrdf
        float roughness = max(settings.x, 0.05f);
        float a = roughness * roughness;
        float a2 = a * a;
        float noH2 = noH * noH;
        float d = (1.0f - noH2) + noH2 * a2;
        float distribution = inversePi * a2 / max(d * d, 1e-12f);
        float visibilityV = noL * sqrt(noV * noV * (1.0f - a2) + a2);
        float visibilityL = noV * sqrt(noL * noL * (1.0f - a2) + a2);
        float visibility = 0.5f / max(visibilityV + visibilityL, 1e-6f);

        float falloff = 1.0f - voH;
        float squared = falloff * falloff;
        float3 fresnel = f0 + (1.0f - f0) * (squared * squared * falloff);
        float3 diffuse = (1.0f - fresnel) * diffuseColor * inversePi;
        float3 specular = fresnel * distribution * visibility;
        direct = (diffuse + specular) * (noL * min(light.w, maxHalf));
    }

    // A constant fill approximates diffuse and specular environment contribution.
    float3 ambient = ((1.0f - f0) * diffuseColor + f0) * min(settings.z, maxHalf);
    return float4(min(direct + ambient, float3(maxHalf)) * opacity, opacity);
}
