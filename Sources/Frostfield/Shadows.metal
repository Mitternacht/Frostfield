#include <metal_stdlib>
using namespace metal;

struct FrostfieldShadowVertex {
    float4 position [[position]];
};

vertex FrostfieldShadowVertex frostfield_shadow_vertex(
    uint id [[vertex_id]],
    const device float4* vertices [[buffer(0)]],
    constant float4x4& clipFromLocal [[buffer(1)]]
) {
    return {clipFromLocal * vertices[id * 3]};
}
