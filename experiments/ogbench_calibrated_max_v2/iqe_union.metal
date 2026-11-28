#include <metal_stdlib>
using namespace metal;

// One thread per eight-interval IQE component. The output has (edges, 64).
// Earlier intervals are ordered lexicographically by (start, coordinate).
kernel void union_components(device float* output,
                             device const float* phi,
                             constant uint& count,
                             uint component [[thread_position_in_grid]]) {
    if (component >= count) return;
    float start[8];
    float end[8];
    uint offset = component * 8;
    for (uint i = 0; i < 8; ++i) {
        start[i] = phi[offset + i];
        end[i] = max(start[i], phi[offset + 512 + i]);
    }
    float length = 0.0f;
    for (uint i = 0; i < 8; ++i) {
        float covered = start[i];
        for (uint j = 0; j < 8; ++j) {
            bool earlier = start[j] < start[i] || (start[j] == start[i] && j < i);
            if (earlier) covered = max(covered, end[j]);
        }
        length += max(0.0f, end[i] - covered);
    }
    output[component] = length;
}
