// ncx_hip_lanes.cuh - keeps the lane exchanges where they are written. Include before any other kernel header.
//
// The compiler of the HIP SDK 7.2 for Windows (clang 21) may move v_permlane16, v_permlanex16 and a DPP8 move into the branch that uses their
// result. In `v += exchange(v); if (lane == 0) out = v;` the exchange then runs with lane 0 alone, the lanes it reads are off, and the sum is wrong.
// The empty instruction below uses the result in place: nothing is left to move. It costs no instruction. clang 23 does not need it; clang 22
// (ROCm 7.2 for Linux) passes the self-test with it, and was not tried without.
#pragma once
#if defined(__HIP_DEVICE_COMPILE__) && __clang_major__ < 23
namespace ncx_lanes {
template <typename T> __device__ __forceinline__ T keep(T v) {
    asm volatile("" : "+v"(v));
    return v;
}
}  // namespace ncx_lanes
#define __builtin_amdgcn_permlane16(...) ::ncx_lanes::keep(__builtin_amdgcn_permlane16(__VA_ARGS__))
#define __builtin_amdgcn_permlanex16(...) ::ncx_lanes::keep(__builtin_amdgcn_permlanex16(__VA_ARGS__))
#define __builtin_amdgcn_mov_dpp8(...) ::ncx_lanes::keep(__builtin_amdgcn_mov_dpp8(__VA_ARGS__))
#endif
