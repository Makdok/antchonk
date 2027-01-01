// ncx_r3_chance.hpp - tokens drawn at a temperature: the chance of a token is a function of (seed, place in the text, token), the same for the trunk and for the drafter.
//
// The token drawn is the one with the largest  logit / temperature + g,  g = -log(-log(u)), u uniform in (0, 1), one u per token (Gumbel): an exact draw from the softmax.
// Here u is not taken from a sequence, it is computed from the seed, the place and the token. So:
//   - a seed gives the same text with and without the drafter, whatever the sizes of the windows (they depend on measured times);
//   - the drafter draws from its own idea of the distribution with the SAME g. The two agree far more often than the drafter's most likely token and an independent draw would;
//   - the card draws all the rows of a window by itself: no list of candidates for the host, no wait per row.
#pragma once
#include <cmath>
#include <cstdint>

namespace ncx {

struct Chance {
    uint32_t key = 0, salt = 0;  // from the seed
    float inv_t = 0.f;           // 1 / temperature. 0: no chance, the most likely token
};

__host__ __device__ __forceinline__ uint32_t chance_bits(uint32_t key, uint32_t place, uint32_t token) {  // Philox 2x32, 10 rounds
    uint32_t a = token, b = place;
#pragma unroll
    for (int i = 0; i < 10; ++i) {
        const uint64_t m = (uint64_t)0xD256D193u * a;
        a = (uint32_t)(m >> 32) ^ key ^ b;
        b = (uint32_t)m;
        key += 0x9E3779B9u;
    }
    return a;
}
__host__ __device__ __forceinline__ float chance_g(const Chance& c, uint32_t place, uint32_t token) {
    const float v = fminf(((float)chance_bits(c.key, place ^ c.salt, token) + 0.5f) * 2.3283064365386963e-10f, 0.99999994f);  // 1 - u: small numbers are the ones that matter
    return -logf(-log1pf(-v));
}
constexpr float CHANCE_MIN_T = 1e-6f;  // below: the most likely token (1 / temperature must stay a number)
inline Chance chance_make(uint64_t seed, float temperature) {
    Chance c;
    if (!(temperature >= CHANCE_MIN_T)) return c;
    uint64_t z = seed + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    c.key = (uint32_t)z;
    c.salt = (uint32_t)(z >> 32);
    c.inv_t = 1.f / temperature;
    return c;
}

// What a request asks for. The order: temperature, top_k, top_p, and min_p.
struct Draw {
    Chance c;
    float low = -INFINITY;  // tokens further than this below the most likely one are out: temperature * log(min_p)
    float top_p = 1.f;
    int top_k = 0;          // 0: no limit
    bool on() const { return c.inv_t > 0.f; }
    // The drafter is a flatter copy of the trunk: the two agree most often when its temperature is 0.8 of the trunk's (measured on 2,925 places of 12 texts).
    Chance draft() const { Chance d = c; d.inv_t *= 1.25f; return d; }
};
inline Draw draw_make(uint64_t seed, float temperature, float top_p, float min_p, int top_k) {
    Draw d;
    d.c = chance_make(seed, temperature);
    if (min_p > 0.f) d.low = temperature * std::log(std::fmin(min_p, 1.f));
    d.top_p = top_p;
    d.top_k = top_k > 0 ? top_k : 0;
    return d;
}

}  // namespace ncx
