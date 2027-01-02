// chain.hip - how close to the memory's own speed can a chain of dependent matrix products run on a RX 7900 XTX?
//
// Each stage multiplies an 8-bit 2048 x 2048 matrix (one int8 plane, one fp16 scale per 32 columns) by the output of the stage before it, and requantizes the result per 32 values.
// Ways compared: every stage behind a barrier (ordinary launch); every stage launched at once "beside" the previous one, its weights read first and the values of its input waited for.
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%d %s: %s\n", __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x16 __attribute__((ext_vector_type(16)));
constexpr uint32_t EMPTY = 0xFFFFFFFFu, EMPTY8 = 0x80808080u;
constexpr int N = 2048;
struct Mat { const uint8_t* q; const uint8_t* d; };   // q: int8 [rows][2048]; d: fp16 [rows][64]
struct Vec { uint8_t* x; uint32_t* s; };              // x: int8 [2048]; s: float [64]

#if defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ uint64_t now() { return __builtin_amdgcn_s_sendmsg_rtnl(0x83); }
__device__ __forceinline__ uint32_t same(uint32_t v) { return (uint32_t)__builtin_amdgcn_readfirstlane((int)v); }
template <class V> __device__ __forceinline__ V nt(const uint8_t* base, uint32_t off, int imm) { return __builtin_nontemporal_load(reinterpret_cast<const V*>(base + off + imm)); }
template <int M> __device__ __forceinline__ uint32_t swap_xor(uint32_t x) { return __builtin_amdgcn_update_dpp(x, x, 0x160 + M, 0xf, 0xf, false); }
template <int M> __device__ __forceinline__ float swap_xor(float x) { return __uint_as_float(swap_xor<M>(__float_as_uint(x))); }
__device__ __forceinline__ float swap16(float x) { const uint32_t u = __float_as_uint(x); return __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false)); }
__device__ __forceinline__ float wave_max(float m) {
    m = fmaxf(m, swap_xor<1>(m)); m = fmaxf(m, swap_xor<2>(m)); m = fmaxf(m, swap_xor<4>(m)); m = fmaxf(m, swap_xor<8>(m)); return fmaxf(m, swap16(m));
}
__device__ __forceinline__ float wave_sum(float m) {
    m += swap_xor<1>(m); m += swap_xor<2>(m); m += swap_xor<4>(m); m += swap_xor<8>(m); return m + swap16(m);
}
__device__ __forceinline__ float half_at(uint32_t v, int hi) { return __builtin_bit_cast(_Float16, (uint16_t)(hi ? v >> 16 : v)); }
struct Slice { u32x16 a, b, c, d; u32x8 s; };
__device__ __forceinline__ void load_slice(const void* x, const void* s, Slice& o) {
    __asm__ volatile("s_load_b512 %0, %5, 0x0 glc dlc\n s_load_b512 %1, %5, 0x40 glc dlc\n s_load_b512 %2, %5, 0x80 glc dlc\n s_load_b512 %3, %5, 0xc0 glc dlc\n s_load_b256 %4, %6, 0x0 glc dlc\n s_waitcnt lgkmcnt(0)"
                     : "=&s"(o.a), "=&s"(o.b), "=&s"(o.c), "=&s"(o.d), "=&s"(o.s) : "s"(x), "s"(s) : "memory");
}
__device__ __forceinline__ uint32_t word(const Slice& o, int i) { return i < 16 ? o.a[i] : i < 32 ? o.b[i - 16] : i < 48 ? o.c[i - 32] : o.d[i - 48]; }
__device__ __forceinline__ bool missing(const Slice& o) {
    int m = 0x7fffffff; uint32_t e = 0;
    #pragma unroll
    for (int i = 0; i < 64; ++i) { const int v = (int)word(o, i); m = v < m ? v : m; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) e |= o.s[i];
    return m == (int)EMPTY8 || (e >> 31) != 0;
}
#else
__device__ __forceinline__ uint64_t now() { return 0; }
#endif

__global__ void k_stamp(uint64_t* out) { if (threadIdx.x == 0) *reinterpret_cast<volatile uint64_t*>(out) = now(); }
__global__ void k_empty(uint32_t* x, int words8, uint32_t* s, int words) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    for (int j = i; j < words8; j += gridDim.x * 256) x[j] = EMPTY8;
    for (int j = i; j < words; j += gridDim.x * 256) s[j] = EMPTY;
}
__global__ void k_seed(Vec v, int token) {
    const int i = threadIdx.x;
    if (i < 64) *reinterpret_cast<volatile uint32_t*>(v.s + i) = __float_as_uint(0.01f);
    for (int j = i; j < N / 4; j += 256) *reinterpret_cast<volatile uint32_t*>(v.x + j * 4) = ((j * 7 + token) & 0x3f3f3f3f) | 0x01010101;
}

// One group = 32 outputs (one scale). Wave = 256 columns of those 32 rows: lane = row, the slice of the input in scalar registers.
__global__ void __launch_bounds__(256) k_slab(Mat m, Vec in, Vec out, uint64_t* trace) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float part[8][32];
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), row = blockIdx.x * 32 + lane;
    const uint32_t off = row * N + wave * 256, offd = row * 128 + wave * 16;
    const uint64_t t0 = trace && blockIdx.x == 0 && wave == 0 ? now() : 0;
    u32x4 w[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = nt<u32x4>(m.q, off, i * 16);
    const u32x4 dw = nt<u32x4>(m.d, offd, 0);
    Slice x;
    const void* px = in.x + wave * 256; const void* ps = in.s + wave * 8;
    for (int turn = 0;; ++turn) { load_slice(px, ps, x); if (!missing(x) || turn > 2000000) break; __builtin_amdgcn_s_sleep(1); }
    const uint64_t t1 = trace && blockIdx.x == 0 && wave == 0 ? now() : 0;
    float y = 0.f;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        int s = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s = __builtin_amdgcn_sudot4(true, w[(b * 8 + k) >> 2][k & 3], true, word(x, b * 8 + k), s, false);
        y += (float)s * (half_at(dw[b >> 1], b & 1) * __uint_as_float(x.s[b]));
    }
    part[wave][lane] = y;
    __syncthreads();
    if (wave != 0) return;
    float t = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) t += part[i][lane];
    const float top = wave_max(fabsf(t)), inv = top > 0.f ? 127.f / top : 0.f;
    uint32_t q = ((uint32_t)__float2int_rn(t * inv) & 0xffu) << (8 * (lane & 3));
    q |= swap_xor<1>(q); q |= swap_xor<2>(q);
    if ((lane & 3) == 0) *reinterpret_cast<volatile uint32_t*>(out.x + row) = q;
    if (lane == 0) *reinterpret_cast<volatile uint32_t*>(out.s + blockIdx.x) = __float_as_uint(top * (1.f / 127.f));
    if (trace && blockIdx.x == 0 && lane == 0) { const uint64_t t2 = now(); volatile uint64_t* p = trace; p[0] = t0; p[1] = t1; p[2] = t2; }
#endif
}

// One group = 32 outputs, wave = R whole rows: lane = 64 columns, the input in vector registers.
template <int R>
__global__ void __launch_bounds__(1024 / R) k_rows(Mat m, Vec in, Vec out, uint64_t* trace) {
#if defined(__HIP_DEVICE_COMPILE__)
    __shared__ float part[32];
    const uint32_t lane = threadIdx.x & 31, wave = same(threadIdx.x >> 5), row0 = blockIdx.x * 32 + wave * R;
    const uint64_t t0 = trace && blockIdx.x == 0 && wave == 0 ? now() : 0;
    u32x4 w[R][4]; uint32_t dw[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) w[r][i] = nt<u32x4>(m.q, row0 * N + lane * 64, r * N + i * 16);
        dw[r] = nt<uint32_t>(m.d, row0 * 128 + lane * 4, r * 128);
    }
    u32x4 x[4]; uint64_t sx;
    const uint8_t* px = in.x + lane * 64; const uint32_t* ps = in.s + lane * 2;
    for (int turn = 0;; ++turn) {
        __asm__ volatile("global_load_b128 %0, %5, off glc dlc\n global_load_b128 %1, %5, off offset:16 glc dlc\n global_load_b128 %2, %5, off offset:32 glc dlc\n global_load_b128 %3, %5, off offset:48 glc dlc\n global_load_b64 %4, %6, off glc dlc\n s_waitcnt vmcnt(0)"
                         : "=&v"(x[0]), "=&v"(x[1]), "=&v"(x[2]), "=&v"(x[3]), "=&v"(sx) : "v"(px), "v"(ps) : "memory");
        bool miss = ((uint32_t)sx >> 31) != 0 || (uint32_t)(sx >> 63) != 0;
        int mn = 0x7fffffff;
        #pragma unroll
        for (int i = 0; i < 16; ++i) { const int v = (int)x[i >> 2][i & 3]; mn = v < mn ? v : mn; }
        miss |= mn == (int)EMPTY8;
        if (__builtin_amdgcn_ballot_w32(miss) == 0 || turn > 2000000) break;
        __builtin_amdgcn_s_sleep(1);
    }
    const uint64_t t1 = trace && blockIdx.x == 0 && wave == 0 ? now() : 0;
    const float s0 = __uint_as_float((uint32_t)sx), s1 = __uint_as_float((uint32_t)(sx >> 32));
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int a = 0, b = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { a = __builtin_amdgcn_sudot4(true, w[r][k >> 2][k & 3], true, x[k >> 2][k & 3], a, false); b = __builtin_amdgcn_sudot4(true, w[r][2 + (k >> 2)][k & 3], true, x[2 + (k >> 2)][k & 3], b, false); }
        const float y = wave_sum((float)a * (half_at(dw[r], 0) * s0) + (float)b * (half_at(dw[r], 1) * s1));
        if (lane == 0) part[wave * R + r] = y;
    }
    __syncthreads();
    if (wave != 0) return;
    const float t = part[lane];
    const float top = wave_max(fabsf(t)), inv = top > 0.f ? 127.f / top : 0.f;
    uint32_t q = ((uint32_t)__float2int_rn(t * inv) & 0xffu) << (8 * (lane & 3));
    q |= swap_xor<1>(q); q |= swap_xor<2>(q);
    if ((lane & 3) == 0) *reinterpret_cast<volatile uint32_t*>(out.x + blockIdx.x * 32 + lane) = q;
    if (lane == 0) *reinterpret_cast<volatile uint32_t*>(out.s + blockIdx.x) = __float_as_uint(top * (1.f / 127.f));
    if (trace && blockIdx.x == 0 && lane == 0) { const uint64_t t2 = now(); volatile uint64_t* p = trace; p[0] = t0; p[1] = t1; p[2] = t2; }
#endif
}

template <class... A> void go(bool beside, void (*f)(A...), dim3 g, dim3 b, hipStream_t s, std::type_identity_t<A>... a) {
    void* p[] = {(void*)&a...};
    CK(hipExtLaunchKernel(reinterpret_cast<const void*>(f), g, b, p, 0, s, nullptr, nullptr, beside ? hipExtAnyOrderLaunch : 0));
}
static double host_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    const int M = 64, TURNS = 12;
    hipStream_t st; CK(hipStreamCreate(&st));
    const size_t qb = (size_t)N * N, db = (size_t)N * 128;
    uint8_t *q, *d, *x; uint32_t* s; uint64_t *t, *tr;
    CK(hipMalloc(&q, qb * M)); CK(hipMalloc(&d, db * M)); CK(hipMalloc(&x, (size_t)N * (M + 1))); CK(hipMalloc(&s, 256u * (M + 1)));
    CK(hipHostMalloc(&t, 65536)); CK(hipHostMalloc(&tr, 65536));
    { std::vector<uint8_t> h(qb); uint32_t r = 12345; std::vector<uint16_t> hd(db / 2, 0x1400);
      for (int m = 0; m < M; ++m) { for (size_t i = 0; i < qb; i += 4) { r = r * 1664525u + 1013904223u; const uint32_t v = r ^ r >> 15; std::memcpy(&h[i], &v, 4); } CK(hipMemcpy(q + qb * m, h.data(), qb, hipMemcpyHostToDevice)); CK(hipMemcpy(d + db * m, hd.data(), db, hipMemcpyHostToDevice)); } }
    const double bytes = (double)(qb + db) * M;
    uint32_t want = 0;
    auto run = [&](const char* name, auto fn, int block, bool beside, bool trace) {
        std::vector<double> v; double host = 0; uint32_t sum = 0;
        for (int r = 0; r < TURNS; ++r) {
            const double h0 = host_us();
            go(false, k_empty, dim3(16), dim3(256), st, (uint32_t*)x, N * (M + 1) / 4, s, 64 * (M + 1));
            go(false, k_seed, dim3(1), dim3(256), st, Vec{x, s}, 5);
            go(false, k_stamp, dim3(1), dim3(32), st, t + 2 * r);
            for (int m = 0; m < M; ++m) go(beside, fn, dim3(N / 32), dim3(block), st, Mat{q + qb * m, d + db * m}, Vec{x + (size_t)N * m, s + 64 * m}, Vec{x + (size_t)N * (m + 1), s + 64 * (m + 1)}, trace ? tr + 4 * m : nullptr);
            go(false, k_stamp, dim3(1), dim3(32), st, t + 2 * r + 1);
            host = host_us() - h0;
            CK(hipStreamSynchronize(st));
            v.push_back((t[2 * r + 1] - t[2 * r]) / 100.0);
        }
        std::vector<uint32_t> o(N / 4); CK(hipMemcpy(o.data(), x + (size_t)N * M, N, hipMemcpyDeviceToHost)); for (uint32_t w : o) sum = sum * 31 + w; if (!want) want = sum;
        std::sort(v.begin(), v.end());
        printf("%-34s %7.1f us (least %.1f) = %.2f us a stage, %4.0f GB/s; host %.0f us; %s\n", name, v[TURNS / 2], v[0], v[TURNS / 2] / M, bytes / v[TURNS / 2] / 1e3, host, sum == want ? "same result" : "ANOTHER RESULT");
        if (trace) { const uint64_t z = tr[0]; for (int m = 0; m < M; m += m < 12 ? 1 : 13) printf("   stage %2d: gone %7.2f, inputs there %7.2f, done %7.2f (+%.2f)\n", m, (tr[4 * m] - z) / 100.0, (tr[4 * m + 1] - z) / 100.0, (tr[4 * m + 2] - z) / 100.0, m ? (tr[4 * m + 2] - tr[4 * m - 2]) / 100.0 : 0.0); }
    };
    printf("%d matrices of %.2f MB; at 900 GB/s: %.2f us a stage\n", M, bytes / M / 1e6, bytes / M / 900e3);
    for (int pass = 0; pass < 2; ++pass) {
        run("slices, ordinary", k_slab, 256, false, false);
        run("slices, beside", k_slab, 256, true, false);
        run("rows x4, ordinary", k_rows<4>, 256, false, false);
        run("rows x4, beside", k_rows<4>, 256, true, false);
        run("rows x8, beside", k_rows<8>, 128, true, false);
    }
    run("slices, beside, stamps", k_slab, 256, true, true);
    run("slices, ordinary, stamps", k_slab, 256, false, true);
    return 0;
}
