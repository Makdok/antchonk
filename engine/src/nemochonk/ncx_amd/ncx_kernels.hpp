// ncx_kernels.hpp - host-callable launchers of the ncx kernels (ncx_kernels.cu)
#pragma once
#include <vector>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "ncx_card_hip.hpp"  // AMD: small buffers are cut from blocks of our own
#include <cstdint>
#if !defined(_WIN32)
#include <unistd.h>
#endif

#include "ncx_r3.hpp"

namespace ncx {

// An event behind the launches of a stream, that nobody waits for. Windows sends launches in batches: the event sends what is there. Linux inside
// Windows (WSL) leaves what a kernel wrote for the host in the cache of the card until an event passes. Linux on a PC needs neither.
inline void send_launches(cudaEvent_t kick, cudaStream_t st) {
#if !defined(_WIN32)
    static const bool wsl = access("/dev/dxg", F_OK) == 0;
    if (!wsl) return;
#endif
    (void)cudaEventRecord(kick, st);
}

struct ExpDesc {
    const uint8_t* base;  // device pointer to the expert slab (w1 at +0, w2 at +w2off)
    uint32_t w2off;
    uint8_t c1, c2;
    uint16_t flags;       // bit0 w1 fwht128, bit1 w2 fwht128
};

struct ExpertScratch {
    float* zp = nullptr;  // [T,768]
    float* zh = nullptr;  // [T,768]
    float* h = nullptr;   // [P,4096]
    float* a = nullptr;   // [P,4096] (unused since the activation is fused into the w2 kernel)
    const __nv_bfloat16* z = nullptr;  // latent input of the current call
    float* y = nullptr;   // [P,768]
    int8_t* aq = nullptr; // [P,8192] activation planes of the second matrix (Ampere int8 expert path, ncx_sm86_experts.cuh)
    float* as = nullptr;  // [P,32] its per-128 scales
};

void launch_decode_bf16(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p,
                        __nv_bfloat16* out, cudaStream_t st);
void launch_decode_f32(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p, float* out,
                       cudaStream_t st);
void launch_gather_embed(const __nv_bfloat16* table, const int* d_ids, int T, int H, __nv_bfloat16* out, cudaStream_t st);
extern void (*g_probe)(const char*);
extern int g_expert_mode;
extern int g_trunk_dp;  // Ampere class: dp4a single-token trunk GEMV (ncx_sm86_trunk.cuh)
extern int g_expert_i8;  // Ampere class (ncx_sm86_experts.cuh): 1 = int8 activations, 2 = 16-bit activations (two int8 planes); needs ExpertScratch::aq / as
void set_expert_shapes(int w1r, int w2p, int int8);
void set_grouped_prefill(bool on);
void set_grouped_dp4a(int mode);
void set_grouped_i8(int mode);  // sp-pp: 0 TF32 grouped experts, 1 / 2 INT8 mma grouped experts (ncx_expert_grouped_i8.inc)
void set_grouped_f16(bool on);  // sp-pp-old: FP16 wmma grouped experts (sm_70 / sm_75)
void set_bw_experts(bool on);  // sp-pp-bw: sm_120 block-scaled MXFP4 MMA experts for the grouped prefill path (no-op elsewhere)
void set_expert_rows(int t);  // rows of the forward call about to launch experts (grouped TF32 path: only chunks of >= 32 rows)
void launch_expert_prep(const __nv_bfloat16* z, int T, ExpertScratch& sc, cudaStream_t st);
// n_present: how many experts have a slab in tab, when the caller knows it (0 = unknown). It bounds the grids of the grouped path of gfx11 and gfx12; the result does not depend on it.
void launch_expert_pairs(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
                         const uint8_t* e8p, ExpertScratch& sc, cudaStream_t st, int n_present = 0);
bool expert_pairs_split();  // -1 = an empty place of d_pairs: allowed?
void launch_expert_combine(const float* y, const float* wts, int T, int K10, __nv_bfloat16* z_out, cudaStream_t st);
void launch_expert_combine_accum(const ExpDesc* tab, const int32_t* ids, const float* y, const float* wts, int T, int K10,
                                 float* z_acc, bool first_group, cudaStream_t st);
void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t st);
void launch_relayout_s8(const uint8_t* raw, size_t nsb, int8_t* q, float* sc, cudaStream_t st);
void launch_xprep(const __nv_bfloat16* x, int M, int K, bool fwht, float* xh, cudaStream_t st);
void launch_xprep_act(const __nv_bfloat16* x, int M, int K, bool fwht, float cs, float* xh, cudaStream_t st);
void launch_gemv_q8_bf16(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, __nv_bfloat16* y, cudaStream_t st);
void launch_gemv_q8_f32(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, float* y, cudaStream_t st);
bool gemv_fused_supported(int K);
int gemv_bench_main();
void set_gemm_wmma(bool on);  // AMD: native Wave32 INT8 WMMA / RDNA2 fdot2 GEMM for M > 8 (ncx_hip_gemm.cuh)
void set_hip_lds_tb(int mode);  // AMD: LDS-staged TB=8 multi-token decode trunk GEMV (0=off, 1=M>=2, 2=M>=1)
bool launch_gemm_q8_wmma_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, __nv_bfloat16* y, cudaStream_t st);
bool launch_gemm_q8_wmma_act_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float cs, __nv_bfloat16* y, cudaStream_t st);
bool launch_gemm_q4_wmma_bf16(const uint8_t* raw, const uint16_t* sd, const uint32_t* su, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y, cudaStream_t st);
bool launch_gemm_q8_wmma_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st);
bool launch_gemm_q4_wmma_f32(const uint8_t* raw, const uint16_t* sd, const uint32_t* su, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st);
namespace r3wait {
// The `stop` words of the two launchers, for the message of the one that sees it first.
inline const volatile uint32_t* stop_words[2] = {nullptr, nullptr};
inline void tell_stops() {
    for (int i = 0; i < 2; ++i)
        if (stop_words[i] && *stop_words[i]) {
            std::fprintf(stderr, "[ncx] %s: wait %u gave up at %u\n", i ? "drafter" : "windows ahead", *stop_words[i] & 255u, *stop_words[i] >> 8);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));  // all those that gave up, and when: the later ones waited for what the first one did not do
            const volatile uint32_t* const noted = stop_words[i] + 32;
            for (int w = 0; w < 32; ++w)
                if (noted[w]) std::fprintf(stderr, "[ncx]   wait %d: %+.1f us\n", w, (int32_t)(noted[w] - noted[*stop_words[i] & 31u]) * 0.01);
        }
}
}
// A kernel launched beside the one that writes its inputs, which it reads as they come (their places are emptied first, ncx_r3_wait.cuh). stop = nullptr: the usual launch.
struct R3Beside {
    uint32_t* stop = nullptr;
    uint32_t limit_ms = 0;
};
void launch_gdp_fused(const __nv_bfloat16* fused_in, int T,
                      __nv_bfloat16* q_st, const __nv_bfloat16* q_w,
                      __nv_bfloat16* k_st, const __nv_bfloat16* k_w,
                      __nv_bfloat16* v_st, const __nv_bfloat16* v_w,
                      const float* A_log, const float* dt_bias, float* ssm_state,
                      const __nv_bfloat16* o_norm_w, __nv_bfloat16* out,
                      int n_heads, float decay_lower_bound, float eps,
                      __nv_bfloat16* q_hist, __nv_bfloat16* k_hist,
                      __nv_bfloat16* v_hist, float* ssm_hist, cudaStream_t st, R3Beside by = {});
bool gemv_dm_supported(int K);
void launch_gemv_dm_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y, cudaStream_t st);
void launch_gemv_dm_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st);
void launch_scatter_rows(const float* src, const int* pidx, int n, float* y, cudaStream_t st);
bool launch_gdp_in6(const int codes[4], const uint8_t* const raws[4], const int ns[4], const __nv_bfloat16* w_decay, int n_decay,
                    const __nv_bfloat16* w_beta, int n_beta, const __nv_bfloat16* x, int M, int K, __nv_bfloat16* dst, cudaStream_t st);  // HIP; false = not handled
void launch_router_to_host(const int* ids, const __nv_bfloat16* lat, int T, int K10, int LATN, int* h_ids, uint32_t* h_lat, cudaStream_t st);  // h_*: device pointers of mapped host memory; h_lat may be null
void launch_stream_slabs(const ExpDesc* tab, const int* ids, int np, const uint32_t* nbytes, unsigned long long* sink, int blocks_x, cudaStream_t st);
void launch_top8_softmax(const float* lg, int rows, int n, int* top_pos, float* top_val, float* pmax, cudaStream_t st);
void launch_gemv_q8f_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y,
                          cudaStream_t st);
void launch_gemv_q8f_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float* y, cudaStream_t st);
// sp-trunk: GEMV whose epilogue applies the residual write of the 3 wide streams (T == 1; streams [3][N], N = hidden size), same arithmetic as nc_wide_write
struct WrArgs {
    float* streams = nullptr;
    const float* wp = nullptr;   // write_logit [3]
    const float* rp = nullptr;   // retention_logit [3]
    const __nv_bfloat16* extra = nullptr;  // optional second update row, added in float before the update
    float mf = 0.f;              // max_forget
};
void launch_gemv_q8f_write(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, bool act, float cs, const WrArgs& wr, cudaStream_t st);
void r3_own_slots(cudaStream_t st);  // the buffers the RDNA3 kernels of a queue keep: made at load, never behind a closed gate (hipMemset waits for the queue it lands on)
void dm_init_slots(cudaStream_t second_st);  // sp-trunk: plane scratch of the dp4a trunk GEMV
void dm_set_global(bool on);                 // arch table dm_global / NCX_DM_SMEM=1: false keeps the shared-memory kernel
// sp-pp-trunk: INT8 tensor-core prefill GEMM of the S8_K trunk (M >= 32 rows, sm_80+). Needs pp_trunk_init once (plane scratch for max_rows x max_k).
bool pp_trunk_init(int max_rows, int max_k, int x16);
bool pp_trunk_ready(int M, int K);
int pp_trunk_tile_rows(int M, int K);
void launch_pp_gemm_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs,
                         __nv_bfloat16* y, cudaStream_t st);
// DP4A S8_K prefill (sm_61+). K must be a multiple of 128. Scratch holds the activation planes and scales.
inline size_t pp_dp4a_bytes(int M, int K, bool x16) {
    const size_t elems = (size_t)M * K;
    return elems * (x16 ? 2 : 1) + elems / 128 * sizeof(float);
}
void launch_pp_dp4a_gemm_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs,
                              __nv_bfloat16* y, bool x16, void* scratch, cudaStream_t st);
void launch_pp_dp4a_gemm_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht,
                             float* y, bool x16, void* scratch, cudaStream_t st);
void launch_l2_prefetch(const void* p, size_t bytes, unsigned* sink, int blocks, cudaStream_t st);
void launch_dequant_q8(const int8_t* q, const float* sc, int N, int K, bool fwht, __nv_bfloat16* out, cudaStream_t st);
// Native sub-byte trunk QLin kernels (S4_K, S3_K, MXFP4; ncx_qsub_trunk.cuh)
void launch_relayout_s4(const uint8_t* raw, size_t nsb, uint8_t* q4, uint16_t* sd, uint32_t* su, cudaStream_t st);
void launch_relayout_s3(const uint8_t* raw, size_t nsb, uint8_t* q3_lo, uint8_t* q3_hi, uint16_t* sd, uint32_t* su, cudaStream_t st);
void launch_dequant_qsub(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                         int N, int K, bool fwht, __nv_bfloat16* out, cudaStream_t st);
void launch_gemv_qsub_bf16(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                           const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y, cudaStream_t st);
void launch_gemv_qsub_f32(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                          const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st);
void launch_pp_gemm_qsub_bf16(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                              const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y, cudaStream_t st);
void launch_pp_gemm_qsub_f32(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                             const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st);
// sp-pp-old (sm_70 / sm_75, NVIDIA): FP16 tensor-core prefill of the trunk (ncx_oldtc.cuh)
#if !defined(STRATA_USE_HIP)
void launch_dequant_q8_h(const int8_t* q, const float* sc, int N, int K, bool fwht, __half* out, cudaStream_t st);
void launch_dequant_qsub_h(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                           int N, int K, bool fwht, __half* out, cudaStream_t st);
void launch_bf16_to_h(const __nv_bfloat16* x, __half* out, size_t n, cudaStream_t st);
void launch_slice_out_bf16(const float* c, int M, int nn, int N, int n0, __nv_bfloat16* y, cudaStream_t st);
void launch_slice_out_f32(const float* c, int M, int nn, int N, int n0, float* y, cudaStream_t st);
#endif
void launch_sort_topk_rows(int32_t* rows, int nrows, int topk, cudaStream_t st);
void launch_topk_det(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st);
bool launch_dsa_indexer_scores_fast(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                    const __nv_bfloat16* idx_k_cache, float* scores,
                                    int pos_start, int T, int idx_heads, int idx_dim, int sm_ver, cudaStream_t st);
void launch_topk_det_fast(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st);
bool launch_dsa_segments(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache, float* scores, size_t elems, int32_t* topk_out, int pos_start, int T,
                         int topk, int idx_heads, int idx_dim, cudaStream_t st);  // more than 128K keys: scores and selection of all the rows. false = nothing launched
int dsa_score_rows(int rows);                           // query rows to score at once when the score buffer holds `rows` of them
size_t dsa_score_elems(size_t elems, size_t max_ctx);   // floats of the score buffer, given the shipped size
bool launch_gate_gemm_f32(const __nv_bfloat16* x, const __nv_bfloat16* w, float* y, int M, int N, int K, cudaStream_t st);  // false = use nc_bf16_linear_f32()
bool launch_gemm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int M, int N, int K, cudaStream_t st);      // more than 8 rows; false = use nc_bf16_linear()
#if defined(STRATA_USE_HIP)
// The same product with w in slices (ncx_r3_gate.cuh): w takes sliced_rows(N) rows
constexpr int sliced_rows(int N) { return (N + 255) & ~255; }
bool gemm_slices_on(const __nv_bfloat16* x, int M, int N, int K);
bool launch_gemm_slices(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int M, int N, int K, cudaStream_t st);
bool launch_decode_slices(int code, const void* src, int rows, int cols, int first, __nv_bfloat16* w, cudaStream_t st);  // the rows `first` and next of w. code < 0: src holds BF16 rows
#endif
bool launch_topk_par(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, uint32_t* scratch, size_t scratch_words, cudaStream_t st);  // Strata 0.2.44
bool launch_mqa_prefill_whole_row(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                                  const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                                  int pos_start, int T, int n_heads, int sm_ver, cudaStream_t st);
bool reserve_gdp_halo(int T);  // pre-allocate GDP halo buffers before any stream capture (#11047)
void launch_gdp_prefill_fused(__nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv,
                              const __nv_bfloat16* conv_w, const float* A_log, const float* dt_bias,
                              float* ssm, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                              void* wy_ws, size_t wy_ws_bytes,
                              int T, int H, float decay_lower_bound, float eps, cudaStream_t st);
// Milestone 4: zero-history speculative verify (read-only on live state) + single-launch 2D-grid multi-layer GDP commit
struct GdpCommitDesc {
    const __nv_bfloat16* ver_fused;
    __nv_bfloat16* q_conv;
    __nv_bfloat16* k_conv;
    __nv_bfloat16* v_conv;
    const __nv_bfloat16* conv_w;
    const float* A_log;
    const float* dt_bias;
    float* ssm;
};
void launch_gdp_verify_ro(const GdpCommitDesc& desc, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                          int T, int H, float decay_lower_bound, float eps, cudaStream_t st, R3Beside by = {});
void launch_gdp_commit(const GdpCommitDesc* d_descs, int n_layers, int n_commit, int H, float decay_lower_bound, cudaStream_t st);
void launch_gdp_commit(const GdpCommitDesc* d_descs, int n_layers, const uint32_t* d_n_commit, int H, float decay_lower_bound, cudaStream_t st);  // the number of rows is read on the card
// Fused wide-residual write + 0/1/2 wide-read+RMSNorm in one PDL-overlapped launch (R=3, H%4==0, bit-exact with nc_wide_write + nc_wide_read_rmsnorm)
void launch_wide_step(float* streams,
                      const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                      const float* write_param, const float* ret_param, float max_forget,
                      const float* read_param0, const __nv_bfloat16* norm_w0, __nv_bfloat16* out0,
                      const float* read_param1, const __nv_bfloat16* norm_w1, __nv_bfloat16* out1,
                      int T, int H, float eps, cudaStream_t st);
void launch_routed_experts(const ExpDesc* tab, const int* d_ids, const float* d_wts, const __nv_bfloat16* z, int T,
                           int K10, float clamp_scale, const uint8_t* e8p, ExpertScratch& sc, __nv_bfloat16* z_out,
                           cudaStream_t st);

// Fast Partial-MTP kernels (ncx_mtp_kernels.cuh)
struct MtpRingMeta {
    int32_t pos;      // logical position of row 0 being written / queried
    int32_t pos_lo;   // lowest valid logical position in ring
    int32_t n_tiles;  // active 32-row tiles in proxy head
    int32_t pad;
};
struct MtpActBlk32 {
    int32_t qw[8];    // 32 symmetric int8 quantized activations
    float d;          // amax / 127
    float s;          // d * sum(q)
};
struct MtpProxyResult {
    int32_t tok;      // exact argmax token id in [0..VOCAB-1]
    float prob;       // calibrated top-1 softmax probability
    float logit;      // exact logit of best token
    int32_t row;      // proxy row index
};
struct alignas(16) MtpDraftBox {  // the result of the head in mapped host memory (ncx_r3_io.hpp): one store of 16 bytes
    int32_t tok;
    float prob;
    uint32_t tag;     // written with the rest: the host waits for the number it gave
    int32_t row;
};
struct MtpHeadPick {  // memory of the card: the candidates of the proxy head, best first
    float val[64], exact[64];
    int32_t row[64];
    int32_t n;
    uint32_t arrived;  // blocks that have scored theirs; 0 between two launches
};
struct MtpLmHeadView {
    int code = 0;                // C_S8_K, C_S4_K, C_S3_K, C_MXFP4, or 0 (BF16)
    const int8_t* q = nullptr;   // S8_K
    const float* sc = nullptr;   // S8_K
    const uint8_t* raw = nullptr; // S4_K / S3_K / MXFP4
    const uint8_t* hi = nullptr;  // S3_K / MXFP4
    const uint16_t* sd = nullptr; // S4_K / S3_K
    const uint32_t* su = nullptr; // S4_K / S3_K
    const __nv_bfloat16* bf = nullptr; // BF16
    bool two_plane = false;      // 2-plane 16-row tiled Q4_K (ncx_r3_head.hpp)
};
void launch_mtp_router_topk(const float* router_logits, const float* router_biases, const uint8_t* res_mask,
                            int32_t* topk_ids, float* topk_wts, int T, int E, int K, float routed_scale,
                            int router_mode, cudaStream_t st);
void launch_mtp_kv_ring_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                               int8_t* kc_i8, int8_t* vc_i8, float* ks_f32, float* vs_f32,
                               const MtpRingMeta* d_meta, int pos_imm, int N, int W_mtp, cudaStream_t st);
void launch_mtp_mqa_ring(const __nv_bfloat16* q,
                         const int8_t* kc_i8, const int8_t* vc_i8,
                         const float* ks_f32, const float* vs_f32,
                         const MtpRingMeta* d_meta, int pos_imm, int pos_lo_imm,
                         int N, int W_mtp, int n_splits,
                         float* split_o, float* split_ml, __nv_bfloat16* out, cudaStream_t st);
void launch_mtp_res3_rmsnorm(const __nv_bfloat16* a, const __nv_bfloat16* b, const __nv_bfloat16* c,
                             const __nv_bfloat16* w, __nv_bfloat16* out, int N, int H, float eps, cudaStream_t st);
void launch_split_q8_cols(const int8_t* q_in, const float* sc_in,
                          int8_t* q_left, float* sc_left,
                          int8_t* q_right, float* sc_right,
                          int N, int H, cudaStream_t st);
void launch_mtp_proxy_pack_rows(const MtpLmHeadView& lm,
                                const int32_t* d_rows, const int32_t* d_toks, int n_rows,
                                int32_t* d_dvocab, uint4* proxy_codes, __half2* proxy_scales, cudaStream_t st);
void launch_mtp_proxy_head(const __nv_bfloat16* x, bool fwht,
                           const MtpLmHeadView& lm,
                           const int32_t* d_dvocab, const uint4* proxy_codes, const __half2* proxy_scales,
                           int n_tiles, float* d_x_rot, MtpActBlk32* d_act_blk,
                           float* d_tile_m, float* d_tile_z, float* d_cand_val, int32_t* d_cand_row,
                           MtpProxyResult* d_out, cudaStream_t st);
#if defined(STRATA_USE_HIP)
bool mtp_head_host_ok(const MtpLmHeadView& lm);
// The same head, the exact scores on 64 blocks instead of one, the result in `box` (an address of the card in mapped host memory).
void launch_mtp_proxy_head_host(const __nv_bfloat16* x, bool fwht, const MtpLmHeadView& lm,
                                const int32_t* d_dvocab, const uint4* proxy_codes, const __half2* proxy_scales,
                                int n_tiles, float* d_x_rot, MtpActBlk32* d_act_blk,
                                float* d_tile_m, float* d_tile_z, float* d_cand_val, int32_t* d_cand_row,
                                MtpHeadPick* pick, MtpDraftBox* box, uint32_t tag, cudaStream_t st);
#endif

struct LogitCand { int32_t id; float val; };
void launch_filter_logits(const float* logits, int vocab, const float* d_max_val, float offset, int32_t* d_cnt,
                          LogitCand* d_out, int max_out, cudaStream_t st,
                          int top_k = 0, uint32_t* d_hist = nullptr, float* d_cut = nullptr);

// GSQ-RCO GGUF IQ* / Q4_K / Q8_0 / R4 kernels
void set_gguf_iq_experts(bool on);
#if defined(STRATA_USE_HIP)
void set_gguf_iq_layer_codes(int c1, int c2);
int hip_r4_code_for_iq(int code);
int launch_repack_iq_to_r4_hip(int src_code, const uint8_t* src, uint8_t* dst, int64_t total_blocks, cudaStream_t st);
// Routed experts of the IQ* files in long reads, RDNA3 only (ncx_r3_iq.cuh). Order of the calls: ncx_r3_iq.inc
constexpr int r3q_items(int np) { return 4 * 512 + np / 128; }   // items of np pairs, at most: ceil(n / 128) for the n pairs of each quarter of an expert
struct R3qSub { int first, n, stg; };                        // experts [first, first + n) of the list of a layer. stg: the staging group that brings them, -1 = resident
struct R3qLot { int sub, first, n; int2 range[4]; };         // pairs [first, first + n) of the layer, all of the same sub-group; range: {first item, items} of 32, 64, 96 and 128 pairs
bool r3q_on();                                               // an RDNA3 card, and NCX_R3_IQ is not 0
bool r3q_known(int code);                                    // IQ1_S to IQ3_S
int r3q_plan(const int32_t* counts, const int16_t* who, const std::vector<R3qSub>& subs, int room, int32_t* plan, std::vector<R3qLot>& lots);  // the number of items
void launch_r3q_count(const int32_t* ids, int np, int32_t* counts, cudaStream_t st);
void launch_r3q_order(const int32_t* ids, int np, const int32_t* plan, int n_items, int32_t* order, int32_t* rank, int4* items, cudaStream_t st);
void launch_r3q_pairs(const ExpDesc* list, int c1, int c2, const int4* items, const int2* ranges, const int32_t* order, const __nv_bfloat16* z, float clamp_scale,
                      __nv_bfloat16* h, float* y, bool in_place, cudaStream_t st);  // ranges: those of the lot. h: [its pairs][4096], y: [its pairs][768], or [all the pairs][768] in_place
void launch_r3q_combine(const int32_t* rank, const R3qLot& lot, const float* y, const float* wts, int T, bool begins, float* z_acc, cudaStream_t st);
// RDNA3 decode kernels (T=1..8, ncx_r3_decode.cuh, gated by NCX_R3_TRUNK / NCX_R3_ROUTER / NCX_R3_XDEC / NCX_R3_GDP_DEC)
bool r3_router_on();
// One launch: the write of what the residual is owed (u0 + u1, waited for value by value; u0 = nullptr: none), then the read for the router (out0 = nullptr: none) and the one for
// the mixer or the dense part (q32: quantized too), then `start` = `tag` for the queue that waits for them. It empties the outputs of the layer that comes next (`empty`).
struct R3WideStep {
    const __nv_bfloat16 *u0 = nullptr, *u1 = nullptr;
    const float *wp = nullptr, *rp = nullptr;
    const float *rd0 = nullptr, *rd1 = nullptr;
    const __nv_bfloat16 *nw0 = nullptr, *nw1 = nullptr;
    __nv_bfloat16 *out0 = nullptr, *out1 = nullptr;
    bool q32 = false, beside = false;  // beside: launched with the kernel before it, which writes u0 or u1
    __nv_bfloat16* empty[3] = {};
    uint32_t *stop = nullptr, *start = nullptr;
    uint32_t tag = 0, limit_ms = 0;
    __nv_bfloat16* fused = nullptr;  // emptied too: the inputs of the recurrence of the mixer, n_fused values per row
    int n_fused = 0;
    int n_xq = 0;                    // and the quantized inputs (so many values per row) of a matrix that waits for them: launch_r3_out
};
// The experts of one layer, in a window launched ahead (ncx_r3_ahead.hpp)
struct R3Lookup {
    const ExpDesc* tab = nullptr;   // the table of the card; base = nullptr: not there
    int32_t* here = nullptr;        // one place per (row, expert) pair: the pair when its expert is on the card, else -1
    const int32_t* n_late = nullptr;
    const uint32_t* late = nullptr;  // the others, from the host: pair << 16 | expert
    uint32_t* go = nullptr;         // `tag` once the experts that are on the card may start
    uint32_t* stop = nullptr;
    uint32_t tag = 0, limit_ms = 0;
};
bool r3_step_ok(int T, int H, int R);
// The output matrix of the recurrence, launched before its inputs are there, on any queue: `trunk` is the one the recurrence runs on.
bool r3_out_ok(int code, int M, int N, int K, cudaStream_t trunk);
bool launch_r3_out(int code, const uint8_t* raw, int M, int N, __nv_bfloat16* y, cudaStream_t trunk, R3Beside by, cudaStream_t st);
bool launch_r3_wide_step(float* streams, const R3WideStep& s, int T, int H, int R, float eps, float max_forget, bool prebaked, cudaStream_t st);
bool launch_r3_wide_read_rmsnorm(const float* streams, const float* d_read_param, const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                                 int T, int H, int R, float eps, cudaStream_t st, bool prebaked, bool emit_q32);
bool launch_r3_gemv_iq_epq(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, float cs,
                           __nv_bfloat16* y, bool write_y, cudaStream_t st);
bool launch_r3_gemv_iq_write(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, bool act, float cs,
                             __nv_bfloat16* y, float* streams, const __nv_bfloat16* extra,
                             const float* wp, const float* rp, float max_forget, bool prebaked, cudaStream_t st);
bool launch_r3_bf16_linear(const __nv_bfloat16* A, const __nv_bfloat16* W, __nv_bfloat16* C, int M, int N, int K, cudaStream_t st);
bool launch_r3_bf16_linear_f32(const __nv_bfloat16* A, const __nv_bfloat16* W, float* C, int M, int N, int K, cudaStream_t st);
// The up projection beside a kernel of another queue. W8: the matrix as it is in the file (Q8_0), its weights rounded to bf16 as they are read, in place of W.
bool launch_r3_bf16_beside(const __nv_bfloat16* A, const __nv_bfloat16* W, const uint8_t* W8, __nv_bfloat16* C, int M, int N, int K, cudaStream_t st);
bool launch_r3_bf16_write(const __nv_bfloat16* A, const __nv_bfloat16* W, __nv_bfloat16* C, int M, int N, int K,
                          float* streams, const __nv_bfloat16* extra, const float* wp, const float* rp,
                          float max_forget, bool prebaked, cudaStream_t st);
bool launch_r3_gate_down(const __nv_bfloat16* A, const __nv_bfloat16* W1, const __nv_bfloat16* W2, const uint8_t* W2q8,
                         float* C1, __nv_bfloat16* C2, __nv_bfloat16* H2, int M, int N1, int N2, int K, cudaStream_t st);
bool launch_r3_moe_router_topk(const float* logits, const float* biases, int32_t* ids, float* wts,
                               int T, int E, int K, float routed_scale, bool bias_in_score_space, cudaStream_t st, int32_t* h_ids = nullptr);  // h_ids: the ids go there too
bool launch_r3_combine_norm(const float* y, const float* wts, const __nv_bfloat16* w, __nv_bfloat16* out,
                            int T, int K10, float eps, cudaStream_t st);
// The same two for a window launched ahead, each beside the kernel whose results it reads. The choice empties the places of the results of the experts (y, h) and gives its ids to
// the host, each with h_tag and, above the 9 bits of the expert, one that says whether it is on the card.
bool launch_r3_choice(const float* logits, const float* biases, int32_t* ids, float* wts, int T, float routed_scale, float* y, float* h, int32_t* h_ids, uint32_t h_tag,
                      const R3Lookup& look, cudaStream_t st);
bool launch_r3_sum(const float* y, const float* wts, const __nv_bfloat16* w, __nv_bfloat16* out, int T, float eps, const R3Lookup& look, cudaStream_t st);
// The pairs of `look.here`: the rows that share an expert read it once (ncx_hip_iq.cuh).
bool launch_expert_packets(int part, const R3Lookup& look, const int* d_ids, int T, int K10, float clamp_scale, ExpertScratch& sc, cudaStream_t st);
// The pairs of `look.late`, once the first matrices (part 1) or the second ones (part 2) of their experts are on the card.
bool launch_expert_late(int part, const R3Lookup& look, int T, int K10, float clamp_scale, ExpertScratch& sc, cudaStream_t st);
// RDNA3 DSA decode kernels (T=1..8, ncx_r3_dsa_dec.cuh, gated by NCX_R3_DSA_DEC)
bool launch_r3_dsa_in(const __nv_bfloat16* x, int wq_code, const uint8_t* wq_raw,
                      const __nv_bfloat16* wk, const __nv_bfloat16* wv,
                      const __nv_bfloat16* idx_wk, const __nv_bfloat16* kn_w, const __nv_bfloat16* kn_b,
                      const __nv_bfloat16* idx_wp, const __nv_bfloat16* qn_w, const __nv_bfloat16* qn_b,
                      const __nv_bfloat16* idx_wq_b,
                      __nv_bfloat16* dsa_q, __nv_bfloat16* kc, __nv_bfloat16* vc,
                      __nv_bfloat16* d_idx_k, __nv_bfloat16* ikc,
                      __nv_bfloat16* idx_w, __nv_bfloat16* idx_q,
                      int p0, int kv_p0, int M, int K, int n_q, int n_kv, int idx_heads, int idx_hd,
                      float eps, bool with_q, cudaStream_t st);
bool launch_r3_dsa_score_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache,
                              float* scores, size_t scores_elems, int32_t* topk_out,
                              int pos_start, int T, int idx_heads, int idx_hd, int topk, cudaStream_t st);
// Before a window of at most 4 rows is launched: room for max_kv positions in the INT8 copies of the index keys of the DSA layers (NCX_R3_DSA_I8). May wait for the card.
void r3_dsa_reserve(const __nv_bfloat16* const* keys, int n, int max_kv, cudaStream_t st);
// The whole attention of a window of at most 8 tokens (ncx_r3_attn.cuh, NCX_R3_ATTN): which positions, then what is read there. false = nothing launched
bool launch_r3_attn_choose(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache, float* scores, size_t scores_elems, int32_t* list, int p0, int T,
                           R3Beside b, cudaStream_t st);
bool launch_r3_attn_read(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const int32_t* list, float* sums, float* scales, __nv_bfloat16* out, int p0, int T,
                         cudaStream_t st);
#else
bool launch_repack_iq_to_r4(int src_code, const uint8_t* src, uint8_t* dst, int64_t total_blocks, cudaStream_t st);
void launch_decode_iq_h(int code, const uint8_t* src, int rows, int cols, __half* out, cudaStream_t st);
#endif
void launch_gemv_iq_bf16(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, bool act, float cs, __nv_bfloat16* y, cudaStream_t st);
void launch_gemv_iq_f32(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K, float* y, cudaStream_t st);
#if !defined(STRATA_USE_HIP)
void launch_gdp_in_iq6(const int codes[4], const uint8_t* const raws[4], const int ns[4],
                       const __nv_bfloat16* w_decay, int n_decay, const __nv_bfloat16* w_beta, int n_beta,
                       const __nv_bfloat16* x, int M, int K, __nv_bfloat16* dst, cudaStream_t st);
#endif
void launch_pack_6_bf16(const __nv_bfloat16* a0, int n0, const __nv_bfloat16* a1, int n1,
                        const __nv_bfloat16* a2, int n2, const __nv_bfloat16* a3, int n3,
                        const __nv_bfloat16* a4, int n4, const __nv_bfloat16* a5, int n5,
                        __nv_bfloat16* dst, int T, cudaStream_t st);
}  // namespace ncx
