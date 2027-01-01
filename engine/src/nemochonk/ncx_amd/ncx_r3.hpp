// ncx_r3.hpp - switches of the RDNA3 (gfx11) prefill path: ncx_r3_dsa.cuh, ncx_r3_mqa.cuh, ncx_r3_gate.cuh, ncx_gdp_rdna3_seq.cuh, the routed experts
// (ncx_expert_grouped_hip.inc for the Strata packs, ncx_r3_iq.cuh for the GGUF IQ* files) and the super-batch reads of the server.
//
//   NCX_R3=0           everything below goes back to the path of Strata 0.2.40. The routed experts keep its bits, not its machine code (their kernels are templates now, without
//                      its scratch memory): to compare speeds, run the program Strata ships
//   NCX_R3_DSA=0       DSA scores:       k_dsa_indexer_scores_vec
//   NCX_R3_TOPK=0      DSA selection:    k_topk_det_fast
//   NCX_R3_MQA=0       DSA attention:    k_mqa_prefill_whole_row_portable
//   NCX_R3_GATE=0      router gate:      nc_bf16_linear_f32 (rocBLAS)
//   NCX_R3_GEMM=0      other matrices:   nc_bf16_linear (rocBLAS)
//   NCX_R3_EXPERTS=0   routed experts:   k_expert_act_q8_hip over all the pairs of every launch (same bits either way)
//   NCX_R3_IQ=0        IQ* experts:      the grouped kernels of ncx_hip_iq.cuh (latents and activations in INT8, here they stay in BF16)
//   NCX_R3_GRID=0      routed experts:   grids for 512 experts at every launch, however few the table holds (same bits either way)
//   NCX_R3_ORDER=0     super-batches:    the mixer of a layer before its experts (same bits either way)
//   NCX_GDP_SCAN=2     GDP recurrence:   k_gdp_scan_prompt (0 = ncx_gdp_rdna3_seq.cuh, 1 = k_gdp_scan_strided; 0 and 1 give the same bits)
//   NCX_SERVE_SUPER=0  server:           forward() on at most 4096 tokens
// One-token decode:
//   NCX_R3_FLOW=0      router ids and expert table by copies and event waits (ncx_r3_flow.hpp)
//   NCX_R3_RELAY=0     --cpu-experts: slabs promoted from pageable memory are staged by the thread that feeds the card (PromoRelay, ncx_main.cu)
//   NCX_R3_COPY=1      off unless asked for: missing experts copied by a kernel, not by the copy engine (ncx_r3_copy.hpp)
//   NCX_R3_TRUNK=0     decode (T=1..8) IQ/Q4_K/Q8_0 trunk GEMVs, g_in6, fused wide_read+q32, fused epq, fused wide_write (ncx_r3_decode.cuh)
//   NCX_R3_ROUTER=0    decode (T=1..8) NT BF16 GEMV, gate+down, 1-barrier DPP top-k, combine+norm, up+wide_write (ncx_r3_decode.cuh)
//   NCX_R3_XDEC=0      decode (T=1..8) single-pair NT IQ routed experts (ncx_r3_decode.cuh)
//   NCX_R3_GDP_DEC=0   decode (T=1..8) 512-thread DPP GDP recurrence (g_fused & 1-launch g_ver_ro) with fused q32 (ncx_r3_decode.cuh)
//   NCX_R3_ATTN=0      decode (T=1..8) DSA attention in two kernels, the choice of the positions then the reading of their keys and values (ncx_r3_attn.cuh); 0 = the next line
//   NCX_R3_DSA_DEC=0   decode (T=1..8) fused dsa_in+dsa_q & single-read BF16/INT8 score+top-k (ncx_r3_dsa_dec.cuh)
//   NCX_R3_DSA_I8=1    decode (T=1..4) INT8 shadow index keys from 49,152 positions (132 bytes per position and DSA layer, outside of the pool), off by default; 2 = from 32K
//   NCX_R3_LAT8=0      the 8-bit latent matrices are kept as bf16 (the 8-bit kernels give every weight the same bits)
//   NCX_R3_HEAD=0      argmax and draws (T=1..4) from the high plane of the LM head, the rows that may win read again in full (ncx_r3_head.hpp). Its margin is statistical:
//                      NCX_R3_HEAD_K=9 standard deviations by default, NCX_R3_HEAD_CHECK=1 compares every result with the whole product, NCX_R3_HEAD_STATS=1 counts
//   NCX_R3_IO=0        ids, tokens and results through mapped memory instead of copies (ncx_r3_io.hpp)
//   NCX_R3_CHANCE=0    the draw of a token at a temperature made on the card (ncx_r3_chance.hpp)
//   NCX_R3_DRAFT=0     the drafter in small matrices that stay in the cache of the card (ncx_r3_draft.hpp)
//   NCX_R3_AHEAD=0     all the kernels of a window launched without waiting for the card once (ncx_r3_ahead.hpp); NCX_R3_AHEAD_CHECK=1 compares the table of the card with the host's
//   NCX_R3_OUT=0       windows launched ahead (T=1..4): the output matrix of a mixer is launched beside its recurrence and waits for its values
//   NCX_XPACK=3        windows launched ahead: rows per packet of routed experts at most
// Reads:
//   NCX_READ_CPU=0     the processor computes the missing experts that few rows use (ncx_r3_lend.inc). Off: a read in forward() gives the same bits whatever experts are on the card. A
//                      super-batch does not, it adds the resident experts of a token first: in the server, reads of 1024 tokens or more when this is off
//   NCX_R3_FLOW=0      (reads of one chunk too) the experts that the router chose, and the latents for the processor, handed over by mapped memory instead of copies (ncx_r3_flow.hpp)
//   NCX_R3_IQ_MIN=n    tokens from which a read goes by super-batches
//   NCX_R3_IQ_ROWS=300 tokens from which a shorter read multiplies the experts straight from the blocks of the file (ncx_r3_iq.inc), and no longer borrows the buffers of the
//                      kernels of ncx_hip_iq.cuh
// The process:
//   NCX_PRIORITY=0     server on Windows: priority just above the other programs, or writing waits behind those that keep every core busy (ncx_serve.inc)
// Memory of the card:
//   NCX_CARD_BLOCKS=0  the small buffers are cut from common blocks (ncx_card_hip.hpp)
//   NCX_LENT_READS=0   the scratch of a read is borrowed from the pool of experts for the time of the read (pp_begin, ncx_main.cu)
//   NCX_ELASTIC_KV=0   the pages of the KV cache are taken from the pool of experts as the conversation grows (ncx_overlay_hip.hpp)
// To measure:
//   NCX_STAMP=1        time line of the decode windows, 2 = of the reads too; NCX_STAMPLOG=<file>: every window. NCX_HOSTTIME=1: what the host spends launching
// A variable of its own always wins over NCX_R3.
#pragma once
#include <cstdlib>

namespace ncx {

struct R3Switch {
    int dsa = -1, topk = -1, mqa = -1, gate = -1, gemm = -1, experts = -1, iq = -1;  // -1 = the environment decides, 0 = the kernel Strata ships, 1 = the RDNA3 one
    int gdp = -1;                                  // -1, or a value of NCX_GDP_SCAN
    unsigned topk_runs = 0, mqa_runs = 0, experts_runs = 0;  // launches of the RDNA3 selection, attention and experts: their launchers fall back without telling the caller
    unsigned refused = 0;                          // launches the runtime refused: the shipped kernel ran instead
};
extern R3Switch r3_switch;  // ncx_kernels.cu; only `hiptest` sets the switches, to run both versions in one process, and reads the counters

inline int r3_env(const char* name) {  // value of `name`, or of NCX_R3 when it is not set, or 1
    const char* v = std::getenv(name);
    if (v == nullptr) v = std::getenv("NCX_R3");
    return v != nullptr ? std::atoi(v) : 1;
}

}  // namespace ncx
