// ncx_batch_step.inc - one written token of a pooled GGUF model as a list of replayed CUDA graphs. Included by ncx_main.cu, kernels in ncx_batch_step.cu.
//
// The token is cut where the host has something to say, once per MoE layer:
//   graph m   end of MoE layer m-1 (sum of its ten experts, projection, residual write), the layers without experts in between, then MoE layer m: router, latent, publication to the
//             host, the experts the card holds, mixer, shared expert
//   host      waits for the publication of layer m, computes the absent experts on the CPU, writes where each of the ten results is, launches graph m+1
//   last      end of the last MoE layer, dense layers, final norm, LM head
// While the CPU works on the absent experts of layer m the card runs the experts it holds, the mixer and the shared expert of the same layer.
//
// A window (record_hist, 2 to 8 rows) is one token to write followed by proposed ones: same graphs with more rows, one list of graphs per number of rows. The mixers with a state only read
// it (launch_gdp_verify_ro); the caller then keeps the rows it accepts with launch_gdp_commit and sets pos.
//
// Residency: the expert table of the card changes only at the start of a token (the first kernel applies the list of changes), so the host knows for the whole token what each layer finds
// on the card. Promotions are chosen at the end of a token, copied on the copy stream into the slot of an expert this token did not use, and enter the table when their copy is done.
//
// From antchonk 0.3 by Makdok (https://github.com/Makdok/antchonk, MIT), ported to Strata and opened to .strata packs by mlg583.
//   NCX_BATCH=1       this path (off by default). The CPU experts stay on for it, on any link; NCX_CPU_EXPERTS and --cpu-experts still win, and 0 keeps the former path
//   NCX_BATCH_BUDGET=n   promotions per token (default 64; NCX_PROMO_BUDGET=0 stops them on both paths)
//   NCX_BATCH_TIME=1     where the time of a token goes, every 256 tokens or 64 windows; 2: the time of each graph alone on the card (slows the tokens down)
struct Engine::BatchStep {
    ncx::batch::In* in = nullptr;
    ncx::batch::Src* src = nullptr;
    ncx::batch::Pub* pub = nullptr;
    float* y = nullptr;                       // [ROWS * TOPK, LAT] results of the CPU
    ncx::batch::In* d_in = nullptr;              // the same memory as the card sees it
    ncx::batch::Src* d_src = nullptr;
    ncx::batch::Pub* d_pub = nullptr;
    float* d_y = nullptr;
    ncx::batch::Dev* dev = nullptr;
    std::vector<int> moe;                     // layers with experts, in order
    std::vector<cudaGraphExec_t> graphs[ncx::batch::ROWS + 1][2];  // [rows][1]: the attention reads the DSA_TOPK best rows (context longer than that), [0]: every row
    bool seen[ncx::batch::ROWS + 1] = {};        // a window of that many rows has been through the former path
    int rows = 0;                             // rows of d_logits filled by the last graph
    uint32_t seq = 0;
    // residency
    std::vector<char> on;                     // per expert: in the table of the card for the token being written
    std::vector<char> busy;                   // per slot: a copy is on its way into it
    std::vector<char> inflight;               // per expert: it is being copied into a slot
    std::vector<int> changed;                 // experts whose table entry must be sent with the next token
    struct Batch { cudaEvent_t ev; std::vector<std::pair<int, int>> mv; };  // (expert, slot)
    std::deque<Batch> batches;
    std::vector<cudaEvent_t> ev_free;
    std::vector<int> missed;                  // absent experts of this token
    bool synced = false;                      // `on` and the table of the card agree with tier.res
    int budget = 64;
    ncx::NcxCpuExpertJob jobs[ncx::batch::ROWS * TOPK];
    // NCX_BATCH_TIME
    bool timing = false, slices = false;
    std::vector<double> s_pre, s_post;        // per graph: up to its publication, after it
    struct Times { double begin = 0, ids = 0, cpu = 0, launch = 0, end = 0; long n = 0, wait = 0, jobs = 0; } t[ncx::batch::ROWS + 1];  // by number of rows
};

bool Engine::batch_wanted() {
    static const bool wanted = std::getenv("NCX_BATCH") && std::atoi(std::getenv("NCX_BATCH")) != 0;
    return wanted;
}

// setup_experts asks before it decides on the CPU experts (cpu_decided = false): they are only kept for a run that will use these graphs
const char* Engine::batch_refusal(bool cpu_decided) const {
    if (tier.full) return "every expert is on the card";
    if (tier.direct_pin || acfg.direct_pin) return "NCX_DIRECT_PIN is on";
    if (peer) return "two cards share the model";
    if (kv_stream_on) return "the KV cache is not on the card";
    if (kv_type != NcKvType::BF16) return "the KV cache is not bf16";
    if (pack.mx_blocks) return "the experts of this GGUF are MXFP4 blocks";  // the CPU cannot read them in the file
    if (f16tc) return "the FP16 trunk is on (NCX_F16_TRUNK=0 turns it off)";
    const char* overlap = std::getenv("NCX_SM120_OVERLAP");  // decided after the CPU experts
    if (sm120_idx_on || sm120_overlap_on || sm120_v3_trunk_on || (overlap && std::atoi(overlap) != 0)) return "a NCX_SM120_* path is on";  // these keep a second copy of the indexer keys, or pointers to the experts of the pool
    if (!early_on) return "NCX_EARLY=0";
    if (cpu_decided && !cpool) return "there are no CPU experts (NCX_CPU_EXPERTS=0, --cpu-experts 0, NCX_CPU_MAX_PINNED=0, or less than 8 CPU threads)";
    return nullptr;
}

bool Engine::batch_ready(int M) {
    if (!batch_wanted()) return false;
    if (const char* why = batch_refusal(true)) {
        static bool told = false;
        if (!told) std::fprintf(stderr, "[batch] NCX_BATCH=1 is not used: %s\n", why);
        told = true;
        return false;
    }
    if (!cpu_experts_on || !d_tab_all || !stc || tier.nhot_active <= 0) return false;
    if (pp_on || img_active || prof || record_hist != (M > 1) || tap_cb || sub_cb || !taps_dir.empty()) return false;
    if (M < 1 || M > ncx::batch::ROWS || M > Tmax || M > logit_rows || idx_scores_elems < (size_t)M * (((size_t)max_ctx + 3) & ~(size_t)3)) return false;
    if ((((size_t)M * emb_row_bytes + 15) & ~(size_t)15) > (size_t)ncx::batch::EMB_MAX || split_slots_cap < (size_t)M * 32 || !d_split_o || !d_split_ml || !d_idx_scores)
        return false;
    if (M > 1 && !(pos + 1 > DSA_TOPK || pos + M <= DSA_TOPK)) return false;  // every row of a window reads the cache in the same way
    if (bstep) {
        if (bstep->seen[M]) return true;
        bstep->seen[M] = true;
        return false;
    }
    // the first token of the program goes through the former path: it makes the buffers the kernels allocate on first use
    auto* c = new BatchStep;
    for (size_t i = 0; i < L.size(); ++i) if (L[i].ffn == 2) c->moe.push_back((int)i);
    const size_t nm = c->moe.size();
    auto host = [&](auto*& h, auto*& d, size_t n) {
        void* p = nullptr;
        CK(cudaHostAlloc(&p, n * sizeof(*h), cudaHostAllocMapped));
        std::memset(p, 0, n * sizeof(*h));
        h = reinterpret_cast<std::remove_reference_t<decltype(h)>>(p);
        CK(cudaHostGetDevicePointer(&p, p, 0));
        d = reinterpret_cast<std::remove_reference_t<decltype(d)>>(p);
    };
    host(c->in, c->d_in, 1);
    host(c->src, c->d_src, nm);
    host(c->pub, c->d_pub, nm);
    host(c->y, c->d_y, (size_t)ncx::batch::ROWS * TOPK * LAT);
    CK(cudaMalloc(&c->dev, ncx::batch::ROWS * sizeof(ncx::batch::Dev)));
    c->on.assign(tier.res.size(), 0);
    c->busy.assign((size_t)tier.nslots, 0);
    c->inflight.assign(tier.res.size(), 0);
    if (const char* v = std::getenv("NCX_BATCH_BUDGET")) c->budget = std::max(0, std::atoi(v));
    if (!async_promo || promo_budget <= 0) c->budget = 0;
    c->timing = std::getenv("NCX_BATCH_TIME") && std::atoi(std::getenv("NCX_BATCH_TIME")) != 0;
    c->slices = c->timing && std::atoi(std::getenv("NCX_BATCH_TIME")) == 2;
    c->s_pre.assign(nm + 1, 0.0);
    c->s_post.assign(nm + 1, 0.0);
    c->seen[M] = true;
    bstep = c;
    return false;
}

int Engine::batch_rows() const { return bstep ? bstep->rows : 0; }

// ---------------------------------------------------------------------------------------------- the graphs
void Engine::batch_mixer(Layer& l, bool sel, int M) {
    nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, M, H, R, EPS, st, pack.is_gguf, nullptr);
    if (l.mixer == 1) {
        run_gdp(l, M, true);
        qlin_write(l.gdp.wo, d_gdp_onorm, M, false, l.a_write, l.a_ret, d_mixer, nullptr);
        return;
    }
    Dsa& d = l.dsa;
    const ncx::batch::Dev* dev = bstep->dev;
    qlin(d.wq, d_normed, M, d_dsa_q);
    bf16_linear(d_normed, d.wk, d_dsa_k, M, ATT_HD, H);
    bf16_linear(d_normed, d.wv, d_dsa_v, M, ATT_HD, H);
    bf16_linear(d_normed, d.idx_wk, d_idx_k, M, IDX_HD, H);
    nc_layernorm_bf16(d_idx_k, d.kn_w, d.kn_b, d_idx_kn, M, IDX_HD, DSA_EPS, st);
    ncx::batch::launch_dsa_append(d_dsa_k, d_dsa_v, d_idx_kn, (bf16*)d.kc, (bf16*)d.vc, d.ikc, dev, M, st);
    if (sel) {
        const size_t stride = ((size_t)max_ctx + 3) & ~(size_t)3;
        bf16_linear(d_normed, d.idx_wp, d_idx_w, M, IDX_HEADS, H);
        nc_layernorm_bf16(d_normed, d.qn_w, d.qn_b, d_idx_qin, M, H, DSA_EPS, st);
        bf16_linear(d_idx_qin, d.idx_wq_b, d_idx_q, M, IDX_HEADS * IDX_HD, H);
        ncx::batch::launch_dsa_scores(d_idx_q, d_idx_w, d.ikc, d_idx_scores, stride, dev, IDX_HEADS, M, st);
        ncx::batch::launch_dsa_topk(d_idx_scores, stride, d_idx_topk, dev, DSA_TOPK, M, st);
    }
    ncx::batch::launch_dsa_attention(d_dsa_q, (const bf16*)d.kc, (const bf16*)d.vc, sel ? d_idx_topk : nullptr, DSA_TOPK, d_dsa_o, d_split_o, d_split_ml, dev, M, st);
    qlin_write(d.wo, d_dsa_o, M, false, l.a_write, l.a_ret, d_mixer, nullptr);
}

// The kernels of graph m for M rows, launched on st (captured by the caller). Same kernels and same order of the arithmetic as forward() with that many rows.
void Engine::batch_slice(int m, bool sel, int M) {
    BatchStep& c = *bstep;
    const int nm = (int)c.moe.size();
    if (m == 0) {
        const bool raw = embed_t->code == ncx::C_BF16;
        ncx::batch::launch_begin(c.d_in, c.dev, raw ? (uint8_t*)d_emb : d_emb_raw, d_tab_all, M, st);
        if (!raw) ncx::launch_decode_bf16(embed_t->code, d_emb_raw, M, H, embed_t->fwht, d_e8p, d_emb, st);
        nc_embed_to_wide_streams(d_emb, d_streams, M, H, R, st);
    } else {
        Layer& p = L[(size_t)c.moe[(size_t)m - 1]];
        ncx::batch::launch_sum(c.d_src + (m - 1), xs.y, c.d_y, d_topk_wts, d_zroute, M, st);
        nc_rmsnorm_bf16(d_zroute, p.latent_norm, d_znorm, M, LAT, EPS, st);
        bf16_linear(d_znorm, p.up, d_routed_out, M, H, LAT);
        nc_wide_write(d_streams, d_routed_out, d_shared_out, p.f_write, p.f_ret, MAX_FORGET, M, H, R, st, pack.is_gguf);
    }
    const int from = m ? c.moe[(size_t)m - 1] + 1 : 0, to = m < nm ? c.moe[(size_t)m] : (int)L.size();
    for (int i = from; i < to; ++i) {
        Layer& l = L[(size_t)i];
        if (l.mixer) batch_mixer(l, sel, M);
        if (l.ffn == 1) {
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, M, H, R, EPS, st, pack.is_gguf, nullptr);
            qlin(l.d_w1, d_ffn_in, M, d_dense_inter);
            const bool fuse = !l.d_w2.bf;
            if (!fuse) nc_clamped_relu2_inplace(d_dense_inter, (int64_t)M * 12288, CLAMP, st);
            qlin_write(l.d_w2, d_dense_inter, M, fuse, l.f_write, l.f_ret, d_ffn_out, nullptr);
        }
    }
    if (m == nm) {
        nc_wide_read_rmsnorm(d_streams, readout, final_norm, d_final_h, M, H, R, EPS, st, pack.is_gguf, nullptr);
        qlin_f32(lm_head, d_final_h, M, d_logits);
        return;
    }
    Layer& l = L[(size_t)c.moe[(size_t)m]];
    nc_wide_read_rmsnorm(d_streams, l.sc_read, l.sc_norm, d_shortcut, M, H, R, EPS, st, pack.is_gguf, nullptr);
    bf16_linear(d_shortcut, l.gate, d_router, M, NEXP, H);
    nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, M, NEXP, TOPK, ROUTED_SCALE, true, st);
    bf16_linear(d_shortcut, l.down, d_latent, M, LAT, H);
    ncx::batch::launch_publish(d_topk_ids, d_latent, c.dev, c.d_pub + m, M, st);
    ncx::launch_expert_prep(d_latent, M, xs, st);
    ncx::set_expert_rows(M);
    ncx::launch_expert_pairs(d_tab_all + (size_t)l.moe_slot * NEXP, d_topk_ids, nullptr, M * TOPK, TOPK, CLAMP, d_e8p, xs, st);
    if (l.mixer) batch_mixer(l, sel, M);
    nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, M, H, R, EPS, st, pack.is_gguf, nullptr);
    qlin(l.sh_w1, d_ffn_in, M, d_shared_inter);
    qlin_act(l.sh_w2, d_shared_inter, M, d_shared_out);
}

void Engine::batch_capture(bool sel, int M) {
    BatchStep& c = *bstep;
    const double t0 = now_s();
    size_t nodes = 0, free0 = 0, free1 = 0, tot = 0;
    ncx_mem_info(&free0, &tot);
    auto& gs = c.graphs[M][sel];
    CK(cudaStreamSynchronize(st));
    for (int m = 0; m <= (int)c.moe.size(); ++m) {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        size_t n = 0;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        batch_slice(m, sel, M);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGetLastError());  // a launch the card refuses says so only here
        CK(cudaGraphGetNodes(gr, nullptr, &n));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        CK(cudaGraphDestroy(gr));
        gs.push_back(ge);
        nodes += n;
    }
    ncx_mem_info(&free1, &tot);
    std::fprintf(stderr, "[batch] %s run as %zu graphs, %zu kernels (%s), captured in %.0f ms, %.1f MiB of VRAM\n", M == 1 ? "written tokens" : ("windows of " + std::to_string(M) + " tokens").c_str(), gs.size(), nodes,
                 sel ? "attention on the best rows" : "attention on every row", 1e3 * (now_s() - t0), ((double)free0 - (double)free1) / 1048576.0);
}

// ---------------------------------------------------------------------------------------------- residency
// the promotions whose copy is done become usable
void Engine::batch_land(bool all) {
    BatchStep& c = *bstep;
    while (!c.batches.empty()) {
        BatchStep::Batch& b = c.batches.front();
        if (all) CK(cudaEventSynchronize(b.ev));
        else {
            const cudaError_t q = cudaEventQuery(b.ev);
            if (q == cudaErrorNotReady) return;
            CK(q);
        }
        for (auto& [g, s] : b.mv) {
            tier.res[(size_t)g] = s;
            c.busy[(size_t)s] = 0;
            c.inflight[(size_t)g] = 0;
            c.changed.push_back(g);
        }
        c.ev_free.push_back(b.ev);
        c.batches.pop_front();
    }
}

// before anything else than batch_forward uses or moves the experts: nothing in flight, the layers it changed marked for the per-layer table copies of the former path
void Engine::batch_settle() {
    if (!bstep) return;
    batch_logits = false;
    batch_land(true);
    for (int g : bstep->changed) tab_dirty[(size_t)(g / NEXP)] = 1;
    bstep->changed.clear();
    if (bstep->synced) vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);  // the former path chooses its victims there
    bstep->synced = false;
}

void Engine::batch_places() {
    BatchStep& c = *bstep;
    if (!c.synced) {
        // the former path enters an expert in tier.res as soon as its copy is queued: the table may only name it once the copy is done
        CK(cudaStreamSynchronize(stc));
        std::fill(promo_pending.begin(), promo_pending.end(), 0);
        for (size_t sl = 0; sl < tab_dirty.size(); ++sl) tab_flush((int)sl);
        for (size_t g = 0; g < c.on.size(); ++g) c.on[g] = tier.res[g] >= 0 && tier.res[g] < tier.nhot_active;
        c.busy.assign((size_t)tier.nslots, 0);
        c.inflight.assign(tier.res.size(), 0);
        c.synced = true;
    }
    batch_land(false);
    int n = 0;
    std::sort(c.changed.begin(), c.changed.end());
    c.changed.erase(std::unique(c.changed.begin(), c.changed.end()), c.changed.end());
    if (c.changed.size() > (size_t)ncx::batch::DELTAS) { std::fprintf(stderr, "[batch] too many expert moves in one token\n"); std::exit(7); }
    for (int g : c.changed) {
        const int r = tier.res[(size_t)g];
        c.on[(size_t)g] = r >= 0;
        c.in->delta[n++] = ncx::batch::Delta{g, 0, r >= 0 ? tier.d_pool + tier.slot_off[(size_t)r] : nullptr};
    }
    c.in->n_delta = n;
    c.changed.clear();
}

// After the last expert of a token: the most used of the absent experts replace the least used of the same size, when they are used clearly more (admit_margin).
void Engine::batch_promote(uint64_t clock0) {
    BatchStep& c = *bstep;
    if (c.budget <= 0 || c.missed.empty() || c.batches.size() >= 4) return;
    auto worth = [&](int g) { return tier.heat[(size_t)g]; };
    auto density = [&](int g) { return worth(g) / (float)pack.experts[(size_t)g].bytes; };
    static const float min_uses = std::getenv("NCX_BATCH_MIN_USES") ? (float)std::atof(std::getenv("NCX_BATCH_MIN_USES")) : 2.0f;
    auto& cand = c.missed;
    cand.erase(std::remove_if(cand.begin(), cand.end(), [&](int g) { return worth(g) < min_uses || c.inflight[(size_t)g] || tier.res[(size_t)g] >= 0; }), cand.end());  // absent for this token, yet already on its way
    const size_t k = std::min<size_t>(cand.size(), (size_t)c.budget);
    std::partial_sort(cand.begin(), cand.begin() + (std::ptrdiff_t)k, cand.end(), [&](int a, int b) { return density(a) > density(b); });
    BatchStep::Batch b{};
    for (size_t i = 0; i < k; ++i) {
        const int g = cand[i];
        const uint32_t need = pack.experts[(size_t)g].bytes;
        int best = -1;
        float hb = 1e30f;
        uint64_t lb = ~0ull;
        for (int s = 0; s < tier.nhot_active; ++s) {
            if (tier.slot_cap[(size_t)s] != need || c.busy[(size_t)s] || tier.last[(size_t)s] >= clock0) continue;  // read by a kernel of this token
            const int gv = tier.slot_g[(size_t)s];
            const float h = gv < 0 ? -1.f : worth(gv);
            if (h < hb || (h == hb && tier.last[(size_t)s] < lb)) { hb = h; lb = tier.last[(size_t)s]; best = s; }
        }
        if (best < 0 || worth(g) <= hb * admit_margin) continue;
        const int gv = tier.slot_g[(size_t)best];
        if (gv >= 0) { tier.res[(size_t)gv] = -1; c.changed.push_back(gv); }
        fetch_expert(g, best, stc);
        tier.slot_g[(size_t)best] = g;
        tier.last[(size_t)best] = tier.clock++;
        c.busy[(size_t)best] = 1;
        c.inflight[(size_t)g] = 1;
        b.mv.push_back({g, best});
    }
    if (b.mv.empty()) return;
    if (c.ev_free.empty()) { CK(cudaEventCreateWithFlags(&b.ev, cudaEventDisableTiming)); }
    else { b.ev = c.ev_free.back(); c.ev_free.pop_back(); }
    CK(cudaEventRecord(b.ev, stc));
    const cudaError_t q = cudaStreamQuery(stc);  // Windows: hands the copies to the card now
    if (q != cudaErrorNotReady) CK(q);
    c.batches.push_back(std::move(b));
}

// ---------------------------------------------------------------------------------------------- one token
static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

void Engine::batch_wait(const volatile uint32_t* flag, uint32_t seq) {
    for (uint32_t n = 1; *flag != seq; ++n) {
        cpu_relax();
        if (n & 0x3FFFF) continue;
        const cudaError_t e = cudaStreamQuery(st);
        if (e == cudaErrorNotReady) continue;
        if (e == cudaSuccess && *flag == seq) break;
        std::fprintf(stderr, "CUDA error while waiting for a layer: %s\n", e == cudaSuccess ? "the card finished without publishing it" : cudaGetErrorString(e));
        std::exit(5);
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}

void Engine::batch_forward(const int* ids, int M) {
    BatchStep& c = *bstep;
    if (pos + M > max_ctx) { std::fprintf(stderr, "forward: T=%d pos=%d exceeds limits\n", M, pos); std::exit(4); }
    const double t0 = c.timing ? now_s() : 0;
    if (kv_elastic && kv_arena.bytes_needed((size_t)(pos + M)) > 0) {
        batch_settle();
        if (!ensure_kv_for(pos + M)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + M); std::exit(5); }
    }
    ++promo_gen;
    const bool sel = pos + 1 > DSA_TOPK;
    auto& gs = c.graphs[M][sel];
    if (gs.empty()) batch_capture(sel, M);
    batch_places();
    const uint32_t seq = ++c.seq;
    c.in->pos = pos;
    c.in->seq = seq;
    c.in->emb_bytes = (int32_t)((emb_row_bytes * (size_t)M + 15) & ~(size_t)15);  // the card copies 16 bytes at a time
    for (int r = 0; r < M; ++r) std::memcpy(c.in->emb + (size_t)r * emb_row_bytes, emb_host.data() + (size_t)ids[r] * emb_row_bytes, emb_row_bytes);
    if ((heat_rows += M) >= 64) { for (float& h : tier.heat) h *= 0.75f; heat_rows = 0; }
    c.missed.clear();
    const uint64_t clock0 = tier.clock;
    const int nm = (int)c.moe.size(), np = M * TOPK;
    BatchStep::Times& tt = c.t[M];
    double ta = c.timing ? now_s() : 0;
    tt.begin += ta - t0;
    for (int m = 0; m < nm; ++m) {
        std::atomic_thread_fence(std::memory_order_seq_cst);  // what the graph reads is written
        CK(cudaGraphLaunch(gs[(size_t)m], st));
        (void)cudaStreamQuery(st);  // Windows: hands the work to the card now
        const double tb = c.timing ? now_s() : 0;
        const ncx::batch::Pub& pub = c.pub[m];
        batch_wait(&pub.flag, seq);
        const double tc = c.timing ? now_s() : 0;
        if (c.slices) { CK(cudaStreamSynchronize(st)); c.s_pre[(size_t)m] += tc - ta; c.s_post[(size_t)m] += now_s() - tc; }
        const int slot = L[(size_t)c.moe[(size_t)m]].moe_slot, base_g = slot * NEXP;
        int32_t* row = c.src[m].row;
        int nj = 0;
        const size_t first_missed = c.missed.size();
        for (int p = 0; p < np; ++p) {
            const int g = base_g + pub.ids[p];
            tier.heat[(size_t)g] += 1.0f;
            if (c.on[(size_t)g]) {
                row[p] = -1;
                tier.last[(size_t)tier.res[(size_t)g]] = tier.clock++;
                ++tier.hits;
                continue;
            }
            const ncx::Expert& x = pack.experts[(size_t)g];
            const TierHome home = source_home(g);
            if (home == HOME_PACK) {
                ++tier.ssd_reads;
                ncx_prefetch_mmap(pack.at(x.off), x.w1_raw_bytes);
                ncx_prefetch_mmap(pack.at(x.w2_file_off), x.w2_raw_bytes);
            }
            ncx::NcxCpuExpertJob& j = c.jobs[nj];
            j.slab = home == HOME_PINNED ? tier.pin_host_ptr(g) : home == HOME_PAGEABLE ? tier.h_pageable.data() + tier.pageable_off[(size_t)g] : pack.at(x.off);
            j.w2_ptr = home == HOME_PACK ? pack.at(x.w2_file_off) : nullptr;
            j.w2off = h_tab_meta[(size_t)g].w2off;
            j.c1 = h_tab_meta[(size_t)g].c1;
            j.c2 = h_tab_meta[(size_t)g].c2;
            j.flags = h_tab_meta[(size_t)g].flags;
            j.z = pub.z + (size_t)(p / TOPK) * LAT;
            j.zh = nullptr;
            j.y = c.y + (size_t)nj * LAT;
            row[p] = nj++;
            if (M == 1 || std::find(c.missed.begin() + (std::ptrdiff_t)first_missed, c.missed.end(), g) == c.missed.end()) c.missed.push_back(g);
        }
        tier.misses += (uint64_t)nj;
        tier.cpu_expert_calls += (uint64_t)nj;
        if (nj) { cpool->submit(c.jobs, nj); cpool->wait(); }
        if (c.timing) {
            const double td = now_s();
            tt.launch += tb - ta;
            tt.ids += tc - tb;
            tt.cpu += td - tc;
            tt.wait += nj > 0;
            tt.jobs += nj;
            ta = td;
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    CK(cudaGraphLaunch(gs[(size_t)nm], st));
    (void)cudaStreamQuery(st);
    if (c.slices) { CK(cudaStreamSynchronize(st)); c.s_pre[(size_t)nm] += now_s() - ta; }
    batch_promote(clock0);
    pos += M;
    c.rows = M;
    batch_logits = true;
    if (c.timing) {
        tt.end += now_s() - ta;
        const int every = c.slices || M == 1 ? 256 : 64;
        if (++tt.n % every == 0) {
            const double k = 1e3 / every;
            std::fprintf(stderr, "[batch] %d row%s, ms per pass: start %.3f, launches %.3f, waiting for the card %.3f, CPU experts %.3f (%.1f layers, %.1f results), end %.3f\n", M, M > 1 ? "s" : "",
                         k * tt.begin, k * tt.launch, k * tt.ids, k * tt.cpu, (double)tt.wait / every, (double)tt.jobs / every, k * tt.end);
            tt = BatchStep::Times{};
            if (c.slices) {
                double a = 0, b = 0;
                for (int m = 0; m <= nm; ++m) {
                    a += c.s_pre[(size_t)m];
                    b += c.s_post[(size_t)m];
                    std::fprintf(stderr, "[batch] graph %2d (up to layer %2d): %4.0f us before the experts are known, %4.0f us after\n", m, m < nm ? c.moe[(size_t)m] : (int)L.size() - 1,
                                 1e6 * c.s_pre[(size_t)m] / 256, 1e6 * c.s_post[(size_t)m] / 256);
                    c.s_pre[(size_t)m] = c.s_post[(size_t)m] = 0;
                }
                std::fprintf(stderr, "[batch] the card alone: %.2f + %.2f = %.2f ms per pass\n", 1e3 * a / 256, 1e3 * b / 256, 1e3 * (a + b) / 256);
            }
        }
    }
}
