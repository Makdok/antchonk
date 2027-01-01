// ncx_r3_lend.inc - the processor lends a hand to a read. Included by ncx_main.cu before run_moe_pool().
//
// A read of 65 to about 4,000 tokens waits for the link: most experts it lacks are used by one to eight rows, and each costs the card a whole copy. While the link brings the
// busiest ones, the processor computes the others where they are, in pinned RAM, and the card picks its results up from mapped memory. The cost model below has fixed figures: the
// same read is always shared the same way. Its products differ from the card's in rounding only, and are closer to the exact ones (relative error 0.006 against 0.008).
//
// It has threads of its own, never those of NCX_CPU_EXPERTS: windows of the decoder do not change. Nothing is allocated on the card, 18 MiB of pinned RAM.
// NCX_READ_CPU=0: off, 1: on other cards than RDNA3 too. NCX_READ_CPU_THREADS: its threads (all those of the processor but four, 8 at most).

void Engine::setup_read_cpu() {
    const char* env = std::getenv("NCX_READ_CPU");
    const bool on = env ? std::atoi(env) != 0 : ncx::r3_env("NCX_READ_CPU") != 0 && arch.cls == ncx::ArchClass::RDNA3 && !arch.integrated && !want_golden;
    if (!on || tier.full || peer || tier.pin_bytes == 0 || tier.h_pin == nullptr) return;
    const int hw = std::max(1, (int)std::thread::hardware_concurrency());
    int thr = std::clamp(hw > 4 ? hw - 4 : (hw > 1 ? hw - 1 : 1), 1, 8);
    if (const char* v = std::getenv("NCX_READ_CPU_THREADS")) thr = std::atoi(v);
    if (thr < 2) return;  // one thread is the caller: it would start with the wait

    const int max_t = std::max(Tmax, pp_max);
    const int max_p = std::min<int>(max_t * TOPK, 4096);
    if (max_t <= 8 || max_p <= 0) return;

    uint16_t* h_lat_p = nullptr;
    float* h_y_p = nullptr;
    void* d_y_p = nullptr;
    int* h_p_p = nullptr;
    void* d_p_p = nullptr;
    bool ok = (cudaHostAlloc((void**)&h_lat_p, (size_t)max_t * LAT * sizeof(uint16_t), cudaHostAllocMapped) == cudaSuccess) &&
              (cudaHostAlloc((void**)&h_y_p, (size_t)max_p * LAT * sizeof(float), cudaHostAllocMapped) == cudaSuccess) &&
              (cudaHostGetDevicePointer(&d_y_p, h_y_p, 0) == cudaSuccess) &&
              (cudaHostAlloc((void**)&h_p_p, (size_t)max_p * sizeof(int), cudaHostAllocMapped) == cudaSuccess) &&
              (cudaHostGetDevicePointer(&d_p_p, h_p_p, 0) == cudaSuccess);
    if (!ok) {
        (void)cudaGetLastError();
        if (h_p_p) (void)cudaFreeHost(h_p_p);
        if (h_y_p) (void)cudaFreeHost(h_y_p);
        if (h_lat_p) (void)cudaFreeHost(h_lat_p);
        std::fprintf(stderr, "[ncx] read_cpu: pinned/mapped host allocation failed, disabled\n");
        return;
    }

    read_cpu.pool.reset(new ncx::NcxCpuExpertPool(thr, pack.e8p));
    if (pack.is_gguf && std::strncmp(read_cpu.pool->isa(), "avx2", 4) != 0 && std::strncmp(read_cpu.pool->isa(), "avx512", 6) != 0) {  // these formats one value at a time: slower than the link
        read_cpu.pool.reset();
        (void)cudaFreeHost(h_p_p);
        (void)cudaFreeHost(h_y_p);
        (void)cudaFreeHost(h_lat_p);
        return;
    }
    read_cpu.h_lat = h_lat_p;
    read_cpu.h_y = h_y_p;
    read_cpu.d_y = static_cast<float*>(d_y_p);
    read_cpu.h_p = h_p_p;
    read_cpu.d_p = static_cast<int*>(d_p_p);
    read_cpu.max_T = max_t;
    read_cpu.max_pairs = max_p;
    read_cpu.h_zf.assign((size_t)max_t * LAT, 0.0f);
    read_cpu.zf_gen.assign((size_t)max_t, 0u);
    read_cpu.gen = 0;
    read_cpu.jobs.reserve((size_t)max_p);

    // Deterministic cost-model constants (no runtime timers): effective PCIe link vs CPU bandwidth sharing DDR4.
    read_cpu.bw_link_gbs = 25.0;
    if (thr <= 5) { read_cpu.bw_cpu_gbs = 10.5 * thr / 5; read_cpu.row_us = 35.0 * 5 / thr; }
    else if (thr == 6) { read_cpu.bw_cpu_gbs = 11.5; read_cpu.row_us = 30.0; }
    else { read_cpu.bw_cpu_gbs = 12.2; read_cpu.row_us = 25.0; }

    std::fprintf(stderr, "[ncx] read_cpu: %d threads (%s), max_T=%d max_pairs=%d (%.1f MiB pinned host, 0 VRAM)\n",
                 thr, read_cpu.pool->isa(), max_t, max_p,
                 ((size_t)max_t * LAT * 2 + (size_t)max_p * (LAT * 4 + 4)) / 1048576.0);
}

void Engine::teardown_read_cpu() {
    if (read_cpu.pool) read_cpu.pool.reset();
}

void Engine::free_read_cpu() {
    if (read_cpu.h_p) { (void)cudaFreeHost(read_cpu.h_p); read_cpu.h_p = nullptr; read_cpu.d_p = nullptr; }
    if (read_cpu.h_y) { (void)cudaFreeHost(read_cpu.h_y); read_cpu.h_y = nullptr; read_cpu.d_y = nullptr; }
    if (read_cpu.h_lat) { (void)cudaFreeHost(read_cpu.h_lat); read_cpu.h_lat = nullptr; }
}

bool Engine::read_cpu_ok(int T) const {
    static const bool nocopy = std::getenv("NCX_PP_NOCOPY") != nullptr;
    return read_cpu.pool != nullptr && !nocopy && T > 8 && pp_on && T <= read_cpu.max_T &&
           !peer && taps_dir.empty() && !sub_cb;
}

void Engine::read_cpu_split(const std::vector<int>& resident, std::vector<int>& missing,
                            const std::vector<std::vector<int>>& by_e, int base_g, int T) {
    read_cpu.jobs.clear();
    if (missing.empty()) return;

    const double inv_bw_link = 1.0 / (read_cpu.bw_link_gbs * 1000.0);  // us per byte
    const double inv_bw_cpu = 1.0 / (read_cpu.bw_cpu_gbs * 1000.0);    // us per byte
    // Estimated GPU compute time of the resident group (overlaps PCIe copies; no link wait once gpu_link_us <= t_before_us).
    const double t_before_us = 10.5 * (double)resident.size();
    const double pair_us = r3iq_rows(base_g / NEXP, T) ? 0.3 : 1.0;  // what a pair of an expert brought by the link costs the card, by the kernels that compute it

    struct Cand { int e; int rows; uint32_t bytes; };
    std::vector<Cand> cand;
    cand.reserve(missing.size());

    double gpu_link_us = 0.0;
    int gpu_pairs = 0;
    for (int e : missing) {
        const int g = base_g + e;
        const uint32_t bytes = pack.experts[(size_t)g].bytes;
        const int rows = (int)by_e[(size_t)e].size();
        gpu_link_us += (double)bytes * inv_bw_link;
        gpu_pairs += rows;
        if (source_home(g) == HOME_PINNED && rows > 0 && rows <= 8) {
            cand.push_back({e, rows, bytes});
        }
    }
    if (cand.empty() || gpu_link_us <= t_before_us) return;

    // Deterministic order: smallest row count first, tie-break by expert id.
    std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
        return a.rows != b.rows ? (a.rows < b.rows) : (a.e < b.e);
    });

    uint8_t picked[NEXP] = {};
    double cpu_us = 0.0;
    int cpu_pairs = 0;
    int cpu_experts = 0;

    for (const Cand& c : cand) {
        if (gpu_link_us <= t_before_us) break;
        if (cpu_pairs + c.rows > read_cpu.max_pairs) continue;
        const int passes = (c.rows + 3) / 4;
        const double c_cpu = (double)passes * ((double)c.bytes * inv_bw_cpu) + (double)(c.rows - passes) * read_cpu.row_us;
        const double c_link = (double)c.bytes * inv_bw_link;
        const double tail_before = (gpu_pairs > 0) ? (350.0 + pair_us * (double)gpu_pairs) : 0.0;
        const int gpu_pairs_after = gpu_pairs - c.rows;
        const double tail_after = (gpu_pairs_after > 0) ? (350.0 + pair_us * (double)gpu_pairs_after) : 0.0;
        const double before = std::max(cpu_us, std::max(t_before_us, gpu_link_us) + tail_before);
        const double after = std::max(cpu_us + c_cpu, std::max(t_before_us, gpu_link_us - c_link) + tail_after);
        if (after >= before) break;
        picked[(size_t)c.e] = 1;
        cpu_us += c_cpu;
        gpu_link_us -= c_link;
        gpu_pairs = gpu_pairs_after;
        cpu_pairs += c.rows;
        ++cpu_experts;
    }

    if (cpu_experts == 0) return;

    // Advance generation counter for lazy bf16 -> fp32 latent conversion (touched tokens only).
    if (++read_cpu.gen == 0u) {
        std::fill(read_cpu.zf_gen.begin(), read_cpu.zf_gen.end(), 0u);
        read_cpu.gen = 1u;
    }
    const uint32_t gen = read_cpu.gen;

    size_t write_i = 0;
    for (size_t i = 0; i < missing.size(); ++i) {
        const int e = missing[i];
        if (!picked[(size_t)e]) {
            missing[write_i++] = e;
            continue;
        }
        const int g = base_g + e;
        const uint8_t* slab = tier.h_pin + tier.pin_off[(size_t)g];
        const ncx::ExpDesc& meta = h_tab_meta[(size_t)g];
        for (int p : by_e[(size_t)e]) {
            const int tok = p / TOPK;
            if (read_cpu.zf_gen[(size_t)tok] != gen) {
                read_cpu.zf_gen[(size_t)tok] = gen;
#if defined(STRATA_USE_HIP)
                if (flow_read.on && !flow_read.row(tok, ev_ids)) {
                    flow_read.on = false;
                    CK(cudaMemcpy(read_cpu.h_lat, d_latent, (size_t)T * LAT * 2, cudaMemcpyDeviceToHost));
                }
#endif
                const uint16_t* src = read_cpu.h_lat + (size_t)tok * LAT;
                float* dst = read_cpu.h_zf.data() + (size_t)tok * LAT;
                for (int j = 0; j < LAT; ++j) dst[j] = bf2f_host(src[j]);
            }
            const size_t idx = read_cpu.jobs.size();
            ncx::NcxCpuExpertJob j;
            j.slab = slab;
            j.w2_ptr = nullptr;
            j.w2off = meta.w2off;
            j.c1 = meta.c1;
            j.c2 = meta.c2;
            j.flags = meta.flags;
            j.z = read_cpu.h_zf.data() + (size_t)tok * LAT;
            j.zh = nullptr;
            j.y = read_cpu.h_y + idx * LAT;
            read_cpu.jobs.push_back(j);
            read_cpu.h_p[idx] = p;
        }
        ++tier.cpu_expert_calls;
        ++tier.misses;
    }
    missing.resize(write_i);
}

void Engine::read_cpu_submit() {
    if (!read_cpu.jobs.empty()) read_cpu.pool->submit(read_cpu.jobs.data(), (int)read_cpu.jobs.size());
}

void Engine::read_cpu_finish() {
    if (read_cpu.jobs.empty()) return;
    read_cpu.pool->wait();
    ncx::launch_scatter_rows(read_cpu.d_y, read_cpu.d_p, (int)read_cpu.jobs.size(), xs.y, st);
    read_cpu.jobs.clear();
}
