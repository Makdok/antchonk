// ncx_r3_iq.inc - Engine side of ncx_r3_iq.cuh: the routed experts of the GGUF IQ* files in long reads, on RDNA3. Included by ncx_main.cu on HIP before prefill_super().
//
// Super-batches: pp_begin() cuts the 512 experts of every MoE layer into sub-groups: the residents, then the staging groups of the layer. For each layer prefill_super() counts the pairs of each
// expert in the whole super-batch, then takes the sub-groups one after the other, each with all the rows that ask for its experts. The mixer of the layer runs between two of them.
// Reads of one chunk, where the processor shares the missing experts: r3iq_group(), for each group of pool_group().
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

// NCX_R3_IQ_ROWS: from how many rows on a forward() takes these kernels
static int r3iq_from() {
    static const int from = std::getenv("NCX_R3_IQ_ROWS") ? std::atoi(std::getenv("NCX_R3_IQ_ROWS")) : 300;
    return from;
}

// For alloc_row_scratch(), before pp_begin() sizes what a read of n_tokens borrows in chunks of T rows. What it does not borrow keeps experts on the card.
void Engine::r3iq_size(int n_tokens, int T) {
    r3iq.alone = n_tokens >= r3iq_from() && pack.is_gguf && !peer && ncx::r3q_on();
    for (size_t g = 0; r3iq.alone && g < h_tab_meta.size(); g += NEXP) r3iq.alone = ncx::r3q_known(h_tab_meta[g].c1) && ncx::r3q_known(h_tab_meta[g].c2);
    r3iq.room = ((size_t)T * TOPK / 2 + 127) & ~(size_t)127;  // lots of half a chunk: as fast as whole ones
}

// Bytes of the tables below in the borrowed arena, 0 when the path is off
size_t Engine::r3iq_bytes(int super_T) const {
    if (!pack.is_gguf || !ncx::r3q_on() || (super_T < r3iq_min() && !r3iq.alone)) return 0;
    const size_t np = (size_t)super_T * TOPK;
    return pack.moe_ids.size() * (size_t)NEXP * sizeof(ncx::ExpDesc) + 2 * np * sizeof(int32_t) + (size_t)ncx::r3q_items((int)np) * sizeof(int4) + 4 * 256;
}

// resident: the table of pp_begin(), base == nullptr for the experts that the staging groups bring
void Engine::r3iq_begin(int super_T, const std::vector<ncx::ExpDesc>& resident) {
    r3iq.on = r3iq_bytes(super_T) > 0;
    if (!r3iq.on) return;

    const size_t n_moe = pack.moe_ids.size(), np = (size_t)super_T * TOPK, n_items = (size_t)ncx::r3q_items((int)np);
    std::vector<ncx::ExpDesc> list(n_moe * NEXP);
    r3iq.who.assign(n_moe * NEXP, 0);
    r3iq.subs.assign(n_moe, {});
    for (size_t m = 0; m < n_moe; ++m) {
        std::vector<ncx::R3qSub>& subs = r3iq.subs[m];
        int at = 0;
        auto add = [&](int e, const ncx::ExpDesc& d) {
            list[m * NEXP + (size_t)at] = d;
            r3iq.who[m * NEXP + (size_t)at++] = (int16_t)e;
        };
        for (int e = 0; e < NEXP; ++e)
            if (const ncx::ExpDesc& d = resident[m * NEXP + (size_t)e]; d.base != nullptr) add(e, d);
        if (at > 0) subs.push_back({0, at, -1});
        for (int gi = pp_layer_g0[m]; gi < pp_layer_g0[m] + pp_layer_gn[m]; ++gi) {
            const PPStgGroup& grp = pp_stg_groups[(size_t)gi];
            subs.push_back({at, (int)grp.gs.size(), gi});
            for (size_t j = 0; j < grp.gs.size(); ++j) {
                ncx::ExpDesc d = h_tab_meta[(size_t)grp.gs[j]];
                d.base = tier.d_pool + tier.slot_off[(size_t)grp.slots[j]];
                add(grp.gs[j] % NEXP, d);
            }
        }
        if (at != NEXP) { std::fprintf(stderr, "[ncx] read: %d experts of %d planned in MoE layer %zu\n", at, NEXP, m); std::exit(9); }
    }
    r3iq.list = dalloc<ncx::ExpDesc>(n_moe * NEXP);
    r3iq.order = dalloc<int32_t>(np);
    r3iq.rank = dalloc<int32_t>(np);
    r3iq.items = dalloc<int4>(n_items);
    CK(cudaMemcpy(r3iq.list, list.data(), list.size() * sizeof(list[0]), cudaMemcpyHostToDevice));
    if (np > r3iq.h_pairs) {
        if (r3iq.h_plan) CK(cudaFreeHost(r3iq.h_plan));
        void* d = nullptr;
        CK(cudaHostAlloc((void**)&r3iq.h_plan, 8 * NEXP * sizeof(int32_t) + n_items * sizeof(int4), cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&d, r3iq.h_plan, 0));
        r3iq.d_plan = static_cast<int32_t*>(d);
        r3iq.h_pairs = np;
    }
    if (!r3iq.counted) CK(cudaEventCreateWithFlags(&r3iq.counted, cudaEventDisableTiming));
}

// Does a layer of prefill_super() take these kernels? One format per matrix and per layer in these files
bool Engine::r3iq_takes(int m) const {
    const ncx::ExpDesc& dm = h_tab_meta[(size_t)m * NEXP];
    return r3iq.on && ncx::r3q_known(dm.c1) && ncx::r3q_known(dm.c2);
}
// As soon as the router has chosen the experts of the whole super-batch: the host needs their pairs in r3iq_layer(), and the card has something else to do until it has read them
void Engine::r3iq_count(int m, int M_tot) {
    if (!r3iq_takes(m)) return;
    ncx::launch_r3q_count(d_lm_ids, M_tot * TOPK, r3iq.d_plan, st);
    CK(cudaEventRecord(r3iq.counted, st));
}
// Step B2 of prefill_super() for the MoE layer m, after r3iq_count(). false: nothing was launched, the caller takes the other kernels.
template <class Issue, class Mixer>
bool Engine::r3iq_layer(int m, int M_tot, bool mixer_late, const int& next_stg, Issue&& issue_stg, Mixer&& mixer_all) {
    if (!r3iq_takes(m)) return false;
    const ncx::ExpDesc& dm = h_tab_meta[(size_t)m * NEXP];
    const ncx::ExpDesc* const list = r3iq.list + (size_t)m * NEXP;
    const std::vector<ncx::R3qSub>& subs = r3iq.subs[(size_t)m];
    const int g0 = pp_layer_g0[(size_t)m], gn = pp_layer_gn[(size_t)m];
    CK(cudaEventSynchronize(r3iq.counted));
    const int n_items = ncx::r3q_plan(r3iq.h_plan, r3iq.who.data() + (size_t)m * NEXP, subs, (int)r3iq_room(), r3iq.h_plan + 4 * NEXP, r3iq.lots);
    ncx::launch_r3q_order(d_lm_ids, M_tot * TOPK, r3iq.d_plan + 4 * NEXP, n_items, r3iq.order, r3iq.rank, r3iq.items, st);
    size_t lot = 0;
    for (int s = 0, n_subs = (int)subs.size(); s < n_subs; ++s) {
        const int stg = subs[(size_t)s].stg, half = stg >= 0 ? pp_stg_groups[(size_t)stg].half : 0;
        if (stg >= 0) {
            while (next_stg <= stg) issue_stg();
            CK(cudaStreamWaitEvent(st, ev_cp[half], 0));
        }
        for (; lot < r3iq.lots.size() && r3iq.lots[lot].sub == s; ++lot) {
            const ncx::R3qLot& x = r3iq.lots[lot];
            ncx::launch_r3q_pairs(list, dm.c1, dm.c2, r3iq.items, x.range, r3iq.order, d_lm_latent, CLAMP, reinterpret_cast<bf16*>(xs.aq), xs.y, false, st);
            ncx::launch_r3q_combine(r3iq.rank, x, xs.y, d_lm_wts, M_tot, lot == 0, d_lm_zacc, st);
        }
        if (stg >= 0) {
            CK(cudaEventRecord(ev_comp[half], st));
            issue_stg();
        }
        if (next_stg == 0 && (s + 1 == n_subs || subs[(size_t)s + 1].stg >= 0)) { issue_stg(); issue_stg(); }  // first layer of the super-batch, once its residents are launched
        if (mixer_late && stg == g0 + 1) mixer_all();
    }
    if (mixer_late && gn < 2) mixer_all();
    return true;
}

// Does a layer of forward() take these kernels? The others need launch_expert_prep().
bool Engine::r3iq_rows(int m, int T) const {
    if (!pp_on || (T < r3iq_from() && !r3iq.alone) || !pack.is_gguf || peer || !ncx::r3q_on()) return false;
    const ncx::ExpDesc& dm = h_tab_meta[(size_t)m * NEXP];
    return ncx::r3q_known(dm.c1) && ncx::r3q_known(dm.c2);
}

// A group of experts of such a layer, for the T rows of the read: their results at the place of their pairs in xs.y, where the processor leaves its own. by_e: the pairs of each expert.
// send(table, ints, n): to d_tab and d_pairs. taken: recorded when the experts may leave the card.
template <class Send>
void Engine::r3iq_group(const std::vector<int>& experts, const std::vector<std::vector<int>>& by_e, int base_g, cudaEvent_t taken, Send&& send) {
    auto& q = r3iq.part;
    const ncx::ExpDesc& dm = h_tab_meta[(size_t)base_g];
    q.list.assign(NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
    q.counts.assign(4 * NEXP, 0);  // all in the first quarter: each result goes to the place of its pair, their order does not count
    q.who.assign(experts.begin(), experts.end());
    q.subs.assign(1, {0, (int)experts.size(), -1});
    int np = 0;
    for (size_t i = 0; i < experts.size(); ++i) {
        const int e = experts[i], g = base_g + e;
        q.list[i] = h_tab_meta[(size_t)g];
        q.list[i].base = tier.d_pool + tier.slot_off[(size_t)tier.res[(size_t)g]];
        np += q.counts[(size_t)e] = (int32_t)by_e[(size_t)e].size();
    }
    q.plan.resize(4 * (size_t)NEXP + 4 * (size_t)ncx::r3q_items(np));
    const int n_items = ncx::r3q_plan(q.counts.data(), q.who.data(), q.subs, (int)r3iq_room(), q.plan.data(), q.lots);
    const size_t at = ((size_t)np + 3) & ~(size_t)3;  // the pairs by expert, then the items
    q.ints.resize(at + 4 * (size_t)n_items);
    for (int e : experts) std::copy(by_e[(size_t)e].begin(), by_e[(size_t)e].end(), q.ints.begin() + q.plan[(size_t)e]);
    std::memcpy(q.ints.data() + at, q.plan.data() + 4 * NEXP, (size_t)n_items * sizeof(int4));
    send(q.list.data(), q.ints.data(), (int)q.ints.size());
    if (stamp_on) pmark("table");
    for (const ncx::R3qLot& x : q.lots)
        ncx::launch_r3q_pairs(d_tab, dm.c1, dm.c2, reinterpret_cast<const int4*>(d_pairs + at), x.range, d_pairs, d_latent, CLAMP, reinterpret_cast<bf16*>(xs.aq), xs.y, true, st);
    if (taken) CK(cudaEventRecord(taken, st));
    if (stamp_on) pmark("x_pairs");
}
