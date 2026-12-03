// spec_oracle.cpp - the reference for 00-engine/kernels/sm61/gp10x_spec.asm: Miner Llama v5's own host functions for
// the probabilistic speculative step, copied verbatim (below the stubs) from the fork at the commit the v5 rig build
// was made from (2d839da1d, pascal-p106-v5): src/llama-sampler.cpp's partial sort, top-k, temperature and dist, and
// common/sampling.cpp's prob_of and common_sampler_sample_and_accept_n_rejection. The stubs stand in for the context:
// a row's candidates and sampled token come from the test record, the grammar is the record's mask (it sets the
// rejected candidates' logits to -inf, as the grammar sampler does), the screen-head stop is the record's flag.
// Build as Miner Llama's Release build is built: -O2/-O3, -DNDEBUG, baseline x86-64 (SSE2: no FMA contraction), and run
// with libm's SSE2 expf (GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA, or on a CPU without FMA).
//
// Records on stdin (little-endian), answers on stdout - the format spec_test.py and spec_harness.asm share:
//   1 (draft): u32 1, u32 n, i32 top_k, f32 temp, u32 seed, u32 skip, n x (i32 id, f32 logit)
//      -> i32 selected, u32 kept, kept x (i32 id, f32 logit, f32 p), u32 the generator's next output
//   2 (verify): u32 2, u32 n, u32 stop, u32 seed, u32 skip, u32 n_eog, n_eog x i32, n x i32 drafted,
//      (n + 1) x [u32 ncand, i32 id_tgt, u32 has_mask, u32 screen, ncand x (i32, f32, f32), mask bytes padded to 4],
//      n x [u32 nq, nq x (i32, f32, f32)]
//      -> u32 nout, nout x i32, u32 draws, u32 the generator's next output
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

typedef int32_t llama_token;
typedef struct llama_token_data { llama_token id; float logit; float p; } llama_token_data;
typedef struct llama_token_data_array { llama_token_data * data; size_t size; int64_t selected; bool sorted; } llama_token_data_array;
typedef std::vector<llama_token> llama_tokens;
#define GGML_ASSERT(x) do { if (!(x)) { fprintf(stderr, "GGML_ASSERT: %s\n", #x); abort(); } } while (0)

struct llama_sampler { void * ctx; };
struct llama_sampler_dist { std::mt19937 rng; };

// a std::mt19937 that counts its outputs (the verifier's draws take one each); the same min, max and values
struct counting_rng {
    typedef std::mt19937::result_type result_type;
    std::mt19937 g;
    uint64_t n = 0;
    static constexpr result_type min() { return std::mt19937::min(); }
    static constexpr result_type max() { return std::mt19937::max(); }
    result_type operator()() { n++; return g(); }
};

struct test_row { std::vector<llama_token_data> cand; llama_token id; bool has_mask; std::vector<uint8_t> mask; bool screen; };
static std::vector<test_row> g_rows;
static std::vector<llama_token> g_eog;
static bool g_stop;
static int g_cur;

struct llama_vocab {};
struct llama_model {};
struct llama_context {};
struct common_sampler {
    counting_rng rng;
    llama_sampler * grmr = nullptr;
    std::vector<llama_token_data> cur;
    llama_token_data_array cur_p;
};
static bool common_spec_reject_stop() { return g_stop; }
static const llama_model * llama_get_model(const llama_context *) { static llama_model m; return &m; }
static const llama_vocab * llama_model_get_vocab(const llama_model *) { static llama_vocab v; return &v; }
static llama_token common_sampler_sample(common_sampler * gsmpl, llama_context *, int idx, bool) {
    g_cur = idx;
    gsmpl->cur = g_rows[idx].cand;
    gsmpl->cur_p = { gsmpl->cur.data(), gsmpl->cur.size(), -1, false };
    return g_rows[idx].id;
}
static const llama_token_data_array * common_sampler_get_candidates(common_sampler * gsmpl, bool) { return &gsmpl->cur_p; }
static bool grammar_should_apply(common_sampler *) { return g_rows[g_cur].has_mask; }
static void llama_sampler_apply(llama_sampler *, llama_token_data_array * arr) {
    for (size_t k = 0; k < arr->size; k++) {
        if (g_rows[g_cur].mask[k]) {
            arr->data[k].logit = -INFINITY;
        }
    }
}
static void common_sampler_accept(common_sampler *, llama_token, bool) {}
static bool llama_vocab_is_eog(const llama_vocab *, llama_token id) { return std::find(g_eog.begin(), g_eog.end(), id) != g_eog.end(); }
static bool common_screen_head_grammar() { return true; }
static bool llama_get_screen_head(const llama_context *) { return true; }
static bool common_sampler_grammar_active(common_sampler *) { return g_rows[g_cur].screen; }
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first);

// ---- verbatim from src/llama-sampler.cpp
static void llama_token_data_array_partial_sort(const llama_token_data_array & cur, int npartial, std::vector<llama_token_data> & res) {
    static const auto comp = [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit;
    };

    constexpr int   nbuckets     = 128;
    constexpr float bucket_low   = -10.0f;
    constexpr float bucket_high  =  10.0f;
    constexpr float bucket_scale = nbuckets/(bucket_high - bucket_low);
    constexpr float bucket_inter = -bucket_low * bucket_scale;

    std::vector<int> bucket_idx;
    std::vector<int> histo(nbuckets, 0);

    std::vector<llama_token_data*> bucket_ptrs;

    bucket_idx.reserve(cur.size);

    for (int i = 0; i < (int)cur.size; ++i) {
        const float val = cur.data[i].logit;
        int ib = int(bucket_scale * val + bucket_inter); //nbuckets * (val - bucket_low) / (bucket_high - bucket_low);
        ib = std::max(0, std::min(nbuckets - 1, ib));
        bucket_idx.push_back(ib);
        ++histo[ib];
    }
    int nhave = 0;
    int ib = nbuckets - 1;
    for ( ; ib >= 0; --ib) {
        nhave += histo[ib];
        if (nhave >= npartial) {
            break;
        }
    }
    res.resize(nhave);
    auto * ptr = res.data();
    bucket_ptrs.reserve(nbuckets - ib);
    for (int j = nbuckets - 1; j >= ib; --j) {
        bucket_ptrs.push_back(ptr);
        ptr += histo[j];
    }
    for (int i = 0; i < (int)cur.size; ++i) {
        int j = bucket_idx[i];
        if (j >= ib) {
            *bucket_ptrs[nbuckets - 1 - j]++ = cur.data[i];
        }
    }

    ptr = res.data();
    int ndone = 0;
    for (int j = nbuckets - 1; j > ib; --j) {
        std::sort(ptr, ptr + histo[j], comp);
        ptr += histo[j];
        ndone += histo[j];
    }
    std::partial_sort(ptr, ptr + npartial - ndone, ptr + histo[ib], comp);
}

// ---- verbatim from src/llama-sampler.cpp
static void llama_token_data_array_partial_sort_inplace(llama_token_data_array * cur_p, int npartial) {
    static const auto comp = [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit;
    };

    if (npartial <= 128) {
        std::partial_sort(cur_p->data, cur_p->data + npartial, cur_p->data + cur_p->size, comp);

        cur_p->size = npartial;
        cur_p->sorted = true;

        return;
    }

    std::vector<llama_token_data> tmp;

    llama_token_data_array_partial_sort(*cur_p, npartial, tmp);

    std::copy(tmp.data(), tmp.data() + npartial, cur_p->data);

    cur_p->size = npartial;
    cur_p->sorted = true;
}

// ---- verbatim from src/llama-sampler.cpp
static void llama_sampler_temp_impl(llama_token_data_array * cur_p, float temp) {
    if (cur_p->size == 0) {
        return;
    }

    if (temp <= 0.0f) {
        // find the token with the highest logit and set the rest to -inf
        size_t max_i = 0;
        float  max_l = cur_p->data[0].logit;

        for (size_t i = 1; i < cur_p->size; ++i) {
            if (cur_p->data[i    ].logit > max_l) {
                cur_p->data[max_i].logit = -INFINITY;
                max_i = i;
                max_l = cur_p->data[i].logit;
            } else {
                cur_p->data[i].logit = -INFINITY;
            }
        }

        return;
    }

    for (size_t i = 0; i < cur_p->size; ++i) {
        cur_p->data[i].logit /= temp;
    }
}

// ---- verbatim from src/llama-sampler.cpp
static void llama_sampler_top_k_impl(llama_token_data_array * cur_p, int32_t k) {
    // if (k >= (int32_t)cur_p->size) {
    //     return;
    // }

    if (k <= 0) {
        return;
    }

    k = std::min(k, (int) cur_p->size);

    // Sort scores in descending order
    if (!cur_p->sorted) {
        llama_token_data_array_partial_sort_inplace(cur_p, k);
    }

    cur_p->size = k;
}

// ---- verbatim from src/llama-sampler.cpp
static void llama_sampler_dist_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * ctx = (llama_sampler_dist *) smpl->ctx;

    // edge cases
    if (cur_p->size == 0) {
        cur_p->selected = -1;
        return;
    }

    cur_p->selected = 0;

    std::uniform_real_distribution<double> dist(0.0f, 1.0f);

    if (cur_p->size == 1) {
        // keep the RNG state aligned with backend sampling, which draws once per output
        (void) dist(ctx->rng);
        cur_p->data[0].p = 1.0f;
        return;
    }

    // max logit for numerical stability
    float max_l = cur_p->data[0].logit;
    if (!cur_p->sorted) {
        for (size_t i = 1; i < cur_p->size; ++i) {
            max_l = std::max(max_l, cur_p->data[i].logit);
        }
    }

    // apply softmax to obtain the probabilities
    double sum_cum = 0.0f;
    for (size_t i = 0; i < cur_p->size; ++i) {
        float p = expf(cur_p->data[i].logit - max_l);
        cur_p->data[i].p = p;
        sum_cum += p;
    }

#if 1
    // sample from the obtained probabilities and normalize the probs in a single pass
    // this is ~3x faster on Mac with full gpt-oss vocab than the version below
    //
    const double rnd = dist(ctx->rng);

          double sum_run = 0.0f;
    const double sum_tgt = sum_cum*rnd;

    bool found = false;
    for (size_t i = 0; i < cur_p->size; ++i) {
        if (!found) {
            // accumulate probs until we reach the target sum
            sum_run += cur_p->data[i].p;
            if (sum_run >= sum_tgt) {
                cur_p->selected = i;
                found = true;
            }
        }

        // normalize probs
        cur_p->data[i].p /= sum_cum;
    }

    // fallback to the last token (don't think this can happen)
    assert(found);
    if (!found) {
        cur_p->selected = cur_p->size - 1;
    }
#else
    // for clarity, this is the same as above but does one pass for normalization and one extra pass for sampling
    for (size_t i = 0; i < cur_p->size; ++i) {
        cur_p->data[i].p /= sum_cum;
    }

    cur_p->selected = llama_sample_dist(cur_p, ctx->rng);
#endif
}

// ---- verbatim from common/sampling.cpp
static float prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

// ---- verbatim from common/sampling.cpp
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first) {
    GGML_ASSERT(idxs.size()    == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const bool stop = common_spec_reject_stop();

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    // draws come from the sampler's own stream, so they stay independent of what was drafted
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<llama_token_data> residual;

    std::vector<llama_token_data> cand; // candidate array masked by the grammar, if there is one

    size_t i = 0;
    for (; i < draft.size(); i++) {
        // leaves the target distribution in the candidate array
        const llama_token id_tgt = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
        const auto & q     = draft_q[i];

        const bool masked = !grammar_first && grammar_should_apply(gsmpl);
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
            llama_sampler_apply(gsmpl->grmr, &arr);
        }

        // a candidate the grammar rejects carries no probability, whatever the target thinks
        auto p_raw = [&](size_t k) {
            return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p;
        };

        // masking drops probability mass, so rescale what is left or the residual is over-weighted
        float p_sum = 0.0f;
        if (masked) {
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_sum += p_raw(k);
            }
        }

        const float p_norm = masked && p_sum > 0.0f ? 1.0f/p_sum : 1.0f;

        auto p_of = [&](size_t k) {
            return p_raw(k)*p_norm;
        };

        // q_x is never 0 for a token the draft produced, but guard the divide
        const float q_x = prob_of(q.data(), q.size(), draft[i]);

        float p_x = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            if (cur_p->data[k].id == draft[i]) {
                p_x = p_of(k);
                break;
            }
        }

        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);

            // as sample-and-match: no drafted token after an EOG, and the full head once the grammar can reject
            if (stop && llama_vocab_is_eog(vocab, draft[i]) && i + 1 < draft.size()) {
                break;
            }
            if (stop && common_screen_head_grammar() && llama_get_screen_head(ctx) && common_sampler_grammar_active(gsmpl)) {
                break;
            }

            continue;
        }

        // rejected: tokens outside q's support keep all of p
        residual.clear();
        float sum = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float r = p_of(k) - prob_of(q.data(), q.size(), cur_p->data[k].id);
            if (r > 0.0f) {
                residual.push_back({ cur_p->data[k].id, 0.0f, r });
                sum += r;
            }
        }

        llama_token id = id_tgt;
        if (sum > 0.0f) {
            float u = uni(gsmpl->rng) * sum;
            id = residual.back().id;
            for (const auto & e : residual) {
                u -= e.p;
                if (u <= 0.0f) {
                    id = e.id;
                    break;
                }
            }
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        break;
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

// ---- the test driver
static std::vector<uint8_t> in;
static size_t at = 0;
template <typename T> static T rd() { T v; memcpy(&v, in.data() + at, sizeof v); at += sizeof v; return v; }
template <typename T> static void wr(T v) { fwrite(&v, sizeof v, 1, stdout); }

int main() {
    uint8_t buf[1 << 16];
    size_t got;
    while ((got = fread(buf, 1, sizeof buf, stdin)) > 0) in.insert(in.end(), buf, buf + got);
    while (at < in.size()) {
        const uint32_t type = rd<uint32_t>();
        if (type == 1) {
            const uint32_t n = rd<uint32_t>();
            const int32_t k = rd<int32_t>();
            const float temp = rd<float>();
            const uint32_t seed = rd<uint32_t>(), skip = rd<uint32_t>();
            std::vector<llama_token_data> d(n);
            for (auto & e : d) { e.id = rd<int32_t>(); e.logit = rd<float>(); e.p = 0.0f; }
            llama_token_data_array cur_p = { d.data(), d.size(), -1, false };
            llama_sampler_dist ds;
            ds.rng.seed(seed);
            for (uint32_t s = 0; s < skip; s++) ds.rng();
            llama_sampler smpl = { &ds };
            llama_sampler_top_k_impl(&cur_p, k);
            llama_sampler_temp_impl(&cur_p, temp);
            llama_sampler_dist_apply(&smpl, &cur_p);
            wr<int32_t>((int32_t) cur_p.selected);
            wr<uint32_t>((uint32_t) cur_p.size);
            for (size_t i = 0; i < cur_p.size; i++) { wr(cur_p.data[i].id); wr(cur_p.data[i].logit); wr(cur_p.data[i].p); }
            wr<uint32_t>(ds.rng());
        } else if (type == 2) {
            const uint32_t n = rd<uint32_t>();
            g_stop = rd<uint32_t>() != 0;
            const uint32_t seed = rd<uint32_t>(), skip = rd<uint32_t>(), n_eog = rd<uint32_t>();
            g_eog.assign(n_eog, 0);
            for (auto & e : g_eog) e = rd<int32_t>();
            llama_tokens draft(n);
            for (auto & t : draft) t = rd<int32_t>();
            g_rows.assign(n + 1, {});
            for (auto & r : g_rows) {
                const uint32_t nc = rd<uint32_t>();
                r.id = rd<int32_t>();
                r.has_mask = rd<uint32_t>() != 0;
                r.screen = rd<uint32_t>() != 0;
                r.cand.resize(nc);
                for (auto & e : r.cand) { e.id = rd<int32_t>(); e.logit = rd<float>(); e.p = rd<float>(); }
                if (r.has_mask) {
                    r.mask.assign(in.data() + at, in.data() + at + nc);
                    at += (nc + 3) & ~3u;
                }
            }
            std::vector<std::vector<llama_token_data>> q(n);
            for (auto & v : q) {
                const uint32_t nq = rd<uint32_t>();
                v.resize(nq);
                for (auto & e : v) { e.id = rd<int32_t>(); e.logit = rd<float>(); e.p = rd<float>(); }
            }
            common_sampler gs;
            gs.rng.g.seed(seed);
            for (uint32_t s = 0; s < skip; s++) gs.rng.g();
            gs.rng.n = 0;
            std::vector<int> idxs(n + 1);
            std::iota(idxs.begin(), idxs.end(), 0);
            llama_context ctx;
            const auto res = common_sampler_sample_and_accept_n_rejection(&gs, &ctx, idxs, draft, q, false);
            wr<uint32_t>((uint32_t) res.size());
            for (auto t : res) wr<int32_t>(t);
            wr<uint32_t>((uint32_t) gs.rng.n);
            wr<uint32_t>(gs.rng.g());
        } else {
            fprintf(stderr, "bad record type %u\n", type);
            return 2;
        }
    }
    return 0;
}
