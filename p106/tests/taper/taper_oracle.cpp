// taper_oracle.cpp - Miner Llama's micro-batch taper (src/llama-batch.cpp: llama_ubatch_taper_floor and
// llama_ubatch_taper_plan; src/llama-batch.h: the struct's fields and enabled()), copied as they are from pascal-p106-v5
// (MIT), the reference for 00-engine/kernels/sm61/gp10x_taper.asm. Reads records (the 8 u32 rules, n_tokens, n_ubatch,
// head/tail bits, the number of cuts, the cuts) and writes per record the number of ends, then the ends (u32).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

struct llama_ubatch_taper {
    uint32_t head_n  = 0; // the first head_n tokens of a call that starts with nothing in flight,
    uint32_t head_s  = 0; //     in micro-batches of head_s tokens (the remainder first)
    uint32_t tail_n  = 0; // the last tail_n tokens of a call that the caller waits for,
    uint32_t tail_s  = 0; //     in micro-batches of tail_s tokens (the remainder last)
    uint32_t short_n = 0; // a call that is both and holds short_n tokens or fewer: all of it
    uint32_t short_s = 0; //     in micro-batches of short_s tokens (the remainder last)
    uint32_t min_s   = 9; // no planned micro-batch below min_s tokens (1-8 tokens take the matrix-vector products)
    bool     cuts    = false; // C905: plan each segment between the call's micro-batch cuts (llama_set_ubatch_cuts,
                              //     the in-call checkpoints) on its own, so min_s holds in every segment

    bool enabled() const {
        return (head_n > 0 && head_s > 0) || (tail_n > 0 && tail_s > 0) || (short_n > 0 && short_s > 0);
    }

};

// no micro-batch below min_s tokens among the sizes sz (a whole call, or one segment of it between two cuts): a short
// one (a remainder, a short region) joins its neighbour (the previous one, the next for the first), and a pair above
// n_ubatch is halved. Batches of 1-8 tokens take the matrix-vector products (the CPU's one-column path, MMVQ on CUDA),
// which round differently from the matrix-matrix kernels that a prompt's micro-batches run, and cost more per token
static void llama_ubatch_taper_floor(std::vector<uint32_t> & sz, uint32_t min_s, uint32_t n_ubatch) {
    // each step removes a short piece or halves a pair into two that are not short
    const size_t n_steps = 2*sz.size() + 2;
    for (size_t it = 0; it < n_steps; ++it) {
        size_t i = 0;
        while (i < sz.size() && sz[i] >= min_s) {
            ++i;
        }
        if (i == sz.size() || sz.size() < 2) {
            break;
        }
        const size_t a = i > 0 ? i - 1 : 0;
        const size_t b = a + 1;
        const uint32_t t = sz[a] + sz[b];
        if (t <= n_ubatch) {
            sz[a] = t;
            sz.erase(sz.begin() + b);
        } else {
            sz[a] = t - t/2;
            sz[b] = t/2;
        }
    }
}

std::vector<uint32_t> llama_ubatch_taper_plan(
        const llama_ubatch_taper & taper, uint32_t n_tokens, uint32_t n_ubatch, bool head, bool tail,
        const std::vector<uint32_t> & cuts) {
    std::vector<uint32_t> ends;
    if (!taper.enabled() || n_tokens == 0 || n_ubatch == 0) {
        return ends;
    }

    const bool is_short = head && tail && taper.short_n > 0 && taper.short_s > 0 && n_tokens <= taper.short_n;
    const uint32_t n_head = !is_short && head && taper.head_n > 0 && taper.head_s > 0 ? std::min(taper.head_n, n_tokens) : 0;
    const uint32_t n_tail = !is_short && tail && taper.tail_n > 0 && taper.tail_s > 0 ? std::min(taper.tail_n, n_tokens - n_head) : 0;
    if (!is_short && n_head == 0 && n_tail == 0) {
        // no rule touches this call: the plain split
        return ends;
    }

    // micro-batches of min_s tokens or more (where n_ubatch leaves room for two of them)
    const bool     use_min = taper.min_s > 1 && n_ubatch >= 2*taper.min_s && n_tokens >= taper.min_s;
    const uint32_t s_lo    = use_min ? taper.min_s : 1;

    // [b, e) in micro-batches of s tokens (min_s to n_ubatch), the remainder of (e - b) / s as the first or the last one
    auto add = [&](uint32_t b, uint32_t e, uint32_t s, bool remainder_first) {
        if (e <= b) {
            return;
        }
        s = std::max(s_lo, std::min(s, n_ubatch));
        const uint32_t r = (e - b) % s;
        uint32_t pos = b;
        if (remainder_first && r > 0) {
            pos += r;
            ends.push_back(pos);
        }
        while (e - pos >= s) {
            pos += s;
            ends.push_back(pos);
        }
        if (pos < e) {
            ends.push_back(e);
        }
    };

    // the rules' parts of the call that lie in [sb, se): the head's tokens in head_s (the remainder first), the body in
    // n_ubatch, the tail's in tail_s; a short call's in short_s (the remainder last)
    auto lay_out = [&](uint32_t sb, uint32_t se) {
        if (is_short) {
            add(sb, se, taper.short_s, false);
        } else {
            add(sb,                              std::min(se, n_head),            taper.head_s, true);
            add(std::max(sb, n_head),            std::min(se, n_tokens - n_tail), n_ubatch,     false);
            add(std::max(sb, n_tokens - n_tail), se,                              taper.tail_s, false);
        }
    };

    // C905 (cuts=1): the call's cuts inside it, each once; the splits stop at every cut, so each segment between two
    // cuts is planned on its own
    std::vector<uint32_t> seg_cuts;
    if (taper.cuts) {
        for (const uint32_t c : cuts) {
            if (c > 0 && c < n_tokens) {
                seg_cuts.push_back(c);
            }
        }
        std::sort(seg_cuts.begin(), seg_cuts.end());
        seg_cuts.erase(std::unique(seg_cuts.begin(), seg_cuts.end()), seg_cuts.end());
    }

    if (seg_cuts.empty()) {
        // the plan of the whole call (the cuts, if any, split its micro-batches where they fall)
        lay_out(0, n_tokens);

        if (use_min) {
            std::vector<uint32_t> sz;
            uint32_t prev = 0;
            for (const uint32_t e : ends) {
                sz.push_back(e - prev);
                prev = e;
            }
            llama_ubatch_taper_floor(sz, taper.min_s, n_ubatch);
            ends.clear();
            uint32_t pos = 0;
            for (const uint32_t s : sz) {
                pos += s;
                ends.push_back(pos);
            }
        }

        // the split without a plan: n_ubatch tokens at a time, the remainder last
        bool stock = true;
        for (size_t i = 0; i < ends.size() && stock; ++i) {
            stock = ends[i] == std::min<uint64_t>(n_tokens, (uint64_t) (i + 1)*n_ubatch);
        }
        if (stock) {
            ends.clear();
        }

        return ends;
    }

    // C905: every segment between the cuts laid out on its own, then no piece under min_s inside it; a segment shorter
    // than min_s (the cut makes it) is one piece. A cut is always an end, so no piece crosses one, and no piece of a
    // segment of min_s tokens or more is left under min_s by a cut that a plan of the whole call does not see
    const bool use_min_seg = taper.min_s > 1 && n_ubatch >= 2*taper.min_s;
    std::vector<uint32_t> plain; // the split without a plan: per segment n_ubatch tokens at a time, the remainder last
    uint32_t sb = 0;
    for (size_t k = 0; k <= seg_cuts.size(); ++k) {
        const uint32_t se = k < seg_cuts.size() ? seg_cuts[k] : n_tokens;
        const size_t first = ends.size();
        lay_out(sb, se);
        if (use_min_seg && se - sb >= taper.min_s) {
            std::vector<uint32_t> sz;
            uint32_t prev = sb;
            for (size_t i = first; i < ends.size(); ++i) {
                sz.push_back(ends[i] - prev);
                prev = ends[i];
            }
            llama_ubatch_taper_floor(sz, taper.min_s, n_ubatch);
            ends.resize(first);
            uint32_t pos = sb;
            for (const uint32_t s : sz) {
                pos += s;
                ends.push_back(pos);
            }
        } else if (use_min_seg) {
            ends.resize(first);
            ends.push_back(se);
        }
        for (uint32_t pos = sb; pos < se; ) {
            pos = std::min(se, pos + n_ubatch);
            plain.push_back(pos);
        }
        sb = se;
    }
    if (ends == plain) {
        ends.clear();
    }

    return ends;
}

int main() {
    uint32_t r[12];
    while (fread(r, 4, 12, stdin) == 12) {
        llama_ubatch_taper t;
        t.head_n = r[0]; t.head_s = r[1]; t.tail_n = r[2]; t.tail_s = r[3]; t.short_n = r[4]; t.short_s = r[5];
        t.min_s = r[6]; t.cuts = r[7] != 0;
        std::vector<uint32_t> cuts(r[11]);
        if (r[11] && fread(cuts.data(), 4, r[11], stdin) != r[11]) return 2;
        auto ends = llama_ubatch_taper_plan(t, r[8], r[9], r[10] & 1, (r[10] >> 1) & 1, cuts);
        uint32_t n = (uint32_t) ends.size();
        fwrite(&n, 4, 1, stdout);
        if (n) fwrite(ends.data(), 4, n, stdout);
    }
    return 0;
}
