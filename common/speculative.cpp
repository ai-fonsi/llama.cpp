#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "llama.h"
#include "../src/llama-ext.h" // staging API: llama_set_embeddings_pre_norm / llama_get_embeddings_pre_norm_ith (used by MTP)
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <iomanip>
#include <map>
#include <cinttypes>

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",                  COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",          COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",          COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",             COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-gemma4-assist",   COMMON_SPECULATIVE_TYPE_DRAFT_GEMMA4_ASSIST},
    {"ngram-simple",          COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",           COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",         COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",             COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",           COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

static bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const bool vocab_type_tgt = llama_vocab_type(vocab_tgt);
    LOG_DBG("%s: vocab_type tgt: %d\n", __func__, vocab_type_tgt);

    const bool vocab_type_dft = llama_vocab_type(vocab_dft);
    LOG_DBG("%s: vocab_type dft: %d\n", __func__, vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        LOG_WRN("%s: draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", __func__, vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        LOG_WRN("%s: draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                __func__,
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        LOG_WRN("%s: draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                __func__,
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            LOG_DBG("%s: draft model vocab must closely match target model to use speculation but ", __func__);
            LOG_DBG("target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                LOG_DBG("%s: draft model vocab must match target model to use speculation but ", __func__);
                LOG_DBG("token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq) : type(type), n_seq(n_seq) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const llama_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted) = 0;

    // true if this implementation requires the target context to extract post-norm embeddings
    virtual bool need_embd() const = 0;

    // true if this implementation requires the target context to extract pre-norm embeddings
    virtual bool need_embd_pre_norm() const { return false; }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        batch = llama_batch_init(llama_n_batch(ctx_dft), 0, 1);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers = {
                COMMON_SAMPLER_TYPE_TOP_K,
            };

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        LOG_DBG("%s: vocab_cmpt = %d\n", __func__, vocab_cmpt);

        if (!vocab_cmpt) {
            LOG_ERR("%s: the target and draft vocabs are not compatible\n", __func__);

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            LOG_ERR("%s: n_seq mismatch: %d != %d\n", __func__, n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    ~common_speculative_impl_draft_simple() override {
        llama_batch_free(batch);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const llama_batch & batch) override {
        auto * ctx_dft = params.ctx_dft;

        const int ret = llama_decode(ctx_dft, batch);

        if (ret != 0) {
            LOG_ERR("%s: failed to decode draft batch, ret = %d\n", __func__, ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            common_batch_add(batch, dp.id_last, dp.n_past, { seq_id }, true);
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            LOG_WRN("%s: llama_decode returned %d\n", __func__, ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                LOG_WRN("%s: llama_decode[%d] returned %d\n", __func__, i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    //common_params_speculative_eagle3 params;

    common_speculative_impl_draft_eagle3(const common_params_speculative & /*params*/, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq) {}

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & /*dparams*/) override {
        // TODO: implement
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_state_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    int32_t n_embd = 0;

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    // Per-seq draft length from the last draft() call, used in accept() to
    // roll back ctx_dft's recurrent state past the AR draft's redundant
    // pre-advancement before process() mirrored the verify batch.
    std::vector<uint16_t> last_n_drafted;

    common_speculative_state_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd(llama_get_model(ctx_dft));

        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; MTP needs both.
        // TODO: fix, how to call without malloc
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_b);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 1; // TODO: re-enable top_k == 10 and utilize `p_min` spec param
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        llama_set_embeddings_pre_norm(ctx_tgt, true, /*masked*/ false);
        llama_set_embeddings_pre_norm(ctx_dft, true, /*masked*/ true);

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        last_n_drafted.assign(n_seq, 0);
    }

    ~common_speculative_state_draft_mtp() override {
        if (batch.token != nullptr) {
            free(batch.token);
            batch.token = nullptr;
        }
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d — "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / logits=1 on every prompt position?). "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const llama_batch & batch_in) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        // TODO: how to make it work with vision tokens?
        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // remember the frist and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                GGML_ASSERT(batch_in.n_seq_id[k] == 1);

                if (batch_in.seq_id[k][0] == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        common_batch_clear(batch);

        for (int k = 0; k < n_tokens; ++k) {
            common_batch_add(batch, batch_in.token[k], batch_in.pos[k], { batch_in.seq_id[k][0] }, 0);
        }

        // shift the tgt embeddings to the right by one position
        // assumes that the tokens in the batch are sequential for each sequence
        // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
        //                                                       ^--- this is a problem
        // TODO:this is generally true, but would be nice to assert it
        {
            const float * h_tgt = llama_get_embeddings_pre_norm(ctx_tgt);
            std::memcpy(batch.embd + (size_t) 1 * n_embd, h_tgt, row_bytes * (n_tokens-1));

            //{
            //    // string with seq_ids in the batch
            //    std::stringstream ss;
            //    for (int i = 0; i < n_tokens; ++i) {
            //        ss << batch_in.seq_id[i][0] << ",";
            //    }
            //    LOG_WRN("%s: batch_in.seq_id = %s\n", __func__, ss.str().c_str());
            //}
        }

        // fill the pending embeddings from a previous run
        auto set_h = [&](int idx, const float * h_row) {
            std::memcpy(batch.embd + (size_t) idx * n_embd, h_row, row_bytes);
        };

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }

            set_h(i_batch_beg[seq_id], pending_h[seq_id].data());
        }

        const int32_t rc = llama_decode(ctx_dft, batch);
        if (rc != 0) {
            LOG_ERR("%s: llama_decode(ctx_dft) failed rc=%d (pos=%d)\n", __func__, (int) rc, (int) batch_in.pos[0]);
            return false;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            verify_h_rows[seq_id] = n_rows;
            verify_h[seq_id].resize((size_t) n_rows * n_embd);

            for (int32_t i = 0; i < n_rows; ++i) {
                const float * h = llama_get_embeddings_pre_norm_ith(ctx_tgt, i_batch_beg[seq_id] + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (n_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        const float * h_row = nullptr;
        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            common_batch_add(batch, dp.id_last, dp.n_past, { seq_id }, true);

            h_row = pending_h[seq_id].data();
            std::memcpy(batch.embd + n_embd*(batch.n_tokens - 1), h_row, row_bytes);
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            LOG_WRN("%s: llama_decode returned %d\n", __func__, ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                h_row = llama_get_embeddings_pre_norm_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
                std::memcpy(batch.embd + n_embd*(batch.n_tokens - 1), h_row, row_bytes);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                LOG_WRN("%s: llama_decode[%d] returned %d\n", __func__, i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }

            last_n_drafted[seq_id] = (uint16_t) dp.result->size();
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool need_embd() const override {
        return false;
    }

    bool need_embd_pre_norm() const override {
        return true;
    }
};

// ---------------------------------------------------------------------------
// Gemma 4 Assistant speculative state
//
// Drafts tokens for a Gemma 4 backbone using a small, separate "Gemma 4
// Assistant" model (LLM_ARCH_GEMMA4_ASSISTANT). Unlike Qwen-style in-model
// MTP, the assistant is loaded from a separate GGUF file and has NO KV
// cache of its own - every layer reuses the backbone's K/V via named graph
// inputs (asst_kv_K_swa, asst_kv_V_swa, asst_kv_K_full, asst_kv_V_full).
//
// Per HF "SinglePositionMultiTokenCandidateGenerator" semantics:
//   - All chained drafter forwards share one RoPE input position (the
//     "anchor" - the last accepted token's position).
//   - Each chain step takes the previous step's h_pre_norm as the new
//     h_seed, paired with the embedding of the previously-predicted token.
//
// Integration outline:
//   process() : after the target decodes its batch, capture h_post_norm
//               rows and the token IDs per sequence into verify_h/verify_t.
//               No drafter llama_decode here (drafter has no own cache).
//   accept()  : roll pending_h/pending_t to the row at the accepted index.
//   draft()   : for each drafting seq, read the backbone's last K/V
//               cache views, run a warmup drafter step (bridges h from
//               anchor to anchor+1) + n_max real drafter steps that chain
//               h_pre_norm forward; sample one token per step.
//
struct common_speculative_state_draft_gemma4_assist : public common_speculative_impl {
    common_params_speculative_draft params;

    // n_embd of the backbone (== drafter's "backbone_hidden_size").
    int32_t n_embd_bb = 0;
    // Drafter's K/V input page count (assistant's n_ctx). Backbone's K/V
    // cache view we upload may have fewer valid positions; the mask blanks
    // the rest in the assistant's softmax.
    int32_t kv_seq_len = 0;
    // Length of the windowed K/V buffer the sliding-attention layers attend
    // over (matches the assistant's `asst_kv_K_swa` third dim == the backbone's
    // SWA sub-cache size). Much smaller than kv_seq_len for long contexts.
    int32_t swa_seq_len = 0;

    // Sampler per drafting sequence (greedy top_k=1 for lossless verify).
    std::vector<common_sampler_ptr> smpls;

    // Per-seq carryover (state at "last accepted position" feeding next draft()).
    std::vector<std::vector<float>> pending_h;     // [n_seq][n_embd_bb]
    std::vector<llama_token>         pending_t;    // [n_seq]
    // Verify-batch snapshot, used by accept() to roll back pending_h/t to
    // the accepted row. Rows are stored in batch-position order.
    std::vector<std::vector<float>>        verify_h; // [n_seq][n_rows * n_embd_bb]
    std::vector<std::vector<llama_token>>  verify_t; // [n_seq][n_rows]

    // Drafter's persistent F16 staging for K/V views (sized on first use).
    std::vector<uint8_t> bufK_swa, bufV_swa, bufK_full, bufV_full;
    // Persistent scratch for tok_embd row reads — every chained drafter step
    // reads one row, so allocating per-call costs a malloc + free per step.
    mutable std::vector<uint8_t> tok_embd_raw_buf;
    // Read-once backbone integration tensors (stable across reused graph builds).
    ggml_tensor * bb_h_post_norm = nullptr;
    ggml_tensor * bb_K_swa = nullptr, * bb_V_swa = nullptr;
    ggml_tensor * bb_K_full = nullptr, * bb_V_full = nullptr;
    ggml_tensor * bb_tok_embd = nullptr;
    // Drafter integration tensors.
    ggml_tensor * dr_kq_mask     = nullptr;
    ggml_tensor * dr_kq_mask_swa = nullptr; // windowed mask for the sliding layers
    int32_t       dr_n_swa       = 0;       // assistant sliding-window size

    common_speculative_state_draft_gemma4_assist(const common_params_speculative & p, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_GEMMA4_ASSIST, n_seq)
        , params(p.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "gemma4-assist requires ctx_tgt and ctx_dft");

        n_embd_bb = llama_model_n_embd(llama_get_model(ctx_tgt));

        // Arch compat: target=gemma4, draft=gemma4-assistant. The named
        // integration tensors (backbone_h_post_norm, asst_kv_*, etc.) are
        // only emitted by these two arches.
        char arch_t[64] = {}, arch_d[64] = {};
        llama_model_meta_val_str(llama_get_model(ctx_tgt), "general.architecture", arch_t, sizeof(arch_t));
        llama_model_meta_val_str(llama_get_model(ctx_dft), "general.architecture", arch_d, sizeof(arch_d));
        if (std::string(arch_t) != "gemma4" || std::string(arch_d) != "gemma4-assistant") {
            throw std::runtime_error(
                std::string("gemma4-assist: arch mismatch (target=") + arch_t +
                ", draft=" + arch_d + "); expected gemma4 + gemma4-assistant");
        }

        // Vocab compat: drafter must share tokenizer/vocab with backbone.
        const bool ok = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        if (!ok) {
            throw std::runtime_error("gemma4-assist: drafter and backbone vocabs are not compatible");
        }

        // Backbone token embedding table (rows read on the host per drafter step
        // to build asst_tok_embd_in inputs). Hot path but small per row.
        bb_tok_embd = llama_model_get_tensor(llama_get_model(ctx_tgt), "token_embd.weight");
        GGML_ASSERT(bb_tok_embd && "backbone has no token_embd.weight");

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 1; // greedy: required for lossless verify
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        pending_h.assign(n_seq, std::vector<float>(n_embd_bb, 0.0f));
        pending_t.assign(n_seq, 0);
        verify_h.assign(n_seq, {});
        verify_t.assign(n_seq, {});
    }

    ~common_speculative_state_draft_gemma4_assist() override = default;

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop - per-seq state is initialised lazily in process().
    }

    // Look up backbone integration tensors after the first target decode.
    // Pointers are stable across reused graph builds, so do this once.
    void resolve_bb_tensors() {
        if (bb_h_post_norm) return;
        auto * ctx_tgt = params.ctx_tgt;
        bb_h_post_norm = llama_get_graph_tensor(ctx_tgt, "backbone_h_post_norm");
        bb_K_swa       = llama_get_graph_tensor(ctx_tgt, "backbone_last_K_swa");
        bb_V_swa       = llama_get_graph_tensor(ctx_tgt, "backbone_last_V_swa");
        bb_K_full      = llama_get_graph_tensor(ctx_tgt, "backbone_last_K_full");
        bb_V_full      = llama_get_graph_tensor(ctx_tgt, "backbone_last_V_full");
        GGML_ASSERT(bb_h_post_norm && bb_K_swa && bb_V_swa && bb_K_full && bb_V_full
                    && "backbone did not expose Gemma 4 MTP integration tensors");
    }
    void resolve_dr_tensors() {
        if (dr_kq_mask) return;
        auto * ctx_dft = params.ctx_dft;
        ggml_tensor * dr_K_swa_t  = llama_get_graph_tensor(ctx_dft, "asst_kv_K_swa");
        ggml_tensor * dr_K_full_t = llama_get_graph_tensor(ctx_dft, "asst_kv_K_full");
        dr_kq_mask                = llama_get_graph_tensor(ctx_dft, "asst_kq_mask");
        dr_kq_mask_swa            = llama_get_graph_tensor(ctx_dft, "asst_kq_mask_swa");
        GGML_ASSERT(dr_K_swa_t && dr_K_full_t && dr_kq_mask && dr_kq_mask_swa &&
                    "drafter did not expose assistant integration tensors");
        // Full layer spans the whole context; sliding layers attend over the
        // (much smaller) SWA window. Both lengths come straight from the graph.
        kv_seq_len  = (int32_t) dr_K_full_t->ne[2];
        swa_seq_len = (int32_t) dr_K_swa_t->ne[2];
        dr_n_swa    = llama_model_n_swa(llama_get_model(ctx_dft));
    }

    bool process(const llama_batch & batch_in) override {
        if (batch_in.n_tokens <= 0 || batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }
        resolve_bb_tensors();
        // h_post_norm and the backbone K/V capture nodes are populated by
        // the target's just-completed decode. On Metal, the host pointer is
        // not guaranteed to reflect the committed values until the GPU
        // command queue has drained. Sync once here so all subsequent
        // ggml_backend_tensor_get calls in this process() see fresh data.
        llama_synchronize(params.ctx_tgt);

        // Per-seq batch index of each "output" position (batch.logits[k]==1).
        // The backbone's h_post_norm only contains rows for output positions
        // (inp_out_ids selects them in the graph). For prefill the driver
        // typically asks for one output (last token); for verify it asks for
        // all positions.
        //
        // The batch may come from llama_batch_get_one() with null logits/seq_id
        // arrays - default to "last position only" output and seq_id=0.
        std::vector<std::vector<int32_t>> out_idx(n_seq); // batch indices, in row order

        for (int32_t k = 0; k < batch_in.n_tokens; ++k) {
            // Output selection: explicit logits[] if present, else assume only last position.
            if (batch_in.logits) {
                if (!batch_in.logits[k]) continue;
            } else {
                if (k != batch_in.n_tokens - 1) continue;
            }
            // Seq assignment: explicit seq_id[][] if present, else assume seq=0.
            llama_seq_id sid = 0;
            if (batch_in.seq_id && batch_in.n_seq_id) {
                if (batch_in.n_seq_id[k] != 1) continue; // skip multi-seq tokens
                sid = batch_in.seq_id[k][0];
            }
            if (sid < 0 || sid >= (llama_seq_id) n_seq) continue;
            out_idx[sid].push_back(k);
        }

        // Read full h_post_norm (shape [n_embd, n_outputs]). Dequantises if non-F32.
        const int64_t n_embd_t = bb_h_post_norm->ne[0];
        const int64_t n_rows_t = bb_h_post_norm->ne[1];
        std::vector<float> h_all((size_t) n_embd_t * n_rows_t);
        {
            const size_t bytes = ggml_nbytes(bb_h_post_norm);
            std::vector<uint8_t> raw(bytes);
            ggml_backend_tensor_get(bb_h_post_norm, raw.data(), 0, bytes);
            const ggml_type t = bb_h_post_norm->type;
            const size_t n_elem = (size_t) n_embd_t * n_rows_t;
            switch (t) {
                case GGML_TYPE_F32:
                    std::memcpy(h_all.data(), raw.data(), bytes);
                    break;
                case GGML_TYPE_F16: {
                    const uint16_t * src = (const uint16_t *) raw.data();
                    for (size_t i = 0; i < n_elem; ++i) h_all[i] = ggml_fp16_to_fp32(src[i]);
                    break;
                }
                default: {
                    const auto * tr = ggml_get_type_traits(t);
                    GGML_ASSERT(tr && tr->to_float && "unsupported h_post_norm dtype");
                    tr->to_float(raw.data(), h_all.data(), n_elem);
                }
            }
        }

        // Order across seqs in out_idx must match the order rows appear in
        // h_all. Both are constructed by scanning the batch in order, so a
        // global running row counter assigns each seq's idx → row.
        std::vector<int32_t> row_for_idx(batch_in.n_tokens, -1);
        {
            int32_t row = 0;
            for (int32_t k = 0; k < batch_in.n_tokens; ++k) {
                if (batch_in.logits) {
                    if (!batch_in.logits[k]) continue;
                } else {
                    if (k != batch_in.n_tokens - 1) continue;
                }
                row_for_idx[k] = row++;
            }
            GGML_ASSERT((int64_t) row == n_rows_t && "n_outputs mismatch h_post_norm rows");
        }

        for (llama_seq_id sid = 0; sid < (llama_seq_id) n_seq; ++sid) {
            const auto & idx = out_idx[sid];
            if (idx.empty()) continue;
            const int32_t n_rows = (int32_t) idx.size();
            verify_h[sid].resize((size_t) n_rows * n_embd_t);
            verify_t[sid].resize(n_rows);
            for (int32_t i = 0; i < n_rows; ++i) {
                const int32_t k    = idx[i];
                const int32_t row  = row_for_idx[k];
                const float * src  = h_all.data() + (size_t) row * n_embd_t;
                std::memcpy(verify_h[sid].data() + (size_t) i * n_embd_t,
                            src, (size_t) n_embd_t * sizeof(float));
                verify_t[sid][i] = batch_in.token[k];
            }
            // Default pending to LAST captured row (= last batch position with logits=1).
            // accept() rolls this back if some drafts were rejected.
            std::memcpy(pending_h[sid].data(),
                        verify_h[sid].data() + (size_t)(n_rows - 1) * n_embd_t,
                        (size_t) n_embd_t * sizeof(float));
            pending_t[sid] = verify_t[sid][n_rows - 1];
        }
        return true;
    }

    // After verify, the driver tells us how many drafts were accepted per seq.
    // Roll pending_h/t back to the row at that index so draft() works from
    // the right state.
    void accept(llama_seq_id sid, uint16_t n_accepted) override {
        if (sid < 0 || sid >= (llama_seq_id) n_seq) return;
        const int32_t n_rows = (int32_t) verify_t[sid].size();
        if (n_rows <= 0) return;
        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        std::memcpy(pending_h[sid].data(),
                    verify_h[sid].data() + (size_t) i_h * n_embd_bb,
                    (size_t) n_embd_bb * sizeof(float));
        pending_t[sid] = verify_t[sid][i_h];
    }

    // Read one row of the backbone token-embed table as F32 (dequantises).
    bool read_tok_embd_row_f32(llama_token tok, std::vector<float> & out) const {
        const size_t row_bytes = ggml_row_size(bb_tok_embd->type, n_embd_bb);
        if (tok_embd_raw_buf.size() < row_bytes) tok_embd_raw_buf.resize(row_bytes);
        uint8_t * raw = tok_embd_raw_buf.data();
        ggml_backend_tensor_get(bb_tok_embd, raw, (size_t) tok * row_bytes, row_bytes);
        if ((int) out.size() != n_embd_bb) out.resize(n_embd_bb);
        switch (bb_tok_embd->type) {
            case GGML_TYPE_F32:
                std::memcpy(out.data(), raw, row_bytes);
                return true;
            case GGML_TYPE_F16: {
                const uint16_t * src = (const uint16_t *) raw;
                for (int i = 0; i < n_embd_bb; ++i) out[i] = ggml_fp16_to_fp32(src[i]);
                return true;
            }
            default: {
                const auto * tr = ggml_get_type_traits(bb_tok_embd->type);
                if (!tr || !tr->to_float) return false;
                tr->to_float(raw, out.data(), n_embd_bb);
                return true;
            }
        }
    }

    // Read a backbone K/V cache view straight into `dst` as F16 bytes
    // (drafter's input dtype). Handles non-F16 sources via to_float trait.
    size_t read_kv_raw_f16(ggml_tensor * t, std::vector<uint8_t> & dst) const {
        const int64_t head_dim = t->ne[0];
        const int64_t n_kv     = t->ne[1];
        const int64_t n_valid  = t->ne[2];
        const size_t  n_elem   = (size_t) head_dim * n_kv * n_valid;
        const size_t  out_bytes = n_elem * sizeof(uint16_t);
        if (t->type == GGML_TYPE_F16) {
            dst.resize(out_bytes);
            ggml_backend_tensor_get(t, dst.data(), 0, ggml_nbytes(t));
            return out_bytes;
        }
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        dst.resize(out_bytes);
        uint16_t * out = (uint16_t *) dst.data();
        switch (t->type) {
            case GGML_TYPE_F32: {
                const float * src = (const float *) raw.data();
                for (size_t i = 0; i < n_elem; ++i) out[i] = ggml_fp32_to_fp16(src[i]);
                return out_bytes;
            }
            default: {
                const auto * tr = ggml_get_type_traits(t->type);
                GGML_ASSERT(tr && tr->to_float);
                std::vector<float> tmp(n_elem);
                tr->to_float(raw.data(), tmp.data(), n_elem);
                for (size_t i = 0; i < n_elem; ++i) out[i] = ggml_fp32_to_fp16(tmp[i]);
                return out_bytes;
            }
        }
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto * ctx_dft = params.ctx_dft;
        resolve_dr_tensors();

        // Re-uploaded mask is constant within an iter for a given valid_kv.
        // Each drafter call uses the same anchor position, so all k+1 calls
        // share the same mask. Upload once per seq's drafting.
        for (llama_seq_id sid = 0; sid < (llama_seq_id) n_seq; ++sid) {
            auto & dp = dparams[sid];
            if (!dp.drafting) continue;

            // Read backbone's K/V views. The tensor's ne[2] reflects the cache
            // size at the LAST graph build (verify decode), which may include
            // rejected-draft positions that the driver has since logically
            // trimmed via memory_seq_rm. The drafter's asst_kq_mask blanks
            // positions >= valid_kv = dp.n_past (= number of accepted+committed
            // positions in the cache), so the rejected-draft K/V bytes in the
            // buffer are ignored in softmax.
            // We already synced the target's command queue inside the most
            // recent process() call. By the time draft() runs in iter N+1,
            // every intervening sampler/accept call has happened on the
            // host, so the backbone's bb_K_swa/V_swa cont outputs from the
            // prior decode are guaranteed to be drained — no second sync
            // needed here.
            const size_t K_swa_b  = read_kv_raw_f16(bb_K_swa,  bufK_swa );
            const size_t V_swa_b  = read_kv_raw_f16(bb_V_swa,  bufV_swa );
            const size_t K_full_b = read_kv_raw_f16(bb_K_full, bufK_full);
            const size_t V_full_b = read_kv_raw_f16(bb_V_full, bufV_full);

            const int64_t valid_kv = dp.n_past;
            const llama_pos anchor_pos = (llama_pos)(dp.n_past - 1);

            {
                // Full-attention mask: blank only the invalid future slots.
                std::vector<float> mask(kv_seq_len, 0.0f);
                for (int64_t k = valid_kv; k < kv_seq_len; ++k) mask[k] = -INFINITY;
                ggml_backend_tensor_set(dr_kq_mask, mask.data(), 0, mask.size() * sizeof(float));

                // Sliding-window mask (sized to swa_seq_len). While the window
                // isn't full (valid_kv <= swa_seq_len) buffer slot k == absolute
                // position k, so we blank future slots (>= valid_kv) and slots
                // older than the window (anchor_pos - k >= n_swa), mirroring the
                // backbone's LLAMA_SWA_TYPE_STANDARD masking. Once the window
                // rolls (valid_kv > swa_seq_len) the whole buffer *is* the window
                // — leave it all valid (position-exact masking of the rolled
                // case would need the backbone's SWA cell layout; the verify pass
                // keeps output correct regardless).
                std::vector<float> mask_swa(swa_seq_len, 0.0f);
                if (valid_kv <= swa_seq_len) {
                    for (int64_t k = 0; k < swa_seq_len; ++k) {
                        const bool future       = k >= valid_kv;
                        const bool out_of_window = dr_n_swa > 0 &&
                            (anchor_pos - (llama_pos) k) >= dr_n_swa;
                        if (future || out_of_window) mask_swa[k] = -INFINITY;
                    }
                }
                ggml_backend_tensor_set(dr_kq_mask_swa, mask_swa.data(), 0, mask_swa.size() * sizeof(float));
            }

            const float embd_scale = std::sqrt((float) n_embd_bb);

            // Per-iter scratch (reused across the warmup + n_max real steps).
            std::vector<float> h_seed = pending_h[sid];
            llama_token tok_in = pending_t[sid];
            std::vector<float> embd_row;
            // K/V is constant across all chained steps in this iter; upload
            // once via kv_raw, then use the h-only fast path for every
            // subsequent step to skip a 4-buffer host->GPU re-upload.
            bool kv_uploaded = false;

            // Reused across warmup + n_max real steps. We rewrite the single
            // slot in-place instead of init/free'ing per step.
            llama_batch b = llama_batch_init(1, 0, 1);
            b.n_tokens    = 1;
            b.pos[0]      = anchor_pos;
            b.n_seq_id[0] = 1;
            b.seq_id[0][0]= 0;
            b.logits[0]   = 1;

            // Cache values that are constant across the warmup + n_max
            // chain steps. llama_get_graph_tensor is a string-keyed map
            // lookup and llama_vocab_n_tokens hits a vtable; doing them
            // n_max+1 times per iter is wasteful.
            ggml_tensor * dr_h_cached = llama_get_graph_tensor(ctx_dft, "asst_h_pre_norm");
            const int n_vocab_cached  = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_dft)));

            auto run_drafter_step = [&](llama_token & out_tok) -> bool {
                if (!read_tok_embd_row_f32(tok_in, embd_row)) return false;
                for (float & x : embd_row) x *= embd_scale;
                int rc;
                if (!kv_uploaded) {
                    rc = llama_set_assistant_inputs_kv_raw(ctx_dft,
                        h_seed.data(), embd_row.data(),
                        bufK_swa.data(),  K_swa_b,
                        bufV_swa.data(),  V_swa_b,
                        bufK_full.data(), K_full_b,
                        bufV_full.data(), V_full_b,
                        n_embd_bb, /*n_tokens=*/ 1, /*valid_kv=*/ valid_kv);
                    kv_uploaded = true;
                } else {
                    rc = llama_set_assistant_inputs_h_only(ctx_dft,
                        h_seed.data(), embd_row.data(),
                        n_embd_bb, /*n_tokens=*/ 1, /*valid_kv=*/ valid_kv);
                }
                if (rc != 0) return false;

                llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, -1, -1);

                b.token[0] = tok_in;
                int dret = llama_decode(ctx_dft, b);
                if (dret != 0) return false;

                const float * logits = llama_get_logits_ith(ctx_dft, 0);
                if (logits == nullptr) return false;

                if (dr_h_cached != nullptr && (int64_t) h_seed.size() == ggml_nelements(dr_h_cached)) {
                    ggml_backend_tensor_get(dr_h_cached, h_seed.data(), 0, h_seed.size() * sizeof(float));
                }

                int best = 0;
                float best_v = logits[0];
                for (int v = 1; v < n_vocab_cached; ++v) {
                    if (logits[v] > best_v) { best_v = logits[v]; best = v; }
                }
                out_tok = (llama_token) best;
                return true;
            };

            // (1) Warmup step: predicts the bonus position (discarded). What
            // we keep is the drafter's h_pre_norm output (= drafter's
            // estimate of h at anchor+1, where bonus will sit).
            {
                llama_token discard = 0;
                if (!run_drafter_step(discard)) {
                    // failed: skip this seq's drafts
                    llama_batch_free(b);
                    continue;
                }
            }

            // (2) Real chain: feed dp.id_last (= bonus token) as the new
            // input token; chained h_seed is drafter's est of h@anchor+1.
            tok_in = dp.id_last;

            auto & result = *dp.result;
            const int n_max = (dp.n_max > 0) ? std::min<int>(params.n_max, dp.n_max) : params.n_max;
            for (int step = 0; step < n_max; ++step) {
                llama_token d = 0;
                if (!run_drafter_step(d)) break;
                result.push_back(d);
                tok_in = d;
            }

            if ((int) result.size() < params.n_min) {
                result.clear();
            }

            llama_batch_free(b);
        }
    }

    bool need_embd() const override { return false; }
    bool need_embd_pre_norm() const override { return false; }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq)
        , params(params.ngram_simple)
        , config(config) {}

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_params_speculative & params,
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, n_seq)
        , params(params.ngram_map_k) {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        common_ngram_map_accept(config[seq_id], n_accepted);
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n‑gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        LOG_INF("%s: initialized ngram_mod with n_match=%d, size=%zu (%.3f MB)\n", __func__,
                this->params.n_match, mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            LOG_WRN("%s: ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", __func__, this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        LOG_INF("%s: ngram_mod occupancy = %zu/%zu (%.2f)\n", __func__, mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            LOG_WRN("%s: ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", __func__, f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n‑gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted) override {
        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.5) {
                sinfo.n_low++;
                if (sinfo.n_low >= 3) {
                    if (verbose) {
                        LOG_WRN("%s: low acceptance streak (%d) – resetting ngram_mod\n", __func__, sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    bool save_dynamic;
    bool save_static;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft,
            const std::string & path_static,
            const std::string & path_dynamic,
            bool save_dynamic,
            bool save_static)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq)
        , params(params.ngram_cache)
        , n_draft(n_draft)
        , save_dynamic(save_dynamic)
        , save_static(save_static)
    {
        sinfos.resize(n_seq);

        if (!path_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(path_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (...) {
                LOG_ERR("failed to open static lookup cache: %s", path_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!path_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(path_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (...) {
                LOG_ERR("failed to open dynamic lookup cache: %s", path_dynamic.c_str());
                GGML_ABORT("Couldn't read dynamic lookup cache");
            }
        }
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        if (sinfo.cache_size < prompt.size() + 1) {
            llama_tokens tokens_new;
            tokens_new.reserve(prompt.size() + 1 - sinfo.cache_size);
            for (size_t j = sinfo.cache_size; j < prompt.size(); ++j) {
                tokens_new.push_back(prompt[j]);
            }
            tokens_new.push_back(dparams.id_last); // add the last token

            // Update context ngram cache with new dparams.prompt:
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    tokens_new, tokens_new.size(), false);
            sinfo.cache_size = prompt.size() + 1;
        }

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static common_speculative_impl_ngram_cache create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq,
        const std::string & path_static,
        const std::string & path_dynamic) {
    uint16_t n_draft = 8; // TODO get from config?

    // TODO bool param in common/common.h to set save_static/save_dynamic?
    bool save_static = false;
    bool save_dynamic = false;

    common_speculative_impl_ngram_cache state(config.params, n_seq, n_draft, path_static, path_dynamic, save_static, save_dynamic);

    return state;
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:                return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:        return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:        return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:           return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_GEMMA4_ASSIST: return "draft-gemma4-assist";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:        return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:         return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:       return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:           return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:         return "ngram-cache";
        default:                                          return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        bool has_draft_model_path = !params.draft.mparams.path.empty();

        bool has_draft_simple = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE));
        bool has_draft_eagle3 = false; // TODO PR-18039: if params.speculative.eagle3
        bool has_mtp = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_MTP)) && params.draft.ctx_dft != nullptr;
        bool has_gemma4_assist =
            (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_GEMMA4_ASSIST)) && params.draft.ctx_dft != nullptr;

        bool has_ngram_cache   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_CACHE));
        bool has_ngram_simple  = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE));
        bool has_ngram_map_k   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K));
        bool has_ngram_map_k4v = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V));
        bool has_ngram_mod     = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MOD));

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 10);

        // Auto-detect: if the user passed --model-draft <X> without choosing a
        // --spec-type, and X is a Gemma 4 Assistant model, pick the specialised
        // impl. This makes `llama-cli -m bb.gguf --model-draft assistant.gguf`
        // Just Work without requiring `--spec-type draft-gemma4-assist`.
        if (has_draft_model_path && params.draft.ctx_dft != nullptr && !has_gemma4_assist) {
            char arch[64] = {};
            llama_model_meta_val_str(llama_get_model(params.draft.ctx_dft),
                                     "general.architecture", arch, sizeof(arch));
            if (std::string(arch) == "gemma4-assistant") {
                LOG_INF("%s: draft model arch is 'gemma4-assistant' - auto-selecting "
                        "speculative type 'draft-gemma4-assist'\n", __func__);
                has_gemma4_assist = true;
            }
        }

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        if (has_ngram_simple) {
            // This implementation can guess a lot of tokens without any draft model.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, params));
        }
        if (has_ngram_map_k) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, params));
        }
        if (has_ngram_map_k4v) {
            // This implementation can guess tokens with high acceptance rate but is more expensive.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, params));
        }
        if (has_ngram_mod) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, params));
        }
        if (has_ngram_cache) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, params));
        }
        if (has_draft_simple) {
            if (!has_draft_model_path) {
                LOG_WRN("%s: draft model is not specified - cannot use 'draft' type\n", __func__);
                has_draft_simple = false;
            }
        } else if (has_draft_model_path && !has_mtp && !has_draft_eagle3 && !has_gemma4_assist) {
            LOG_WRN("%s: draft model is specified but 'draft' speculative type is not explicitly enabled - enabling it\n", __func__);
            has_draft_simple = true;
        }

        if (has_draft_simple) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, params));
        }
        if (has_draft_eagle3) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, params));
        }
        if (has_mtp) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, params));
        }
        if (has_gemma4_assist) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_GEMMA4_ASSIST, params));
        }
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(config.type).c_str());
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_state_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_GEMMA4_ASSIST: {
                impls.push_back(std::make_unique<common_speculative_state_draft_gemma4_assist>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            config.params, get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                auto state = create_state_ngram_cache(
                        config, n_seq,
                        params.ngram_cache.lookup_cache_static,
                        params.ngram_cache.lookup_cache_dynamic);
                impls.push_back(std::make_unique<common_speculative_impl_ngram_cache>(state));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        LOG_WRN("%s: no implementations specified for speculative decoding\n", __func__);
        return nullptr;
    }

    auto * result = new common_speculative {
        /* .dparams   = */ common_speculative_draft_params_vec(n_seq),
        /* .impls     = */ std::move(impls),
        /* .impl_last = */ std::vector<common_speculative_impl *>(n_seq, nullptr)
    };

    return result;
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const llama_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

bool common_speculative_need_embd(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->need_embd()) {
            return true;
        }
    }

    return false;
}

bool common_speculative_need_embd_pre_norm(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->need_embd_pre_norm()) {
            return true;
        }
    }

    return false;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        LOG_DBG("%s: truncating draft to %d tokens\n", __func__, dp.n_max);
                        result.resize(dp.n_max);
                    }
                }

                if (!result.empty()) {
                    LOG_DBG("%s: called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n", __func__,
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    GGML_ASSERT(impl);

    // TODO: currently only the implementation that generated the draft is used to accept it
    //       however, some implementations (such as MTP) need to also "see" the accepted tokens
    //       extend `common_speculative_impl::accept()` with an extra argument `bool is_other` to
    //       inform the implementation if the accepted tokens are from another implementation and
    //       pass the accepted tokens to all remaining implementations using `is_other == true`
    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);
        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted);
        impl->n_call_accept++;
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        LOG_INF("statistics %s: #calls(b,g,a) = %zu %zu %zu, #gen drafts = %zu, #acc drafts = %zu, #gen tokens = %zu, #acc tokens = %zu%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_perf.c_str());
    }
}
