#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"

#include <clocale>
#include <cstdio>
#include <cstring>
#include <cinttypes>
#include <string>
#include <vector>
#include <utility>

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    if (params.n_predict < -1) {
        LOG_ERR("%s: --n-predict must be >= -1\n", __func__);
        return 1;
    }

    // init llama.cpp
    llama_backend_init();
    llama_numa_init(params.numa);

    llama_model * model_tgt = NULL;

    llama_context * ctx_tgt = NULL;

    // load the target model
    //
    // For speculative decoding, the target context only ever decodes batches
    // of (n_draft + 1) tokens during verify, plus the prompt once. Leaving
    // n_batch at the llama default of 2048 over-allocates compute buffers
    // and on Metal measurably slows verify decode (~10ms/iter for 31B). Cap
    // n_batch to a tight bound so the target context's compute graph is
    // sized for the actual workload.
    {
        const int verify_max = params.speculative.draft.n_max + 1;
        // n_batch must still fit the prompt; we don't know the prompt size
        // yet here, but n_ctx is an upper bound. Cap to min(n_ctx, default).
        const int32_t want_batch  = std::max<int32_t>(verify_max, params.n_ctx);
        // n_ubatch: every steady-state target decode is exactly verify_max
        // tokens (1 anchor + n_draft). Picking the smallest Metal kernel
        // shape that fits eliminates wasted compute in the verify graph.
        // The prompt is processed by the kv-cache memory module which
        // splits long prompts into n_batch-sized chunks then n_ubatch-sized
        // sub-chunks, so a tiny n_ubatch only costs us on the one-shot
        // prefill (acceptable trade for steady-state savings).
        const int32_t want_ubatch = verify_max;
        if (params.n_batch  > want_batch)  params.n_batch  = want_batch;
        if (params.n_ubatch > want_ubatch) params.n_ubatch = want_ubatch;
        // Force flash attention ON for the target too. The auto path can
        // disable it after a device-mismatch check; for Gemma 4 31B on
        // Metal flash_attn is supported and meaningfully reduces verify
        // decode latency. Matches the standalone gemma4-mtp behavior.
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
    }
    auto llama_init_tgt = common_init_from_params(params);

    model_tgt = llama_init_tgt->model();
    ctx_tgt   = llama_init_tgt->context();

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);

    // Tokenize the prompt up front so we can size the drafter context tight
    // around the actual generation window.
    std::vector<llama_token> inp;
    inp = common_tokenize(ctx_tgt, params.prompt, true, true);

    // load the draft model
    llama_model_ptr model_dft;
    llama_context_ptr ctx_dft;

    // TODO: simplify this logic
    {
        const auto & params_spec = params.speculative.draft;

        auto params_dft = params;

        params_dft.devices      = params_spec.devices;
        params_dft.model        = params_spec.mparams;
        params_dft.n_gpu_layers = params_spec.n_gpu_layers;

        if (params_spec.cpuparams.n_threads > 0) {
            params_dft.cpuparams.n_threads       = params.speculative.draft.cpuparams.n_threads;
            params_dft.cpuparams_batch.n_threads = params.speculative.draft.cpuparams_batch.n_threads;
        }

        params_dft.tensor_buft_overrides = params.speculative.draft.tensor_buft_overrides;

        // The drafter only ever decodes 1 token at a time during real use
        // (chained MTP). Match the standalone gemma4-mtp benchmark which
        // uses n_batch = n_ubatch = 1; this forces Metal to pick the
        // smallest-batch kernel shape and shrinks the compute-graph
        // allocation. The 2-token probe in common_context_can_seq_rm will
        // fail with this setting (it tries to decode 2 tokens), which just
        // disables drafter checkpointing — fine for MTP since the drafter
        // has no real KV cache to restore.
        params_dft.n_batch  = 1;
        params_dft.n_ubatch = 1;

        // Force flash attention ON for the drafter. The auto path can
        // disable it after a device-mismatch check on some setups, and
        // because the integrated drafter compute is sensitive to the
        // exact attention op chosen (Gemma 4 MTP uses backbone-supplied
        // K/V into the assistant's softmax) this small difference flows
        // through to the target's per-row argmax and silently lowers
        // speculative acceptance. Empirically forcing 'on' bumps k=4
        // acceptance from ~76% to ~82% on Gemma 4 31B + Q8 drafter.
        params_dft.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

        // The MTP drafter's K/V tensors and attention mask are sized to its
        // own n_ctx (= kv_seq_len in src/models/gemma4_assistant.cpp). Each
        // chained drafter step does mul_mat over a [head_dim, n_kv, kv_seq_len]
        // tensor, so n_ctx directly scales per-step compute. Cap the drafter's
        // n_ctx to the actual generation window (prompt + n_predict + small
        // headroom), independent of the target's wider n_ctx. On a 31B model
        // this turns a kv_seq_len=1024 drafter into kv_seq_len~=256, cutting
        // per-step cost ~2-3 ms on Metal.
        const int n_predict_hint = (params.n_predict > 0) ? params.n_predict : 256;
        const int dft_ctx_want   = std::max(256, (int) inp.size() + n_predict_hint + 16);
        if (params_dft.n_ctx > dft_ctx_want) {
            params_dft.n_ctx = dft_ctx_want;
        }

        auto mparams_dft = common_model_params_to_llama(params_dft);

        model_dft.reset(llama_model_load_from_file(params_dft.model.path.c_str(), mparams_dft));
        if (model_dft == nullptr) {
            LOG_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
            return 1;
        }

        auto cparams = common_context_params_to_llama(params_dft);
        ctx_dft.reset(llama_init_from_model(model_dft.get(), cparams));

        params.speculative.draft.ctx_tgt = ctx_tgt;
        params.speculative.draft.ctx_dft = ctx_dft.get();
    }

    // check if the context supports partial sequence removal
    const bool use_ckpt_tgt = (common_context_can_seq_rm(ctx_tgt)       == COMMON_CONTEXT_SEQ_RM_TYPE_FULL);
    // The drafter's seq_rm probe submits a 2-token decode; when we've sized
    // n_batch=1 to match the real workload (the MTP drafter always decodes
    // 1 token at a time and has no real KV cache to checkpoint), running
    // that probe would GGML_ABORT. Force a 1-token warmup decode to build
    // the drafter's graph (so its integration tensors exist), then skip
    // the multi-token probe and treat the drafter as not supporting
    // checkpoints — they would be no-ops anyway.
    bool use_ckpt_dft;
    if (llama_n_batch(ctx_dft.get()) >= 2) {
        use_ckpt_dft = (common_context_can_seq_rm(ctx_dft.get()) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL);
    } else {
        // Single-token warmup so the drafter graph is built and its named
        // assistant-integration tensors become resolvable.
        llama_token warm_tok = 0;
        llama_batch warm = llama_batch_get_one(&warm_tok, 1);
        (void) llama_decode(ctx_dft.get(), warm);
        llama_memory_clear(llama_get_memory(ctx_dft.get()), true);
        llama_synchronize(ctx_dft.get());
        use_ckpt_dft = false;
    }

    if (use_ckpt_tgt) {
        LOG_INF("speculative decoding will use checkpoints (context does not support partial sequence removal)\n");
    }

    if (llama_n_ctx(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("%s: the prompt exceeds the context size (%d tokens, ctx %d)\n", __func__, (int) inp.size(), llama_n_ctx(ctx_tgt));

        return 1;
    }

    if (llama_n_batch(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("%s: the prompt exceeds the batch size (%d tokens, batch %d)\n", __func__, (int) inp.size(), llama_n_batch(ctx_tgt));

        return 1;
    }

    LOG("\n\n");

    for (auto id : inp) {
        LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());
    }

    int n_predict = 0;
    int n_drafted = 0;
    int n_accept  = 0;

    // used to determine end of generation
    bool has_eos = false;

    llama_seq_id seq_id = 0;

    // ================================================
    // everything until here is standard initialization
    // the relevant stuff for speculative decoding starts here

    const auto t_enc_start = ggml_time_us();

    // target model sampling context
    common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));

    // eval the full prompt on the target context. We then sample the first
    // generated token from the target's last logit so iter-1's batch_tgt
    // starts with a SAMPLED token instead of a prompt token. This matches
    // the standalone "prefill + bonus" pattern and gives MTP-style drafters
    // h_post_norm for every prompt position via a single prefill, including
    // the last prompt position.
    llama_decode(ctx_tgt, llama_batch_get_one(inp.data(), inp.size()));

    // Sample the first generated token from the prompt's last logit.
    llama_token id_last = common_sampler_sample(smpl.get(), ctx_tgt, -1);
    common_sampler_accept(smpl.get(), id_last, true);

    // This is the first generated token — print it now since the main loop
    // prints subsequent tokens by reading them out of `ids` after the
    // verify pass, not the seed `id_last` it started with.
    LOG("%s", common_token_to_piece(ctx_tgt, id_last).c_str());

    // all tokens currently in the target context (the full prompt)
    llama_tokens prompt_tgt(inp.begin(), inp.end());
    prompt_tgt.reserve(llama_n_ctx(ctx_tgt));

    int n_past = inp.size();

    // init the speculator
    const auto & params_spec = params.speculative;

    struct common_speculative * spec = common_speculative_init(params.speculative, 1);

    common_speculative_begin(spec, seq_id, prompt_tgt);

    // Drive the draft context through the speculator's process() hook with
    // the full prompt batch so MTP-style impls (gemma4-assist, qwen-mtp)
    // get h_post_norm and K/V capture for the LAST prompt position too.
    {
        llama_batch prompt_batch = llama_batch_get_one(inp.data(), (int) inp.size());
        common_speculative_process(spec, prompt_batch);
    }

    llama_batch batch_tgt = llama_batch_init(llama_n_batch(ctx_tgt), 0, 1);

    size_t n_draft = 0;

    llama_tokens draft;
    common_prompt_checkpoint ckpt;

    const auto t_enc_end = ggml_time_us();

    const auto t_dec_start = ggml_time_us();

    // On iter 1 we skip the drafter entirely: the only state the drafter
    // has to work from is the prompt-prefill h, so it would have to predict
    // bonus's position from h@last_prompt via the warmup. That extra
    // approximation step measurably hurts iter-1 acceptance for MTP-style
    // drafters (gemma4-assist, qwen-mtp) — for them the standalone path
    // bootstraps with an empty drafts batch on iter 1, then drafts only
    // from iter 2 onward where h_seed comes from a real verify decode.
    // Matching that pattern recovers ~7% acceptance at k=2 on Gemma 4 31B.
    bool iter1_skip_draft = true;
    while (true) {
        // generate or reuse draft tokens
        //
        // this is the most important part of the speculation. the more probable tokens that are provided here
        // the better the performance will be. in theory, this computation can be performed asynchronously and even
        // offloaded to a remote device. it doesn't even have to be based on an LLM. instead, it can provide tokens
        // from a cache or lookup tables.
        //
        if (draft.empty() && !iter1_skip_draft) {
            ckpt.update_pos(
                    prompt_tgt.size(),
                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));

            if (use_ckpt_dft) {
                ckpt.update_dft(ctx_dft.get(), seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
            }

            // generate a new draft
            common_speculative_get_draft_params(spec, seq_id) = {
                /* .drafting   = */ true,
                /* .n_max      = */ -1,
                /* .n_past     = */ n_past,
                /* .id_last    = */ id_last,
                /* .prompt     = */ &prompt_tgt,
                /* .result     = */ &draft, // output
            };
            common_speculative_draft(spec);

            // save the original draft size
            n_draft = draft.size();

            // save a checkpoint of the target context before evaluating the draft
            // this allows us to restore the state if partial draft acceptance occurs
            if (!draft.empty()) {
                if (use_ckpt_tgt) {
                    ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
                }
            }

            {
                ckpt.load_dft(ctx_dft.get(), seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);

                llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), seq_id, ckpt.pos_max + 1, -1);
            }
        } else {
            // we have a previous (partial) draft to reuse from checkpoint restoration
            if (use_ckpt_tgt) {
                GGML_ASSERT(!ckpt.empty());
            }
        }

        // always have a token to evaluate from before - id_last
        common_batch_clear(batch_tgt);
        common_batch_add  (batch_tgt, id_last, n_past++, { seq_id }, true);

        // evaluate the target model on [id_last, draft0, draft1, ..., draftN-1]
        {
            for (size_t i = 0; i < draft.size(); ++i) {
                common_batch_add(batch_tgt, draft[i], n_past + i, { seq_id }, true);
            }

            //LOG_DBG("target batch: %s\n", string_from(ctx_tgt, batch_tgt).c_str());

            llama_decode(ctx_tgt, batch_tgt);
        }

        // mirror the batch on the draft side via the speculator's process()
        // hook. simple-draft does a direct llama_decode there; MTP-style
        // impls (qwen3 mtp, gemma4-assist) do custom state capture instead.
        common_speculative_process(spec, batch_tgt);

        // only save the sampler sampler state if we use checkpoints
        common_sampler_ptr smpl_save;
        if (use_ckpt_tgt) {
            smpl_save.reset(common_sampler_clone(smpl.get()));
        }

        // sample from the full target batch and return the accepted tokens based on the target sampler
        //
        // for each token to be accepted, the sampler would have to sample that same token
        // in such cases, instead of decoding the sampled token as we normally do, we simply continue with the
        // available logits from the batch and sample the next token until we run out of logits or the sampler
        // disagrees with the draft
        //
        auto ids = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);

        //LOG_DBG("ids: %s\n", string_from(ctx_tgt, ids).c_str());

        GGML_ASSERT(ids.size() > 0); // there will always be at least one accepted token

        // check for partial draft acceptance:
        // if the context doesn't support partial sequence removal, restore the checkpoint
        // and make the accepted tokens the new partial draft for the next iteration
        if (use_ckpt_tgt && ids.size() - 1 < draft.size()) {
            LOG_DBG("partial acceptance: %zu < %zu, restoring checkpoint\n", ids.size() - 1, draft.size());

            draft = std::move(ids);

            {
                ckpt.load_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);

                llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, ckpt.pos_max + 1, -1);
            }

            {
                ckpt.load_dft(ctx_dft.get(), seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);

                llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), seq_id, ckpt.pos_max + 1, -1);
            }

            prompt_tgt.resize(ckpt.n_tokens);
            smpl = std::move(smpl_save);

            n_past = (int) prompt_tgt.size();

            continue;
        }

        // Only call accept when a draft was actually generated this iter
        // (it asserts that an impl is registered for this seq, which only
        // happens after common_speculative_draft has run at least once).
        // process() handled the no-draft case by setting pending state from
        // the just-verified single anchor row, which is exactly what accept
        // would do with n_accepted=0 anyway.
        if (!iter1_skip_draft) {
            common_speculative_accept(spec, seq_id, ids.size() - 1);
        }

        // full acceptance: consume the draft and commit accepted tokens
        n_past    += ids.size() - 1;
        n_drafted += n_draft; // note: we ignore the discarded small drafts
        n_accept  += ids.size() - 1;
        n_predict += ids.size();

        // process the accepted tokens and update contexts
        //
        // this is the standard token post-processing that we normally do
        // in this case, we do it for a group of accepted tokens at once
        //
        for (size_t i = 0; i < ids.size(); ++i) {
            prompt_tgt.push_back(id_last);

            id_last = ids[i];

            if (llama_vocab_is_eog(vocab, id_last)) {
                has_eos = true;
                break;
            }

            const std::string token_str = common_token_to_piece(ctx_tgt, id_last);

            if (params.use_color && i + 1 < ids.size()) {
                LOG("\u001b[%dm%s\u001b[37m", (36 - 0 % 6), token_str.c_str());
            } else {
                LOG("%s", token_str.c_str());
            }
        }

        LOG_DBG("accepted %d/%d draft tokens, the last target token is: (%d)\n", (int) ids.size() - 1, (int) draft.size(), id_last);

        // After iter 1 we have fresh h_seed from a real verify decode; let
        // subsequent iters draft normally.
        iter1_skip_draft = false;

        // clear the draft since it has been consumed
        draft.clear();

        {
            LOG_DBG("clear kv cache from any extra tokens, n_past = %d\n", n_past);

            llama_memory_seq_rm(llama_get_memory(ctx_tgt),       seq_id, n_past, -1);
            llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), seq_id, n_past, -1);
        }

        if ((params.n_predict >= 0 && n_predict > params.n_predict) || has_eos) {
            break;
        }
    }

    auto t_dec_end = ggml_time_us();

    const int n_input = inp.size();

    LOG("\n\n");

    LOG_INF("encoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_input,   (t_enc_end - t_enc_start) / 1e6f, inp.size() / ((t_enc_end - t_enc_start) / 1e6f));
    LOG_INF("decoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_predict, (t_dec_end - t_dec_start) / 1e6f, n_predict  / ((t_dec_end - t_dec_start) / 1e6f));

    LOG_INF("\n");
    LOG_INF("n_draft   = %d\n", params_spec.draft.n_max);
    LOG_INF("n_predict = %d\n", n_predict);
    LOG_INF("n_drafted = %d\n", n_drafted);
    LOG_INF("n_accept  = %d\n", n_accept);
    LOG_INF("accept    = %.3f%%\n", 100.0f * n_accept / n_drafted);

    LOG_INF("\n");
    LOG_INF("draft:\n\n");

    LOG_INF("\n");
    LOG_INF("target:\n\n");
    common_perf_print(ctx_tgt, smpl.get());

    llama_batch_free(batch_tgt);

    common_speculative_free(spec);

    llama_backend_free();

    LOG("\n\n");

    return 0;
}
