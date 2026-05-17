// gemma4-mtp - speculative decoding driver for Gemma 4 + Gemma 4 Assistant.
//
// On each iteration:
//   1. Backbone has just decoded position p. Capture h_pre_norm[p], the
//      backbone's last sliding-attn / full-attn K/V (history up to p) and
//      the backbone's raw token-embedding row for the just-sampled token.
//   2. Run the assistant for N draft steps. Each step:
//        - llama_set_assistant_inputs() with the seed state.
//        - llama_decode() one position on the assistant.
//        - Greedy-sample its logits to produce draft token i.
//        - Use assistant's own post-projection output as the seed h for step i+1.
//   3. Backbone decodes [d_1, ..., d_N] as a single batch. For each i,
//      compare backbone's argmax at position p+i to the next draft d_{i+1};
//      stop at the first miss and use backbone's argmax as the replacement.
//   4. Trim the backbone's KV cache to drop any positions past the longest
//      matching prefix and continue.
//
// Greedy + greedy makes the verify rule trivially lossless: every accepted
// token is exactly what the backbone alone would have produced.
//
// Usage:
//   llama-gemma4-mtp -mb <backbone.gguf> -md <assistant.gguf>
//                    [-p "prompt"] [-n N_PREDICT] [-k N_DRAFT]

#include "llama.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cmath>

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t) b) << 16;
    float f; std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Read a single row of a 2-D weight tensor into a host F32 buffer. Handles
// F32/F16/BF16 directly and falls back to the type's to_float dequantiser
// for quantised formats. row_size is the row width in elements.
static bool read_row_f32(ggml_tensor * t, int64_t row, int64_t row_size, std::vector<float> & out) {
    out.resize(row_size);
    const size_t row_bytes_t = ggml_row_size(t->type, row_size);
    std::vector<uint8_t> raw(row_bytes_t);
    ggml_backend_tensor_get(t, raw.data(), row * row_bytes_t, row_bytes_t);
    switch (t->type) {
        case GGML_TYPE_F32:
            std::memcpy(out.data(), raw.data(), row_bytes_t);
            return true;
        case GGML_TYPE_BF16: {
            const uint16_t * src = reinterpret_cast<const uint16_t *>(raw.data());
            for (int64_t i = 0; i < row_size; ++i) out[i] = bf16_to_f32(src[i]);
            return true;
        }
        case GGML_TYPE_F16: {
            const uint16_t * src = reinterpret_cast<const uint16_t *>(raw.data());
            for (int64_t i = 0; i < row_size; ++i) out[i] = ggml_fp16_to_fp32(src[i]);
            return true;
        }
        default: {
            const auto * traits = ggml_get_type_traits(t->type);
            if (traits == nullptr || traits->to_float == nullptr) {
                fprintf(stderr, "read_row_f32: type %s has no to_float dequantiser\n", ggml_type_name(t->type));
                return false;
            }
            traits->to_float(raw.data(), out.data(), row_size);
            return true;
        }
    }
}

// Read an entire tensor as F32 (dequantising on the fly). Used for the
// backbone's last_K_*/last_V_* cache views which are F16 by default.
static std::vector<float> read_tensor_f32(ggml_tensor * t) {
    const int64_t n = ggml_nelements(t);
    std::vector<float> out(n);
    const size_t bytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(bytes);
    ggml_backend_tensor_get(t, raw.data(), 0, bytes);
    switch (t->type) {
        case GGML_TYPE_F32:
            std::memcpy(out.data(), raw.data(), bytes);
            return out;
        case GGML_TYPE_BF16: {
            const uint16_t * src = reinterpret_cast<const uint16_t *>(raw.data());
            for (int64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
            return out;
        }
        case GGML_TYPE_F16: {
            const uint16_t * src = reinterpret_cast<const uint16_t *>(raw.data());
            for (int64_t i = 0; i < n; ++i) out[i] = ggml_fp16_to_fp32(src[i]);
            return out;
        }
        default: {
            const auto * traits = ggml_get_type_traits(t->type);
            GGML_ASSERT(traits && traits->to_float && "unsupported tensor type for F32 readout");
            traits->to_float(raw.data(), out.data(), n);
            return out;
        }
    }
}

static llama_token argmax_logits(const float * logits, int64_t n) {
    int64_t best = 0;
    float   bestv = logits[0];
    for (int64_t i = 1; i < n; ++i) {
        if (logits[i] > bestv) { bestv = logits[i]; best = i; }
    }
    return (llama_token) best;
}

// Pad/copy a [head_dim, n_head_kv, n_valid] cache slab into the assistant's
// [head_dim, n_head_kv, kv_seq_len] input, leaving positions >= n_valid as 0.
// The attention mask (asst_kq_mask) blocks softmax from looking at the zeros.
static void pack_kv_into(std::vector<float> & dst, const std::vector<float> & src,
                         int64_t head_dim, int64_t n_kv, int64_t n_valid, int64_t kv_seq_len) {
    dst.assign((size_t) head_dim * n_kv * kv_seq_len, 0.0f);
    const int64_t to_copy = std::min<int64_t>(n_valid, kv_seq_len);
    std::memcpy(dst.data(), src.data(), (size_t) head_dim * n_kv * to_copy * sizeof(float));
}

struct stats_t {
    int total_drafted = 0;
    int total_accepted = 0;
    int total_iters = 0;
    int total_emitted = 0;
};

int main(int argc, char ** argv) {
    std::string backbone_path;
    std::string assistant_path;
    std::string prompt = "The capital of France is";
    int  n_predict = 32;
    int  n_draft   = 4;     // assistant steps per iteration
    bool no_mtp    = false; // baseline: greedy backbone-only loop (no drafter, no state capture)

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "-mb"      && i + 1 < argc) backbone_path  = argv[++i];
        else if (a == "-md"      && i + 1 < argc) assistant_path = argv[++i];
        else if (a == "-p"       && i + 1 < argc) prompt         = argv[++i];
        else if (a == "-n"       && i + 1 < argc) n_predict      = std::atoi(argv[++i]);
        else if (a == "-k"       && i + 1 < argc) n_draft        = std::atoi(argv[++i]);
        else if (a == "--no-mtp")                  no_mtp         = true;
    }
    if (backbone_path.empty() || (!no_mtp && assistant_path.empty())) {
        fprintf(stderr,
            "usage: %s -mb <backbone.gguf> -md <assistant.gguf> [-p \"prompt\"] [-n N] [-k DRAFT]\n"
            "       %s -mb <backbone.gguf> --no-mtp [-p \"prompt\"] [-n N]\n",
            argv[0], argv[0]);
        return 1;
    }

    ggml_backend_load_all();
    llama_backend_init();
    llama_log_set([](ggml_log_level lvl, const char * text, void *) {
        if (lvl >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
    }, nullptr);

    // ---- Load models ----
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99; // Metal: offload all layers to GPU
    llama_model * model_bb = llama_model_load_from_file(backbone_path.c_str(),  mparams);
    if (!model_bb) { fprintf(stderr, "failed to load backbone\n"); return 1; }
    llama_model * model_dr = nullptr;
    if (!no_mtp) {
        model_dr = llama_model_load_from_file(assistant_path.c_str(), mparams);
        if (!model_dr) { fprintf(stderr, "failed to load assistant\n"); return 1; }
    }

    const auto * vocab_bb = llama_model_get_vocab(model_bb);
    if (!no_mtp) {
        const auto * vocab_dr = llama_model_get_vocab(model_dr);
        if (llama_vocab_n_tokens(vocab_bb) != llama_vocab_n_tokens(vocab_dr)) {
            fprintf(stderr, "vocab size mismatch\n");
            return 1;
        }
    }
    const int64_t n_vocab    = llama_vocab_n_tokens(vocab_bb);
    const int64_t n_embd_bb  = llama_model_n_embd(model_bb);

    // ---- Tokenize prompt ----
    std::vector<llama_token> tokens(prompt.size() + 8);
    int n_tok = llama_tokenize(vocab_bb, prompt.c_str(), (int)prompt.size(),
                                tokens.data(), (int)tokens.size(), true, true);
    if (n_tok < 0) {
        tokens.resize(-n_tok);
        n_tok = llama_tokenize(vocab_bb, prompt.c_str(), (int)prompt.size(),
                                tokens.data(), (int)tokens.size(), true, true);
    }
    tokens.resize(n_tok);

    // ---- Contexts ----
    const int n_ctx = std::max(n_tok + n_predict + 16, 256);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = n_ctx;
    cparams.n_batch   = n_ctx;
    cparams.n_ubatch  = n_ctx;
    cparams.no_perf   = true;

    llama_context * ctx_bb = llama_init_from_model(model_bb, cparams);
    if (!ctx_bb) { fprintf(stderr, "ctx_bb init failed\n"); return 1; }

    llama_context * ctx_dr = nullptr;
    if (!no_mtp) {
        cparams.n_batch  = 1;
        cparams.n_ubatch = 1;
        ctx_dr = llama_init_from_model(model_dr, cparams);
        if (!ctx_dr) { fprintf(stderr, "ctx_dr init failed\n"); return 1; }
    }

    // ---- Initial prompt decode on backbone ----
    {
        llama_batch b = llama_batch_get_one(tokens.data(), n_tok);
        if (llama_decode(ctx_bb, b) != 0) { fprintf(stderr, "backbone prompt decode failed\n"); return 1; }
    }

    auto * mem_bb = llama_get_memory(ctx_bb);
    auto * mem_dr = ctx_dr ? llama_get_memory(ctx_dr) : nullptr;
    (void) mem_dr;

    llama_pos pos_bb = n_tok; // next position to decode on the backbone

    ggml_tensor * bb_tok_embd = llama_model_get_tensor(model_bb, "token_embd.weight");
    if (!bb_tok_embd) { fprintf(stderr, "backbone has no token_embd.weight\n"); return 1; }

    // First confirmed token comes from sampling backbone's logits at the
    // last prompt position. This is the seed for the drafting loop.
    llama_token last_id = argmax_logits(llama_get_logits_ith(ctx_bb, n_tok - 1), n_vocab);

    auto print_tok = [&](llama_token t) {
        char buf[256] = {};
        int n = llama_token_to_piece(vocab_bb, t, buf, sizeof(buf) - 1, 0, false);
        if (n > 0) {
            fwrite(buf, 1, n, stdout);
            fflush(stdout);
        }
    };

    fputs(prompt.c_str(), stdout);
    print_tok(last_id);

    stats_t stats;

    auto is_eog = [&](llama_token t) {
        return llama_vocab_is_eog(vocab_bb, t);
    };

    if (no_mtp) {
        // Baseline path: greedy backbone-only autoregressive loop. No drafter,
        // no state capture - timing is purely backbone token-by-token decode.
        double t0 = ggml_time_us() / 1e6;
        while (stats.total_emitted < n_predict && !is_eog(last_id)) {
            llama_batch step = llama_batch_init(1, 0, 1);
            step.token[0]    = last_id;
            step.pos[0]      = pos_bb;
            step.n_seq_id[0] = 1;
            step.seq_id[0][0]= 0;
            step.logits[0]   = 1;
            step.n_tokens    = 1;
            if (llama_decode(ctx_bb, step) != 0) {
                fprintf(stderr, "backbone step decode failed at pos %d\n", (int) pos_bb);
                llama_batch_free(step);
                return 1;
            }
            llama_batch_free(step);
            pos_bb++;
            stats.total_emitted++;
            last_id = argmax_logits(llama_get_logits_ith(ctx_bb, 0), n_vocab);
            if (stats.total_emitted < n_predict) print_tok(last_id);
        }
        fputc('\n', stdout);
        double t1 = ggml_time_us() / 1e6;
        fprintf(stderr, "\n--- stats ---\n");
        fprintf(stderr, "mode          : baseline (no MTP)\n");
        fprintf(stderr, "emitted tokens: %d\n", stats.total_emitted);
        fprintf(stderr, "wall seconds  : %.3f\n", t1 - t0);
        fprintf(stderr, "tokens/sec    : %.2f\n", stats.total_emitted / (t1 - t0));
        llama_free(ctx_bb);
        llama_model_free(model_bb);
        llama_backend_free();
        return 0;
    }

    // Warm the assistant graph (so llama_get_graph_tensor returns real pointers).
    {
        llama_batch warm = llama_batch_init(1, 0, 1);
        warm.token[0]    = 0;
        warm.pos[0]      = 0;
        warm.n_seq_id[0] = 1;
        warm.seq_id[0][0]= 0;
        warm.logits[0]   = 1;
        warm.n_tokens    = 1;
        if (llama_decode(ctx_dr, warm) != 0) {
            fprintf(stderr, "assistant warm-up decode failed\n");
            return 1;
        }
        llama_batch_free(warm);
    }

    // Identify the assistant's K/V buffer dims from a single graph lookup.
    ggml_tensor * dr_K_swa_t  = llama_get_graph_tensor(ctx_dr, "asst_kv_K_swa");
    ggml_tensor * dr_K_full_t = llama_get_graph_tensor(ctx_dr, "asst_kv_K_full");
    ggml_tensor * dr_kq_mask  = llama_get_graph_tensor(ctx_dr, "asst_kq_mask");
    if (!dr_K_swa_t || !dr_K_full_t || !dr_kq_mask) {
        fprintf(stderr, "assistant did not expose all integration tensors\n"); return 1;
    }
    const int64_t head_dim_swa   = dr_K_swa_t->ne[0];
    const int64_t n_kv_swa       = dr_K_swa_t->ne[1];
    const int64_t head_dim_full  = dr_K_full_t->ne[0];
    const int64_t n_kv_full      = dr_K_full_t->ne[1];
    const int64_t kv_seq_len     = dr_K_swa_t->ne[2];
    GGML_ASSERT(kv_seq_len == dr_K_full_t->ne[2]);

    (void) head_dim_swa; (void) head_dim_full; // captured indirectly via dims above

    // Persistent buffers reused across draft iterations.
    std::vector<float> bufK_swa, bufV_swa, bufK_full, bufV_full;
    std::vector<float> h_seed(n_embd_bb), tok_embd_row(n_embd_bb);

    // ---- Main speculative loop ----
    double mtp_t0 = ggml_time_us() / 1e6;
    while (stats.total_emitted < n_predict && !is_eog(last_id)) {
        // (1) Decode the just-sampled token on the backbone to advance state to
        //     position pos_bb. After this decode, pos_bb -> pos_bb + 1.
        {
            llama_batch step = llama_batch_init(1, 0, 1);
            step.token[0]    = last_id;
            step.pos[0]      = pos_bb;
            step.n_seq_id[0] = 1;
            step.seq_id[0][0]= 0;
            step.logits[0]   = 1;
            step.n_tokens    = 1;
            if (llama_decode(ctx_bb, step) != 0) {
                fprintf(stderr, "backbone step decode failed at pos %d\n", (int) pos_bb);
                llama_batch_free(step);
                return 1;
            }
            llama_batch_free(step);
        }
        pos_bb++;
        stats.total_emitted++;
        stats.total_iters++;

        if (stats.total_emitted >= n_predict || is_eog(last_id)) break;

        // (2) Capture backbone state for drafting. The assistant's HF reference
        //     reads `last_hidden_state` (post-norm output of the backbone), so
        //     we use backbone_h_post_norm here rather than the pre-norm slot.
        ggml_tensor * bb_h_post_norm = llama_get_graph_tensor(ctx_bb, "backbone_h_post_norm");
        ggml_tensor * bb_K_swa       = llama_get_graph_tensor(ctx_bb, "backbone_last_K_swa");
        ggml_tensor * bb_V_swa       = llama_get_graph_tensor(ctx_bb, "backbone_last_V_swa");
        ggml_tensor * bb_K_full      = llama_get_graph_tensor(ctx_bb, "backbone_last_K_full");
        ggml_tensor * bb_V_full      = llama_get_graph_tensor(ctx_bb, "backbone_last_V_full");
        if (!bb_h_post_norm || !bb_K_swa || !bb_V_swa || !bb_K_full || !bb_V_full) {
            fprintf(stderr, "backbone did not expose integration tensors\n"); return 1;
        }
        llama_synchronize(ctx_bb);

        // bb_h_post_norm is [n_embd, n_outputs]. For this single-token decode
        // n_outputs == 1 so the buffer is exactly n_embd floats.
        {
            std::vector<float> h_all = read_tensor_f32(bb_h_post_norm);
            const int64_t rows = bb_h_post_norm->ne[0];
            h_seed.assign(h_all.end() - rows, h_all.end());
        }

        const int64_t valid_kv = pos_bb; // tokens 0..pos_bb-1 are cached

        {
            std::vector<float> raw = read_tensor_f32(bb_K_swa);
            pack_kv_into(bufK_swa, raw, bb_K_swa->ne[0], bb_K_swa->ne[1], bb_K_swa->ne[2], kv_seq_len);
        }
        {
            std::vector<float> raw = read_tensor_f32(bb_V_swa);
            pack_kv_into(bufV_swa, raw, bb_V_swa->ne[0], bb_V_swa->ne[1], bb_V_swa->ne[2], kv_seq_len);
        }
        {
            std::vector<float> raw = read_tensor_f32(bb_K_full);
            pack_kv_into(bufK_full, raw, bb_K_full->ne[0], bb_K_full->ne[1], bb_K_full->ne[2], kv_seq_len);
        }
        {
            std::vector<float> raw = read_tensor_f32(bb_V_full);
            pack_kv_into(bufV_full, raw, bb_V_full->ne[0], bb_V_full->ne[1], bb_V_full->ne[2], kv_seq_len);
        }

        // (3) Draft n_draft tokens with the assistant.
        std::vector<llama_token> drafts;
        llama_token prev_id = last_id;

        // DIAG: on iter 1, dump the captured K/V/h to /tmp so we can replay
        // them through llama-gemma4-mtp-diag and compare to HF.
        if (stats.total_iters == 1) {
            auto dump = [](const char * path, const std::vector<float> & v) {
                FILE * f = std::fopen(path, "wb");
                if (f) { std::fwrite(v.data(), sizeof(float), v.size(), f); std::fclose(f); }
            };
            // Slice K/V to the valid prefix only (so diag can pack with SEQ=valid_kv).
            const size_t s_swa  = (size_t)(bb_K_swa->ne[0] * bb_K_swa->ne[1] * valid_kv);
            const size_t s_full = (size_t)(bb_K_full->ne[0] * bb_K_full->ne[1] * valid_kv);
            dump("/tmp/gemma4_real_h_seed.bin",   h_seed);
            dump("/tmp/gemma4_real_K_swa.bin",   std::vector<float>(bufK_swa.begin(),  bufK_swa.begin()  + s_swa));
            dump("/tmp/gemma4_real_V_swa.bin",   std::vector<float>(bufV_swa.begin(),  bufV_swa.begin()  + s_swa));
            dump("/tmp/gemma4_real_K_full.bin",  std::vector<float>(bufK_full.begin(), bufK_full.begin() + s_full));
            dump("/tmp/gemma4_real_V_full.bin",  std::vector<float>(bufV_full.begin(), bufV_full.begin() + s_full));
            fprintf(stderr, "[diag] dumped real backbone state to /tmp/gemma4_real_*.bin (valid_kv=%lld)\n",
                    (long long) valid_kv);

            // Also dump the current-step Kcur/Vcur (post-RoPE, pre-cache-write) so
            // we can isolate "K computation" from "K-cache read" correctness.
            ggml_tensor * bb_Kcur_swa  = llama_get_graph_tensor(ctx_bb, "backbone_Kcur_swa");
            ggml_tensor * bb_Kcur_full = llama_get_graph_tensor(ctx_bb, "backbone_Kcur_full");
            ggml_tensor * bb_Vcur_swa  = llama_get_graph_tensor(ctx_bb, "backbone_Vcur_swa");
            ggml_tensor * bb_Vcur_full = llama_get_graph_tensor(ctx_bb, "backbone_Vcur_full");
            if (bb_Kcur_swa)  dump("/tmp/gemma4_real_Kcur_swa.bin",  read_tensor_f32(bb_Kcur_swa));
            if (bb_Kcur_full) dump("/tmp/gemma4_real_Kcur_full.bin", read_tensor_f32(bb_Kcur_full));
            if (bb_Vcur_swa)  dump("/tmp/gemma4_real_Vcur_swa.bin",  read_tensor_f32(bb_Vcur_swa));
            if (bb_Vcur_full) dump("/tmp/gemma4_real_Vcur_full.bin", read_tensor_f32(bb_Vcur_full));
            fprintf(stderr, "[diag] dumped Kcur/Vcur sizes: Kcur_swa=%lld Kcur_full=%lld\n",
                bb_Kcur_swa ? (long long)ggml_nelements(bb_Kcur_swa) : -1,
                bb_Kcur_full ? (long long)ggml_nelements(bb_Kcur_full) : -1);
        }

        for (int step_i = 0; step_i < n_draft && (stats.total_emitted + (int) drafts.size()) < n_predict; ++step_i) {
            // The drafter reuses the same RoPE position for every step (HF
            // semantics), so we have to wipe the assistant's toy memory between
            // steps - otherwise the batch validator rejects "going backwards"
            // when step_i > 0 lands on the same position as step_i - 1.
            llama_memory_seq_rm(mem_dr, 0, -1, -1);

            // DIAG: also dump tok_embd_in for step 0.
            if (stats.total_iters == 1 && step_i == 0) {
                std::vector<float> embd_for_dump;
                if (read_row_f32(bb_tok_embd, prev_id, n_embd_bb, embd_for_dump)) {
                    FILE * f = std::fopen("/tmp/gemma4_real_tok_embd.bin", "wb");
                    if (f) { std::fwrite(embd_for_dump.data(), sizeof(float), embd_for_dump.size(), f); std::fclose(f); }
                    fprintf(stderr, "[diag] dumped tok_embd_in (token=%d)\n", prev_id);
                }
            }

            std::vector<float> embd_row;
            if (!read_row_f32(bb_tok_embd, prev_id, n_embd_bb, embd_row)) {
                fprintf(stderr, "could not read tok_embd row %d\n", prev_id);
                return 1;
            }
            // Gemma scales raw embeddings by sqrt(hidden_size) before the first
            // transformer layer; HF's assistant gets that *scaled* embedding via
            // bb.get_input_embeddings(). GGUF stores the raw row, so apply the
            // same multiplier here.
            {
                const float embd_scale = std::sqrt((float) n_embd_bb);
                for (float & x : embd_row) x *= embd_scale;
            }

            // Build the attention mask once (per draft step) so positions >= valid_kv
            // contribute -INF to the softmax. asst_kq_mask is [kv_seq_len, 1].
            {
                std::vector<float> mask(kv_seq_len, 0.0f);
                for (int64_t k = valid_kv; k < kv_seq_len; ++k) mask[k] = -INFINITY;
                ggml_backend_tensor_set(dr_kq_mask, mask.data(), 0, mask.size() * sizeof(float));
            }

            int rc = llama_set_assistant_inputs(ctx_dr,
                h_seed.data(), embd_row.data(),
                bufK_swa.data(),  (int64_t) bufK_swa.size(),
                bufV_swa.data(),  (int64_t) bufV_swa.size(),
                bufK_full.data(), (int64_t) bufK_full.size(),
                bufV_full.data(), (int64_t) bufV_full.size(),
                n_embd_bb, head_dim_swa, head_dim_full,
                n_kv_swa, n_kv_full, kv_seq_len, /*n_tokens=*/ 1);
            if (rc != 0) {
                fprintf(stderr, "llama_set_assistant_inputs failed: %d\n", rc);
                return 1;
            }

            // HF SinglePositionMultiTokenCandidateGenerator (line 1370 of
            // transformers/generation/candidate_generator.py) sets
            //   position_ids = [[input_ids.shape[1] - 1]]
            // and reuses the SAME position for every draft step. The draft loop
            // does not advance the RoPE position - each step uses the position
            // of the last validated token. (Because the drafter has no K/V of
            // its own, every step is conceptually predicting "what comes next
            // given the same encoder state".)
            llama_batch dstep = llama_batch_init(1, 0, 1);
            dstep.token[0]    = prev_id; // unused by the graph but keeps the batch valid
            dstep.pos[0]      = (llama_pos)(pos_bb - 1);
            dstep.n_seq_id[0] = 1;
            dstep.seq_id[0][0]= 0;
            dstep.logits[0]   = 1;
            dstep.n_tokens    = 1;
            if (llama_decode(ctx_dr, dstep) != 0) {
                fprintf(stderr, "assistant decode failed at draft step %d\n", step_i);
                llama_batch_free(dstep);
                break;
            }
            llama_batch_free(dstep);

            llama_token d = argmax_logits(llama_get_logits_ith(ctx_dr, 0), n_vocab);
            drafts.push_back(d);
            stats.total_drafted++;

            if (is_eog(d)) break;

            // Seed the next draft step with the assistant's own post-projected h.
            ggml_tensor * dr_h_pre_norm = llama_get_graph_tensor(ctx_dr, "asst_h_pre_norm");
            if (dr_h_pre_norm != nullptr && (int64_t) h_seed.size() == ggml_nelements(dr_h_pre_norm)) {
                ggml_backend_tensor_get(dr_h_pre_norm, h_seed.data(), 0, h_seed.size() * sizeof(float));
            }
            prev_id = d;
        }

        if (drafts.empty()) {
            // Couldn't draft anything. Fall through and re-sample the next
            // backbone-only token from the seed decode we just did.
            last_id = argmax_logits(llama_get_logits_ith(ctx_bb, 0), n_vocab);
            print_tok(last_id);
            stats.total_emitted++;
            continue;
        }

        // Snapshot backbone's "would-have-been-next" prediction BEFORE the
        // verify decode overwrites the logits buffer. This is what drafts[0]
        // must match for lossless acceptance.
        llama_token expected = argmax_logits(llama_get_logits_ith(ctx_bb, 0), n_vocab);

        // (4) Verify with the backbone in a single batch decode at positions
        //     pos_bb .. pos_bb + drafts.size() - 1.
        const int D = (int) drafts.size();
        llama_batch vbatch = llama_batch_init(D, 0, 1);
        vbatch.n_tokens = D;
        for (int i = 0; i < D; ++i) {
            vbatch.token[i]    = drafts[i];
            vbatch.pos[i]      = pos_bb + i;
            vbatch.n_seq_id[i] = 1;
            vbatch.seq_id[i][0]= 0;
            vbatch.logits[i]   = 1;
        }
        if (llama_decode(ctx_bb, vbatch) != 0) {
            fprintf(stderr, "backbone verify decode failed (D=%d, pos=%d)\n", D, (int) pos_bb);
            llama_batch_free(vbatch);
            return 1;
        }
        llama_batch_free(vbatch);

        // (5) Greedy losslessness rule: accept drafts[i] iff it equals the
        //     backbone's argmax at the previous position. The first draft is
        //     checked against `expected` (captured above); subsequent ones
        //     against the verify-batch logits.
        int n_accept = 0;
        for (int i = 0; i < D; ++i) {
            if (drafts[i] == expected) {
                n_accept = i + 1;
                if (i + 1 < D) {
                    expected = argmax_logits(llama_get_logits_ith(ctx_bb, i), n_vocab);
                }
            } else {
                break;
            }
        }
        // If everything matched, the replacement is the bonus from logits[D-1].
        if (n_accept == D) {
            expected = argmax_logits(llama_get_logits_ith(ctx_bb, D - 1), n_vocab);
        }

        for (int j = 0; j < n_accept; ++j) {
            print_tok(drafts[j]);
            stats.total_emitted++;
            stats.total_accepted++;
            if (stats.total_emitted >= n_predict) break;
        }
        if (stats.total_emitted < n_predict) {
            print_tok(expected);
            stats.total_emitted++;
        }
        last_id = expected;

        // (6) Trim cache. Backbone cache now spans pos_bb + D tokens (we wrote
        //     all D drafts). Keep just the accepted prefix; the next iteration
        //     will decode `last_id` at position pos_bb + n_accept.
        const llama_pos keep_until = pos_bb + n_accept;
        if (keep_until < pos_bb + D) {
            llama_memory_seq_rm(mem_bb, /*seq=*/ 0, /*p0=*/ keep_until, /*p1=*/ -1);
        }
        pos_bb = keep_until;
    }

    fputc('\n', stdout);
    double mtp_t1 = ggml_time_us() / 1e6;

    fprintf(stderr, "\n--- stats ---\n");
    fprintf(stderr, "mode          : MTP (k=%d)\n", n_draft);
    fprintf(stderr, "iterations    : %d\n", stats.total_iters);
    fprintf(stderr, "drafted total : %d\n", stats.total_drafted);
    fprintf(stderr, "accepted total: %d\n", stats.total_accepted);
    if (stats.total_drafted > 0) {
        fprintf(stderr, "acceptance    : %.1f%%\n",
                100.0 * stats.total_accepted / stats.total_drafted);
    }
    fprintf(stderr, "emitted tokens: %d\n", stats.total_emitted);
    fprintf(stderr, "wall seconds  : %.3f\n", mtp_t1 - mtp_t0);
    fprintf(stderr, "tokens/sec    : %.2f\n", stats.total_emitted / (mtp_t1 - mtp_t0));

    llama_free(ctx_dr);
    llama_free(ctx_bb);
    llama_model_free(model_dr);
    llama_model_free(model_bb);
    llama_backend_free();
    return 0;
}
