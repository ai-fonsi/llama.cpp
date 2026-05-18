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

// Read an entire tensor as F32 (dequantising on the fly). Used only for the
// h_pre_norm/h_post_norm tensors which are small (a handful of n_embd floats).
// Allocates per call - acceptable because these reads are off the hot path.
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

// Read a backbone K/V cache view (shape [head_dim, n_kv, n_valid] in F16/BF16)
// straight into `dst` as F16 bytes. No dequant, no zero-padding -
// asst_kq_mask blanks the trailing positions in softmax.
//
// If the source is already F16, copies bytes 1:1. If BF16, narrows to F16
// (Gemma 4 caches are F16 by default but other configs may differ). If F32,
// down-casts to F16 (slow path - we expect F16 in normal use).
//
// Returns the number of valid bytes written into dst.
static size_t read_kv_raw_f16(ggml_tensor * t, std::vector<uint8_t> & dst) {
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

    // Non-F16 source: read raw, convert to F16 in dst. Allocates a scratch
    // sized to the source tensor. Hot path expects F16 so this is rare.
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    dst.resize(out_bytes);
    uint16_t * out = reinterpret_cast<uint16_t *>(dst.data());

    switch (t->type) {
        case GGML_TYPE_F32: {
            const float * src = reinterpret_cast<const float *>(raw.data());
            for (size_t i = 0; i < n_elem; ++i) out[i] = ggml_fp32_to_fp16(src[i]);
            return out_bytes;
        }
        case GGML_TYPE_BF16: {
            const uint16_t * src = reinterpret_cast<const uint16_t *>(raw.data());
            for (size_t i = 0; i < n_elem; ++i) out[i] = ggml_fp32_to_fp16(bf16_to_f32(src[i]));
            return out_bytes;
        }
        default: {
            const auto * traits = ggml_get_type_traits(t->type);
            GGML_ASSERT(traits && traits->to_float && "unsupported tensor type for K/V readout");
            std::vector<float> tmp(n_elem);
            traits->to_float(raw.data(), tmp.data(), n_elem);
            for (size_t i = 0; i < n_elem; ++i) out[i] = ggml_fp32_to_fp16(tmp[i]);
            return out_bytes;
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

struct stats_t {
    int total_drafted = 0;
    int total_accepted = 0;
    int total_iters = 0;
    int total_emitted = 0;

    // Per-iteration timing breakdown (microseconds, summed across all iters).
    int64_t us_step     = 0; // baseline-only: backbone single-token decode
    int64_t us_combined = 0; // MTP: backbone combined step+verify decode (k+1 tokens/iter)
    int64_t us_capture  = 0; // GPU->CPU readback of h + K/V cache views
    int64_t us_upload   = 0; // CPU->GPU upload of assistant inputs (per drafter step)
    int64_t us_draft    = 0; // assistant decodes (per drafter step)
};

int main(int argc, char ** argv) {
    std::string backbone_path;
    std::string assistant_path;
    std::string prompt = "The capital of France is";
    int  n_predict = 32;
    int  n_draft   = 4;     // assistant steps per iteration
    bool no_mtp    = false; // baseline: greedy backbone-only loop (no drafter, no state capture)
    std::string ctk_str = "f16"; // backbone K-cache type
    std::string ctv_str = "f16"; // backbone V-cache type

    auto parse_cache_type = [](const std::string & s) -> ggml_type {
        if (s == "f32")    return GGML_TYPE_F32;
        if (s == "f16")    return GGML_TYPE_F16;
        if (s == "bf16")   return GGML_TYPE_BF16;
        if (s == "q8_0")   return GGML_TYPE_Q8_0;
        if (s == "q5_0")   return GGML_TYPE_Q5_0;
        if (s == "q5_1")   return GGML_TYPE_Q5_1;
        if (s == "q4_0")   return GGML_TYPE_Q4_0;
        if (s == "q4_1")   return GGML_TYPE_Q4_1;
        fprintf(stderr, "unknown cache type: %s\n", s.c_str());
        return GGML_TYPE_F16;
    };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "-mb"      && i + 1 < argc) backbone_path  = argv[++i];
        else if (a == "-md"      && i + 1 < argc) assistant_path = argv[++i];
        else if (a == "-p"       && i + 1 < argc) prompt         = argv[++i];
        else if (a == "-n"       && i + 1 < argc) n_predict      = std::atoi(argv[++i]);
        else if (a == "-k"       && i + 1 < argc) n_draft        = std::atoi(argv[++i]);
        else if (a == "-ctk"     && i + 1 < argc) ctk_str        = argv[++i];
        else if (a == "-ctv"     && i + 1 < argc) ctv_str        = argv[++i];
        else if (a == "--no-mtp")                  no_mtp         = true;
    }
    const ggml_type ctk = parse_cache_type(ctk_str);
    const ggml_type ctv = parse_cache_type(ctv_str);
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
    // For backbone, n_batch must cover the prompt prefill ubatch; n_ubatch
    // controls how Metal slices each decode call. Combined step+verify uses
    // batches of at most n_draft + 1 (small - 2..5), but the prompt is one
    // large ubatch. Keep n_batch == n_ctx so prefill fits; use a smaller
    // n_ubatch so steady-state decodes can pick smaller-batch Metal kernels
    // (Q4_K GEMM scales poorly with batch on M2 Max).
    cparams.n_batch   = n_ctx;
    cparams.n_ubatch  = std::max(n_draft + 1, 32);
    cparams.no_perf   = true;
    cparams.type_k    = ctk; // backbone K cache dtype
    cparams.type_v    = ctv; // backbone V cache dtype

    llama_context * ctx_bb = llama_init_from_model(model_bb, cparams);
    if (!ctx_bb) { fprintf(stderr, "ctx_bb init failed\n"); return 1; }

    llama_context * ctx_dr = nullptr;
    if (!no_mtp) {
        cparams.n_batch  = 1;
        cparams.n_ubatch = 1;
        // EXPERIMENT (kept disabled by default): set this to n_draft to fuse
        // all chained drafter forwards into one Metal submission. The
        // assistant graph supports it (see gemma4_assistant.cpp drafter_step
        // lambda + backbone_tok_embd input), and acceptance is preserved
        // via in-graph argmax + get_rows(backbone_tok_embd). However on
        // M2 Max the in-graph get_rows over the 262K-vocab embedding table
        // costs ~14 ms per chained step - more than the ~2.3 ms launch
        // latency we save by collapsing k decodes into one. Net regression
        // (~35% slowdown at k=4). Re-enable when there's a faster
        // argmax+gather path or a smaller embedding representation.
        cparams.n_assistant_draft_chain = 1;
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

    // When fused-chain drafting is enabled (cparams.n_assistant_draft_chain > 1
    // at context creation), upload the backbone's token embedding table to
    // the assistant context so the chained graph can compute per-step
    // tok_embd_in feedback in-graph. Done once after context creation.
    // Currently disabled (see ctx_dr init above) - upload would waste 1.34GB
    // of unified memory.
    if (ctx_dr != nullptr && cparams.n_assistant_draft_chain > 1) {
        const int64_t n_vocab_bb = bb_tok_embd->ne[1];
        const size_t  n_elem     = (size_t) n_embd_bb * n_vocab_bb;
        std::vector<float> tmp_f32(n_elem);
        if (bb_tok_embd->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(bb_tok_embd, tmp_f32.data(), 0, n_elem * sizeof(float));
        } else if (bb_tok_embd->type == GGML_TYPE_F16) {
            std::vector<uint16_t> tmp_f16(n_elem);
            ggml_backend_tensor_get(bb_tok_embd, tmp_f16.data(), 0, n_elem * sizeof(uint16_t));
            for (size_t i = 0; i < n_elem; ++i) tmp_f32[i] = ggml_fp16_to_fp32(tmp_f16[i]);
        } else {
            const auto * traits = ggml_get_type_traits(bb_tok_embd->type);
            GGML_ASSERT(traits && traits->to_float &&
                "backbone tok_embd type has no to_float dequantiser");
            std::vector<uint8_t> raw(ggml_nbytes(bb_tok_embd));
            ggml_backend_tensor_get(bb_tok_embd, raw.data(), 0, raw.size());
            // Dequant row-by-row (some quant types require per-row alignment).
            for (int64_t row = 0; row < n_vocab_bb; ++row) {
                const size_t row_bytes = ggml_row_size(bb_tok_embd->type, n_embd_bb);
                traits->to_float(raw.data() + row * row_bytes,
                                 tmp_f32.data() + row * n_embd_bb, n_embd_bb);
            }
        }
        // Re-encode to F16 (matches the assistant's t_backbone_tok_embd dtype).
        std::vector<uint16_t> tok_embd_f16(n_elem);
        for (size_t i = 0; i < n_elem; ++i) tok_embd_f16[i] = ggml_fp32_to_fp16(tmp_f32[i]);
        const size_t bytes = n_elem * sizeof(uint16_t);
        int rc = llama_assistant_set_backbone_tok_embd(ctx_dr, tok_embd_f16.data(), bytes, n_vocab_bb);
        if (rc != 0) {
            fprintf(stderr, "llama_assistant_set_backbone_tok_embd failed: %d\n", rc);
            return 1;
        }
        fprintf(stderr, "[mtp] uploaded backbone tok_embd table (%.1f MB F16) for fused-chain feedback\n",
                bytes / (1024.0 * 1024.0));
    }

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
    const int64_t kv_seq_len = dr_K_swa_t->ne[2];
    GGML_ASSERT(kv_seq_len == dr_K_full_t->ne[2]);

    // Persistent F16-byte staging for K/V cache views. Sized once to the
    // largest K/V tensor and reused thereafter. Holds the valid prefix only;
    // asst_kq_mask blanks the trailing positions in softmax.
    std::vector<uint8_t> bufK_swa, bufV_swa, bufK_full, bufV_full;
    std::vector<float>   h_seed(n_embd_bb), tok_embd_row(n_embd_bb);

    // Named backbone tensors are stable for the lifetime of the context's
    // graph reuse - look them up once after the warmup decode rather than
    // walking the graph node list every iteration.
    ggml_tensor * bb_h_post_norm = nullptr;
    ggml_tensor * bb_K_swa = nullptr, * bb_V_swa = nullptr;
    ggml_tensor * bb_K_full = nullptr, * bb_V_full = nullptr;

    // ---- Main speculative loop (combined step+verify + Option B drafter warmup) ----
    //
    // Each iter combines what used to be two backbone decodes (single-token
    // "step" + multi-token "verify") into ONE combined batch:
    //     [last_id_pending, drafts_prev[0..D-1]] at positions [p, p+1, ..., p+D]
    // The previous iter's bonus becomes this iter's leading "step" token,
    // eliminating one Metal command-buffer submission per iter (~18-35 ms
    // depending on backbone quant).
    //
    // The drafter still wants h_seed at the position of bonus (last decoded
    // token from the drafter's perspective), but bonus isn't in the cache
    // yet - it'll be decoded as the leading token of the *next* combined
    // batch. To bridge this, run a "warmup" drafter step at the last
    // accepted position (h is real, from row n_accept of combined's
    // h_post_norm output); the warmup's prediction is discarded (it's for
    // bonus's position - we already have bonus), but its h_pre_norm output
    // is the drafter's estimate of h at bonus's position, which seeds the
    // k real drafter steps. Cost: +1 drafter call per iter (~2.4 ms).
    //
    // Lossless verification works exactly as before: drafts[i] vs
    // argmax(logits[i]) for i in 0..D-1, bonus = argmax(logits[n_accept]).
    // The "step's logits[0]" / "verify's logits[i]" split in the previous
    // implementation is gone - it's all one logits buffer now.

    std::vector<llama_token> drafts_pending; // empty on bootstrap iter
    llama_token last_id_pending = last_id;
    const float embd_scale = std::sqrt((float) n_embd_bb);

    double mtp_t0 = ggml_time_us() / 1e6;
    while (stats.total_emitted < n_predict && !is_eog(last_id_pending)) {
        // (1) Combined step+verify decode
        const int D = (int) drafts_pending.size();
        const int M = 1 + D;

        const int64_t t_co_0 = ggml_time_us();
        llama_batch cbatch = llama_batch_init(M, 0, 1);
        cbatch.n_tokens = M;
        cbatch.token[0]    = last_id_pending;
        cbatch.pos[0]      = pos_bb;
        cbatch.n_seq_id[0] = 1;
        cbatch.seq_id[0][0]= 0;
        cbatch.logits[0]   = 1;
        for (int i = 0; i < D; ++i) {
            cbatch.token[1 + i]    = drafts_pending[i];
            cbatch.pos[1 + i]      = pos_bb + 1 + i;
            cbatch.n_seq_id[1 + i] = 1;
            cbatch.seq_id[1 + i][0]= 0;
            cbatch.logits[1 + i]   = 1;
        }
        if (llama_decode(ctx_bb, cbatch) != 0) {
            fprintf(stderr, "backbone combined decode failed (M=%d, pos=%d)\n", M, (int) pos_bb);
            llama_batch_free(cbatch);
            return 1;
        }
        llama_synchronize(ctx_bb);
        stats.us_combined += ggml_time_us() - t_co_0;
        llama_batch_free(cbatch);
        stats.total_iters++;

        // (2) Acceptance: drafts[i] vs backbone's prediction at row i.
        int n_accept = 0;
        for (int i = 0; i < D; ++i) {
            llama_token pred_i = argmax_logits(llama_get_logits_ith(ctx_bb, i), n_vocab);
            if (drafts_pending[i] == pred_i) {
                n_accept = i + 1;
            } else {
                break;
            }
        }
        // Bonus = backbone's prediction at row n_accept (pred for pos_bb+n_accept+1).
        llama_token bonus = argmax_logits(llama_get_logits_ith(ctx_bb, n_accept), n_vocab);

        // (3) Emit: accepted drafts + bonus. (last_id_pending was already
        // printed at the previous iter's end as that iter's bonus, or as
        // the initial seed before the loop — don't count it here, otherwise
        // the loop terminates too early and tokens/sec is inflated by ~2x.)
        bool stop = false;
        for (int j = 0; j < n_accept && stats.total_emitted < n_predict; ++j) {
            print_tok(drafts_pending[j]);
            stats.total_emitted++;
            stats.total_accepted++;
            if (is_eog(drafts_pending[j])) { stop = true; break; }
        }
        if (!stop && stats.total_emitted < n_predict) {
            print_tok(bonus);
            stats.total_emitted++;
        }
        if (stop || stats.total_emitted >= n_predict || is_eog(bonus)) break;

        // (4) Trim cache to drop rejected drafts. Combined wrote positions
        //     [pos_bb..pos_bb+D]; we keep up to pos_bb+n_accept. The next
        //     iter's combined decode will write bonus at pos_bb+n_accept+1.
        const llama_pos keep_until = pos_bb + n_accept;
        if (n_accept < D) {
            llama_memory_seq_rm(mem_bb, /*seq=*/ 0, /*p0=*/ keep_until + 1, /*p1=*/ -1);
        }

        // (5) Capture backbone state for drafter
        if (!bb_h_post_norm) {
            bb_h_post_norm = llama_get_graph_tensor(ctx_bb, "backbone_h_post_norm");
            bb_K_swa       = llama_get_graph_tensor(ctx_bb, "backbone_last_K_swa");
            bb_V_swa       = llama_get_graph_tensor(ctx_bb, "backbone_last_V_swa");
            bb_K_full      = llama_get_graph_tensor(ctx_bb, "backbone_last_K_full");
            bb_V_full      = llama_get_graph_tensor(ctx_bb, "backbone_last_V_full");
            if (!bb_h_post_norm || !bb_K_swa || !bb_V_swa || !bb_K_full || !bb_V_full) {
                fprintf(stderr, "backbone did not expose integration tensors\n"); return 1;
            }
        }

        const int64_t t_cap_0 = ggml_time_us();
        // bb_h_post_norm: [n_embd, M]. Row n_accept = state at pos_bb+n_accept
        // (= position of last accepted token). This is the real h source the
        // drafter warmup will turn into an estimate of h@bonus_pos.
        {
            std::vector<float> h_all = read_tensor_f32(bb_h_post_norm);
            const int64_t n_embd_t = bb_h_post_norm->ne[0];
            h_seed.assign(h_all.begin() + (size_t) n_accept * n_embd_t,
                          h_all.begin() + (size_t)(n_accept + 1) * n_embd_t);
        }

        const size_t K_swa_bytes  = read_kv_raw_f16(bb_K_swa,  bufK_swa );
        const size_t V_swa_bytes  = read_kv_raw_f16(bb_V_swa,  bufV_swa );
        const size_t K_full_bytes = read_kv_raw_f16(bb_K_full, bufK_full);
        const size_t V_full_bytes = read_kv_raw_f16(bb_V_full, bufV_full);
        stats.us_capture += ggml_time_us() - t_cap_0;

        // valid_kv: cache holds positions 0..pos_bb+n_accept (post-trim).
        // The captured K/V buffers may carry pos_bb+n_accept+1..pos_bb+D
        // (the rejected drafts' K/V we just trimmed in the backbone); the
        // drafter mask blanks those out at indices >= valid_kv.
        const int64_t valid_kv = pos_bb + n_accept + 1;

        // Mask is constant across the warmup + k real drafter steps.
        {
            std::vector<float> mask(kv_seq_len, 0.0f);
            for (int64_t k = valid_kv; k < kv_seq_len; ++k) mask[k] = -INFINITY;
            ggml_backend_tensor_set(dr_kq_mask, mask.data(), 0, mask.size() * sizeof(float));
        }

        // HF SinglePositionMTP semantics: all chained drafter calls share one
        // RoPE input position (the anchor). Anchor = last accepted token's
        // position. The warmup's prediction is for anchor+1 = bonus's position;
        // each subsequent real step's prediction is one further from anchor.
        const llama_pos drafter_anchor_pos = pos_bb + n_accept;
        const llama_token last_accepted = (n_accept == 0) ? last_id_pending
                                                          : drafts_pending[n_accept - 1];

        auto run_drafter_step = [&](llama_token tok_in, std::vector<float> & h_inout) -> llama_token {
            llama_memory_seq_rm(mem_dr, 0, -1, -1);

            std::vector<float> embd_row;
            if (!read_row_f32(bb_tok_embd, tok_in, n_embd_bb, embd_row)) {
                fprintf(stderr, "could not read tok_embd row %d\n", tok_in);
                return -1;
            }
            for (float & x : embd_row) x *= embd_scale;

            const int64_t t_up_0 = ggml_time_us();
            int rc = llama_set_assistant_inputs_kv_raw(ctx_dr,
                h_inout.data(), embd_row.data(),
                bufK_swa.data(),  K_swa_bytes,
                bufV_swa.data(),  V_swa_bytes,
                bufK_full.data(), K_full_bytes,
                bufV_full.data(), V_full_bytes,
                n_embd_bb, /*n_tokens=*/ 1);
            if (rc != 0) {
                fprintf(stderr, "llama_set_assistant_inputs_kv_raw failed: %d\n", rc);
                return -1;
            }
            stats.us_upload += ggml_time_us() - t_up_0;

            const int64_t t_dr_0 = ggml_time_us();
            llama_batch dstep = llama_batch_init(1, 0, 1);
            dstep.token[0]    = tok_in;
            dstep.pos[0]      = drafter_anchor_pos;
            dstep.n_seq_id[0] = 1;
            dstep.seq_id[0][0]= 0;
            dstep.logits[0]   = 1;
            dstep.n_tokens    = 1;
            if (llama_decode(ctx_dr, dstep) != 0) {
                fprintf(stderr, "assistant decode failed\n");
                llama_batch_free(dstep);
                return -1;
            }
            llama_synchronize(ctx_dr);
            stats.us_draft += ggml_time_us() - t_dr_0;
            llama_batch_free(dstep);

            // Drafter's h_pre_norm output -> seed for the next call.
            ggml_tensor * dr_h_pre_norm = llama_get_graph_tensor(ctx_dr, "asst_h_pre_norm");
            if (dr_h_pre_norm != nullptr && (int64_t) h_inout.size() == ggml_nelements(dr_h_pre_norm)) {
                ggml_backend_tensor_get(dr_h_pre_norm, h_inout.data(), 0, h_inout.size() * sizeof(float));
            }

            return argmax_logits(llama_get_logits_ith(ctx_dr, 0), n_vocab);
        };

        // (6) Warmup drafter step: bridges h from last-accepted to bonus
        //     position. We discard its prediction (we already have bonus
        //     from the backbone); we keep its h_pre_norm output as the
        //     seed for the real drafter steps.
        (void) run_drafter_step(last_accepted, h_seed);

        // (7) Real drafter steps: produce drafts for next iter
        std::vector<llama_token> drafts_next;
        llama_token prev_id = bonus;
        for (int step_i = 0;
             step_i < n_draft &&
             (stats.total_emitted + (int) drafts_next.size() + 1) < n_predict;
             ++step_i) {
            llama_token d = run_drafter_step(prev_id, h_seed);
            if (d < 0) break;
            drafts_next.push_back(d);
            stats.total_drafted++;
            if (is_eog(d)) break;
            prev_id = d;
        }

        // (8) Advance for next iter
        last_id_pending = bonus;
        drafts_pending  = std::move(drafts_next);
        pos_bb          = pos_bb + n_accept + 1;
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
    fprintf(stderr, "  combined(bb): %7.2f ms total  (%.3f ms/iter)\n",
            stats.us_combined / 1000.0, stats.us_combined / 1000.0 / std::max(1, stats.total_iters));
    fprintf(stderr, "  capture     : %7.2f ms total  (%.3f ms/iter)\n",
            stats.us_capture  / 1000.0, stats.us_capture  / 1000.0 / std::max(1, stats.total_iters));
    fprintf(stderr, "  upload      : %7.2f ms total  (%.3f ms/draft)\n",
            stats.us_upload   / 1000.0, stats.us_upload   / 1000.0 / std::max(1, stats.total_drafted));
    // Drafter total = warmup + k real steps per iter. Per-iter avg includes
    // the warmup; per-call avg ignores that distinction (uniform cost).
    fprintf(stderr, "  draft (dr)  : %7.2f ms total  (%.3f ms/iter, %.3f ms/call)\n",
            stats.us_draft / 1000.0,
            stats.us_draft / 1000.0 / std::max(1, stats.total_iters),
            stats.us_draft / 1000.0 / std::max(1, stats.total_drafted + stats.total_iters));

    llama_free(ctx_dr);
    llama_free(ctx_bb);
    llama_model_free(model_dr);
    llama_model_free(model_bb);
    llama_backend_free();
    return 0;
}
