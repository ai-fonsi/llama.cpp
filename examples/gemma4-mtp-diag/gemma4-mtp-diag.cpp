// gemma4-mtp-diag - run the Gemma 4 Assistant forward graph on the SAME
// controlled inputs as /tmp/gemma4_assistant_diag.py (HF reference). Prints
// the top-5 tokens + last_h first 8 elements so we can compare with HF.
//
// If HF and llama.cpp produce the same numbers from the same inputs, the bug
// in the speculative tool is on the host side (K/V capture from backbone,
// embedding source, position handling). If they differ, the bug is inside the
// assistant graph.
//
// Inputs are loaded as raw F32 binaries:
//   /tmp/gemma4_diag_tok_embd.bin  (backbone_hidden,)
//   /tmp/gemma4_diag_h_seed.bin    (backbone_hidden,)
//   /tmp/gemma4_diag_K_swa.bin     (head_dim_swa  * n_kv_swa  * SEQ,)
//   /tmp/gemma4_diag_V_swa.bin     ... ditto
//   /tmp/gemma4_diag_K_full.bin    (head_dim_full * n_kv_full * SEQ,)
//   /tmp/gemma4_diag_V_full.bin    ... ditto
//
// All in ggml memory order: dim 0 (head_dim) innermost.

#include "llama.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cmath>

static std::vector<float> load_bin(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); std::exit(1); }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<float> v(bytes / sizeof(float));
    fread(v.data(), 1, bytes, f);
    fclose(f);
    return v;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <assistant.gguf> [SEQ=6]\n", argv[0]);
        return 1;
    }
    const char * assistant_path = argv[1];
    const int SEQ = argc > 2 ? std::atoi(argv[2]) : 6;
    const int POS = SEQ - 1;

    ggml_backend_load_all();
    llama_backend_init();
    llama_log_set([](ggml_log_level lvl, const char * text, void *) {
        if (lvl >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
    }, nullptr);

    llama_model_params mparams = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(assistant_path, mparams);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }

    llama_context_params cparams = llama_context_default_params();
    // n_ctx must be large enough to hold the K/V buffer the graph reserves.
    cparams.n_ctx     = SEQ * 2 + 16; // small but >= SEQ
    cparams.n_batch   = 1;
    cparams.n_ubatch  = 1;
    cparams.no_perf   = true;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }

    // Warm up so the graph is built and named tensors are reachable.
    {
        llama_batch w = llama_batch_init(1, 0, 1);
        w.token[0] = 0; w.pos[0] = 0; w.n_seq_id[0] = 1; w.seq_id[0][0] = 0;
        w.logits[0] = 1; w.n_tokens = 1;
        if (llama_decode(ctx, w) != 0) { fprintf(stderr, "warm-up decode failed\n"); return 1; }
        llama_batch_free(w);
    }

    // Query buffer dims from the graph.
    ggml_tensor * t_K_swa  = llama_get_graph_tensor(ctx, "asst_kv_K_swa");
    ggml_tensor * t_K_full = llama_get_graph_tensor(ctx, "asst_kv_K_full");
    ggml_tensor * t_kq_mask = llama_get_graph_tensor(ctx, "asst_kq_mask");
    if (!t_K_swa || !t_K_full || !t_kq_mask) {
        fprintf(stderr, "named tensors not found\n");
        return 1;
    }
    const int64_t head_dim_swa   = t_K_swa->ne[0];
    const int64_t n_kv_swa       = t_K_swa->ne[1];
    const int64_t head_dim_full  = t_K_full->ne[0];
    const int64_t n_kv_full      = t_K_full->ne[1];
    const int64_t kv_seq_len     = t_K_swa->ne[2];
    const int64_t backbone_hidden = 2560; // E4B

    fprintf(stderr, "head_dim_swa=%lld n_kv_swa=%lld head_dim_full=%lld n_kv_full=%lld kv_seq_len=%lld\n",
            (long long) head_dim_swa, (long long) n_kv_swa,
            (long long) head_dim_full, (long long) n_kv_full,
            (long long) kv_seq_len);

    auto h_seed      = load_bin("/tmp/gemma4_diag_h_seed.bin");
    auto tok_embd_in = load_bin("/tmp/gemma4_diag_tok_embd.bin");
    auto K_swa_seq   = load_bin("/tmp/gemma4_diag_K_swa.bin");
    auto V_swa_seq   = load_bin("/tmp/gemma4_diag_V_swa.bin");
    auto K_full_seq  = load_bin("/tmp/gemma4_diag_K_full.bin");
    auto V_full_seq  = load_bin("/tmp/gemma4_diag_V_full.bin");

    if ((int64_t) h_seed.size()      != backbone_hidden ||
        (int64_t) tok_embd_in.size() != backbone_hidden ||
        (int64_t) K_swa_seq.size()   != head_dim_swa  * n_kv_swa  * SEQ ||
        (int64_t) V_swa_seq.size()   != head_dim_swa  * n_kv_swa  * SEQ ||
        (int64_t) K_full_seq.size()  != head_dim_full * n_kv_full * SEQ ||
        (int64_t) V_full_seq.size()  != head_dim_full * n_kv_full * SEQ) {
        fprintf(stderr, "binary size mismatch\n");
        return 1;
    }

    // Pad the SEQ-length K/V into the full kv_seq_len-sized buffers (rest zero).
    auto pack = [&](const std::vector<float> & seq, int64_t head_dim, int64_t n_kv) {
        std::vector<float> out((size_t) head_dim * n_kv * kv_seq_len, 0.0f);
        std::memcpy(out.data(), seq.data(), seq.size() * sizeof(float));
        return out;
    };
    auto bufK_swa  = pack(K_swa_seq,  head_dim_swa,  n_kv_swa);
    auto bufV_swa  = pack(V_swa_seq,  head_dim_swa,  n_kv_swa);
    auto bufK_full = pack(K_full_seq, head_dim_full, n_kv_full);
    auto bufV_full = pack(V_full_seq, head_dim_full, n_kv_full);

    // Mask: 0 for first SEQ K positions, -INF for the rest.
    {
        std::vector<float> mask(kv_seq_len, -INFINITY);
        for (int k = 0; k < SEQ; ++k) mask[k] = 0.0f;
        ggml_backend_tensor_set(t_kq_mask, mask.data(), 0, mask.size() * sizeof(float));
    }

    int rc = llama_set_assistant_inputs(ctx,
        h_seed.data(), tok_embd_in.data(),
        bufK_swa.data(),  (int64_t) bufK_swa.size(),
        bufV_swa.data(),  (int64_t) bufV_swa.size(),
        bufK_full.data(), (int64_t) bufK_full.size(),
        bufV_full.data(), (int64_t) bufV_full.size(),
        backbone_hidden, head_dim_swa, head_dim_full,
        n_kv_swa, n_kv_full, kv_seq_len, /*n_tokens=*/ 1);
    if (rc != 0) { fprintf(stderr, "llama_set_assistant_inputs rc=%d\n", rc); return 1; }

    // Reset the assistant's toy memory before the diag decode so the validator
    // accepts a fresh "position POS, seq 0" without complaining about a stale
    // warm-up entry.
    llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);

    llama_batch b = llama_batch_init(1, 0, 1);
    b.token[0] = 0;
    b.pos[0]   = POS;
    b.n_seq_id[0] = 1; b.seq_id[0][0] = 0;
    b.logits[0] = 1; b.n_tokens = 1;
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
    llama_batch_free(b);

    const float * logits = llama_get_logits_ith(ctx, 0);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    // Top-5 + norm
    std::vector<std::pair<float,int>> pairs(n_vocab);
    double norm2 = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        pairs[i] = {logits[i], i};
        norm2 += (double) logits[i] * logits[i];
    }
    std::partial_sort(pairs.begin(), pairs.begin() + 5, pairs.end(),
        [](const std::pair<float,int>& a, const std::pair<float,int>& b) {
            return a.first > b.first;
        });

    printf("argmax token = %d\n", pairs[0].second);
    printf("top-5 tokens = [");
    for (int i = 0; i < 5; ++i) printf("%d%s", pairs[i].second, i==4?"":", ");
    printf("]\n");
    printf("top-5 logits = [");
    for (int i = 0; i < 5; ++i) printf("%.4f%s", pairs[i].first, i==4?"":", ");
    printf("]\n");
    printf("logits norm  = %.4f\n", std::sqrt(norm2));

    // last_h (asst_h_pre_norm = post_projection(output_norm(x)))
    ggml_tensor * t_h = llama_get_graph_tensor(ctx, "asst_h_pre_norm");
    if (t_h) {
        std::vector<float> h(backbone_hidden);
        ggml_backend_tensor_get(t_h, h.data(), 0, h.size() * sizeof(float));
        printf("last_h first 8 = [");
        for (int i = 0; i < 8; ++i) printf("%.4f%s", h[i], i==7?"":", ");
        printf("]\n");
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
