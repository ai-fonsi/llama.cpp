// gemma4-mtp-smoke
//
// Smoke test for the Gemma 4 Assistant (MTP drafter) plumbing in llama.cpp.
//
// Loads a gemma4-assistant GGUF, builds its graph, and verifies that all six
// custom integration inputs (asst_h_backbone, asst_tok_embd_in, asst_kv_K_swa,
// asst_kv_V_swa, asst_kv_K_full, asst_kv_V_full) plus the standard output
// (result_output) are reachable via the new llama_get_graph_tensor() API.
//
// This is *not* speculative decoding - it just proves the named tensors are
// discoverable so the eventual integration tool can populate them.
//
// Usage:
//   llama-gemma4-mtp-smoke <gemma4-assistant.gguf>

#include "llama.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static void print_tensor(const char * name, ggml_tensor * t) {
    if (t == nullptr) {
        printf("  %-22s : (not found)\n", name);
        return;
    }
    printf("  %-22s : ne=[%lld, %lld, %lld, %lld] type=%s\n",
        name,
        (long long) t->ne[0], (long long) t->ne[1],
        (long long) t->ne[2], (long long) t->ne[3],
        ggml_type_name(t->type));
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <gemma4-assistant.gguf>\n", argv[0]);
        return 1;
    }

    ggml_backend_load_all();
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = false;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (model == nullptr) {
        fprintf(stderr, "failed to load model from %s\n", argv[1]);
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 256;
    cparams.n_batch   = 1;
    cparams.n_ubatch  = 1;
    cparams.no_perf   = true;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        return 1;
    }

    // Run a single dummy decode so a real graph is built and the named
    // tensors land in gf_res_prev (graph_reserve only fills the auxiliary
    // reserve-graph and isn't surfaced through get_gf_res()).
    {
        llama_batch batch = llama_batch_init(/*n_tokens=*/1, /*embd=*/0, /*n_seq_max=*/1);
        batch.token[0]    = 0;
        batch.pos[0]      = 0;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0]= 0;
        batch.logits[0]   = 1;
        batch.n_tokens    = 1;

        int rc = llama_decode(ctx, batch);
        if (rc != 0) {
            fprintf(stderr, "llama_decode failed: %d\n", rc);
            llama_batch_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
        llama_batch_free(batch);
    }
    printf("\nGemma 4 Assistant graph tensors:\n");
    const char * input_names[] = {
        "asst_h_backbone",
        "asst_tok_embd_in",
        "asst_kv_K_swa",
        "asst_kv_V_swa",
        "asst_kv_K_full",
        "asst_kv_V_full",
        "asst_inp_pos",
        "asst_pre_proj",
        "asst_h_pre_norm",
        "asst_output_norm",
        "asst_logits",
    };

    bool all_inputs_found = true;
    for (const char * name : input_names) {
        ggml_tensor * t = llama_get_graph_tensor(ctx, name);
        print_tensor(name, t);
        if (t == nullptr) all_inputs_found = false;
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    if (!all_inputs_found) {
        fprintf(stderr, "\nERROR: some graph tensors were not found - check naming.\n");
        return 1;
    }
    printf("\nOK - all named integration tensors are reachable.\n");
    return 0;
}
