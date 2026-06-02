#include "models.h"

#include "llama-context.h" // for llama_assistant_inputs (full struct, not just fwd decl)

// Gemma 4 Assistant - a small (4-layer, hidden=256) MTP drafter model that
// pairs with a Gemma 4 text backbone for speculative decoding.
//
// HF reference: transformers/models/gemma4_assistant/modeling_gemma4_assistant.py
//
// Algorithm summary:
//   1. Backbone runs normally and produces last_hidden_state H and
//      shared_kv_states (one (K,V) per layer_type: 'full_attention' and
//      'sliding_attention'), each captured from the last backbone layer of
//      that type that owned a KV cache.
//   2. For each draft step:
//        inputs_embeds = concat(target_embed_tokens(last_token), H)   // 2*backbone_hidden
//        x = pre_projection(inputs_embeds)                            // -> hidden (256)
//        for each of 4 layers (sliding,sliding,sliding,full):
//          # input_layernorm
//          # self-attn: Q = q_proj(x) -> q_norm -> RoPE
//          #            K,V come from shared_kv_states[layer_type]  (no k_proj/v_proj here)
//          #            attn_out = softmax(QK^T/sqrt(d)) V -> o_proj
//          # residual; post_attention_layernorm; residual
//          # pre_feedforward_layernorm -> gated_gelu MLP -> post_feedforward_layernorm; residual
//          # x *= layer_scalar
//        H_next  = post_projection(model.norm(x))                     // backbone_hidden, seeds next step
//        logits  = lm_head(model.norm(x))                             // [vocab]; lm_head is tied to embed_tokens
//   3. The backbone verifies the drafted tokens in parallel.
//
// All KV is supplied by the backbone (num_kv_shared_layers == num_hidden_layers),
// so the drafter has no k_proj/v_proj weights.

void llama_model_gemma4_assistant::load_arch_hparams(llama_model_loader & ml) {
    // Mirror the relevant subset of Gemma 4's hparams loading.
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.swa_layers, hparams.n_layer);

    uint32_t n_kv_shared_layers = 0;
    ml.get_key(LLM_KV_ATTENTION_SHARED_KV_LAYERS, n_kv_shared_layers, false);
    // Sanity: every layer in the assistant must share KV with the backbone.
    GGML_ASSERT(n_kv_shared_layers == (uint32_t) hparams.n_layer &&
                "Gemma 4 Assistant: expected all layers to share KV with the backbone");

    hparams.n_layer_kv_from_start = 0;       // assistant carries no KV of its own
    hparams.f_attention_scale     = 1.0f;    // Gemma 4 uses no pre-attn scaling

    ml.get_key(LLM_KV_BACKBONE_HIDDEN_SIZE,        hparams.backbone_hidden_size);
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA,          hparams.rope_freq_base_train_swa, false);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA,    hparams.n_embd_head_k_swa);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,  hparams.n_embd_head_v_swa);

    // Optional masked-embedding (centroid) output mode. Both keys present
    // means the GGUF carries `assistant.centroids.weight` and
    // `assistant.token_ordering.weight`; otherwise we'll just run the direct
    // lm_head path.
    ml.get_key(std::string("gemma4-assistant.num_centroids"),
               hparams.num_centroids, false);
    ml.get_key(std::string("gemma4-assistant.centroid_intermediate_top_k"),
               hparams.centroid_intermediate_top_k, false);

    // The drafter is tiny and tied to its backbone; LLM_TYPE describes the backbone family.
    switch (hparams.backbone_hidden_size) {
        case 2048: type = LLM_TYPE_E2B; break;
        case 2560: type = LLM_TYPE_E4B; break;
        case 5376: type = LLM_TYPE_31B; break;
        default:   type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_gemma4_assistant::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;
    (void) ml; // silence unused-param: tensor loading is driven via create_tensor()

    const int64_t backbone_hidden = hparams.backbone_hidden_size;
    GGML_ASSERT(backbone_hidden > 0 && "Gemma 4 Assistant: backbone_hidden_size missing");

    if (n_embd_head_k != n_embd_head_v) {
        throw std::runtime_error("Gemma 4 Assistant requires n_embd_head_k == n_embd_head_v");
    }
    if (hparams.n_embd_head_k_swa != hparams.n_embd_head_v_swa) {
        throw std::runtime_error("Gemma 4 Assistant requires n_embd_head_k_swa == n_embd_head_v_swa");
    }

    // Token embeddings: tied with the LM head.
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        // tied to tok_embd
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);

    // Drafter-specific projections.
    assistant_pre_projection  = create_tensor(tn(LLM_TENSOR_ASSISTANT_PRE_PROJECTION,  "weight"),
                                              { 2 * backbone_hidden, n_embd }, 0);
    assistant_post_projection = create_tensor(tn(LLM_TENSOR_ASSISTANT_POST_PROJECTION, "weight"),
                                              { n_embd, backbone_hidden }, 0);

    // Masked-embedding output (top-k centroid gating). Both tensors are
    // optional - their presence is indicated by hparams.num_centroids > 0.
    // The graph picks between the direct lm_head path and the centroid path
    // based on whether these are loaded.
    if (hparams.num_centroids > 0) {
        const int64_t n_centroids = hparams.num_centroids;
        assistant_centroids = create_tensor(tn(LLM_TENSOR_ASSISTANT_CENTROIDS, "weight"),
                                            { n_embd, n_centroids }, 0);
        assistant_token_ordering = create_tensor(tn(LLM_TENSOR_ASSISTANT_TOKEN_ORDERING, "weight"),
                                                 { n_vocab }, 0);
    }

    int rope_freqs_flag = 0;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);

        // Only q_proj / q_norm / o_proj; K & V come from the backbone at runtime.
        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), { n_embd, n_embd_head * n_head }, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head * n_head, n_embd }, 0);

        layer.attn_q_norm    = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM,    "weight", i), { n_embd_head }, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), { n_embd }, 0);

        // Full-attention layers carry rope_freqs for proportional RoPE.
        if (!hparams.is_swa(i)) {
            layer.rope_freqs = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), { n_embd_head/2 }, rope_freqs_flag);
            rope_freqs_flag = TENSOR_DUPLICATED;
        }

        // Per-layer scalar (Gemma 4's `layer_scalar`).
        layer.out_scale = create_tensor(tn(LLM_TENSOR_LAYER_OUT_SCALE, "weight", i), { 1u }, TENSOR_NOT_REQUIRED);

        // FFN: pre_feedforward_layernorm -> gated MLP -> post_feedforward_layernorm.
        const int64_t n_ff_cur = hparams.n_ff(i);
        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), { n_embd },            0);
        layer.ffn_gate      = create_tensor(tn(LLM_TENSOR_FFN_GATE,      "weight", i), { n_embd,   n_ff_cur }, 0);
        layer.ffn_up        = create_tensor(tn(LLM_TENSOR_FFN_UP,        "weight", i), { n_embd,   n_ff_cur }, 0);
        layer.ffn_down      = create_tensor(tn(LLM_TENSOR_FFN_DOWN,      "weight", i), { n_ff_cur, n_embd   }, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), { n_embd },            0);
    }
}

// Forward graph for the Gemma 4 Assistant.
//
// Custom inputs (the runtime/speculative-decoding loop must populate these
// before calling ggml_backend_sched_graph_compute_async on the resulting
// graph):
//
//   "asst_h_backbone"    F32 [backbone_hidden, n_tokens]
//       Backbone's last hidden state (h_pre_norm or final layer output)
//       for the last validated token, replicated per drafter step.
//
//   "asst_tok_embd_in"   F32 [backbone_hidden, n_tokens]
//       Token embedding of the last produced/sampled token, looked up via the
//       BACKBONE's embed_tokens table (NOT the drafter's own - the drafter's
//       embed_tokens stores the tied lm_head only).
//
//   "asst_kv_K_swa"      F32 [head_dim_swa, n_kv_swa, kv_seq_len_swa]
//   "asst_kv_V_swa"      F32 [head_dim_swa, n_kv_swa, kv_seq_len_swa]
//       K/V from the backbone's last sliding-attention layer.
//
//   "asst_kv_K_full"     F32 [head_dim_full, n_kv_full, kv_seq_len_full]
//   "asst_kv_V_full"     F32 [head_dim_full, n_kv_full, kv_seq_len_full]
//       K/V from the backbone's last full-attention layer.
//
//   "inp_pos"            I32 [n_tokens]   (via build_inp_pos)
//       Absolute position of each drafter token (e.g. backbone_seq_len-1+i).
//
// Outputs:
//   res->t_logits      [n_vocab, n_tokens]   - drafted token distributions
//   res->t_h_pre_norm  [backbone_hidden, n_tokens] - seeds next drafter step
//
// This graph does NOT use llama.cpp's KV cache: hparams.n_layer_kv_from_start
// is 0 so the standard KV-cache memory subsystem will not allocate cache
// blocks for this model. K/V are supplied via the named inputs above.
llama_model_gemma4_assistant::graph::graph(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params), model(model)
{
    const int64_t backbone_hidden = (int64_t) hparams.backbone_hidden_size;
    GGML_ASSERT(model.assistant_pre_projection  && "missing assistant.pre_projection");
    GGML_ASSERT(model.assistant_post_projection && "missing assistant.post_projection");

    // ---- Custom inputs (filled by llama_set_assistant_inputs() before decode) ----
    // Build them through a llm_graph_input_gemma4_assistant so the graph's
    // set_input() path knows how to copy the host buffers into these tensors
    // each decode. Without this, the tensors would be left uninitialised (or
    // stale from a prior decode) and the drafter would output garbage.
    auto asst_inp = std::make_unique<llm_graph_input_gemma4_assistant>(params.asst_inputs);

    const int64_t head_dim_swa  = hparams.n_embd_head_k_swa;
    const int64_t head_dim_full = hparams.n_embd_head_k(/*il=*/hparams.n_layer - 1);
    const int64_t n_kv_swa      = hparams.n_head_kv(0);                   // sliding layer
    const int64_t n_kv_full     = hparams.n_head_kv(hparams.n_layer - 1); // full layer
    const int64_t kv_seq_len    = (int64_t) cparams.n_ctx;

    // The sliding-window layers only ever attend within the backbone's SWA
    // window, so their K/V (and mask) are sized to that window — not the full
    // context — matching how the backbone's interleaved-SWA cache (get_swa())
    // sizes its sliding sub-cache. This is where the real saving comes from:
    // 3 of the 4 layers become context-length-independent (only the single
    // full-attention layer scales with kv_seq_len). The formula mirrors
    // llama_kv_cache_iswa's swa-cache sizing so the length matches the
    // backbone's exposed `backbone_last_K_swa` exactly (the caller asserts it).
    const int64_t swa_seq_len = GGML_PAD(
        std::min<int64_t>(kv_seq_len, (int64_t) hparams.n_swa + cparams.n_ubatch), 256);

    // Number of *actually used* backbone positions (= dp.n_past at the anchor),
    // supplied explicitly by the caller. The attention only needs these — not
    // the whole staging buffer — so the layers below slice K/V down to this
    // before the mul_mat (a model doesn't get slower for allocating a big
    // context, only for filling it; this is exactly how a normal model's n_kv
    // grows with the cache). At graph-reserve time the state isn't ready yet,
    // so fall back to the full buffer length so the reserved compute buffers
    // are sized for the worst case. The assistant graph input doesn't override
    // can_reuse (base returns false), so the graph is rebuilt every decode and
    // this is re-evaluated with the live position count each time.
    int64_t valid_kv = kv_seq_len;
    if (params.asst_inputs != nullptr && params.asst_inputs->ready &&
            params.asst_inputs->valid_kv > 0) {
        valid_kv = params.asst_inputs->valid_kv;
    }
    valid_kv = std::max<int64_t>(1, std::min<int64_t>(valid_kv, kv_seq_len));

    asst_inp->t_h_backbone = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, backbone_hidden, n_tokens);
    ggml_set_input(asst_inp->t_h_backbone);
    ggml_set_name(asst_inp->t_h_backbone, "asst_h_backbone");

    asst_inp->t_tok_embd_in = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, backbone_hidden, n_tokens);
    ggml_set_input(asst_inp->t_tok_embd_in);
    ggml_set_name(asst_inp->t_tok_embd_in, "asst_tok_embd_in");

    // K/V dimensions: head_dim and n_kv match the backbone. kv_seq_len is the
    // assistant context's n_ctx so the drafter can attend over the backbone's
    // full prompt prefix. The caller fills the first backbone_seq_len positions
    // with the backbone's K/V (extracted from its KV cache); the trailing
    // positions can hold whatever - asst_kq_mask masks them to -INFINITY.
    //
    // Dtype is F16 to match the backbone's default cache dtype. ggml_mul_mat
    // accepts mixed F16/F32 (Q stays F32) so the attention math is unchanged.
    // This lets the host-side speculative loop skip the F16->F32 dequant and
    // halves bus traffic vs uploading F32 K/V.
    auto make_kv = [&](const char * name, int64_t head_dim, int64_t n_kv, int64_t seq_len) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx0, GGML_TYPE_F16, head_dim, n_kv, seq_len);
        ggml_set_input(t);
        ggml_set_name(t, name);
        return t;
    };
    // Sliding K/V are window-sized; full K/V span the whole context.
    asst_inp->t_K_swa  = make_kv("asst_kv_K_swa",  head_dim_swa,  n_kv_swa,  swa_seq_len);
    asst_inp->t_V_swa  = make_kv("asst_kv_V_swa",  head_dim_swa,  n_kv_swa,  swa_seq_len);
    asst_inp->t_K_full = make_kv("asst_kv_K_full", head_dim_full, n_kv_full, kv_seq_len);
    asst_inp->t_V_full = make_kv("asst_kv_V_full", head_dim_full, n_kv_full, kv_seq_len);

    // Fused-chain mode: also build a graph input for the backbone's full
    // tok_embd table so chained drafter steps can compute their tok_embd_in
    // feedback in-graph (argmax(logits_prev) -> get_rows(backbone_tok_embd)).
    // Without this, chained steps lose token-level feedback and acceptance
    // collapses (measured: 60% -> 20% at k=4).
    //
    // We build this input at graph-reserve time (before the host has had a
    // chance to upload via llama_assistant_set_backbone_tok_embd), so use the
    // assistant model's own vocab size - it must match the backbone's.
    const int n_chain_ctx = std::max(1, cparams.n_assistant_draft_chain);
    if (n_chain_ctx > 1) {
        const int64_t n_vocab_bb = model.tok_embd->ne[1];
        asst_inp->t_backbone_tok_embd =
            ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, backbone_hidden, n_vocab_bb);
        ggml_set_input(asst_inp->t_backbone_tok_embd);
        ggml_set_name(asst_inp->t_backbone_tok_embd, "asst_backbone_tok_embd");
    }

    ggml_tensor * h_backbone        = asst_inp->t_h_backbone;
    ggml_tensor * tok_embd_in       = asst_inp->t_tok_embd_in;
    ggml_tensor * K_swa             = asst_inp->t_K_swa;
    ggml_tensor * V_swa             = asst_inp->t_V_swa;
    ggml_tensor * K_full            = asst_inp->t_K_full;
    ggml_tensor * V_full            = asst_inp->t_V_full;
    ggml_tensor * backbone_tok_embd = asst_inp->t_backbone_tok_embd; // may be null

    res->add_input(std::move(asst_inp));

    // Attention mask added to KQ before softmax. ne = [kv_seq_len, n_tokens, 1, 1].
    // Caller fills 0.0 for valid backbone positions and -INFINITY for invalid
    // ones (i.e. positions >= backbone_seq_len, whose K/V are uninitialised /
    // zero and would otherwise dilute the softmax denominator).
    ggml_tensor * asst_kq_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, kv_seq_len, n_tokens, 1, 1);
    ggml_set_input(asst_kq_mask);
    ggml_set_name(asst_kq_mask, "asst_kq_mask");

    // Window-sized mask for the sliding-attention layers (sized to swa_seq_len,
    // matching their K/V). The caller blanks invalid/out-of-window positions.
    ggml_tensor * asst_kq_mask_swa = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, swa_seq_len, n_tokens, 1, 1);
    ggml_set_input(asst_kq_mask_swa);
    ggml_set_name(asst_kq_mask_swa, "asst_kq_mask_swa");

    ggml_tensor * inp_pos = build_inp_pos();
    ggml_set_name(inp_pos, "asst_inp_pos");

    // ---- Drafter forward (one chained step) ----
    // Refactored into a lambda so the fused-chain path can call it N times,
    // threading each step's h_pre_norm into the next step's h_in. K/V, mask
    // and position are constants across the chain (all chained drafts share
    // the same RoPE position per HF SinglePositionMTP semantics).
    //
    // Returns (logits, h_pre_norm). The chained graph stitches h_pre_norm of
    // step i into h_in of step i+1; tok_embd_in is reused across the chain
    // since the backbone's tok_embd table isn't reachable from this context.
    // That's a controlled accuracy compromise: chained steps lose the
    // per-step token-feedback signal but retain the hidden-state feedback,
    // and acceptance is measured below.
    auto drafter_step = [&](ggml_tensor * h_in, ggml_tensor * embd_in)
                        -> std::tuple<ggml_tensor *, ggml_tensor *, ggml_tensor *> {
    // Pre-projection: concat(tok_embd, h) -> [2*backbone_hidden, n_tokens]
    ggml_tensor * concat_in = ggml_concat(ctx0, embd_in, h_in, /*dim=*/0);
    cb(concat_in, "asst_concat_in", -1);

    ggml_tensor * x = build_lora_mm(model.assistant_pre_projection, concat_in); // [n_embd, n_tokens]
    cb(x, "asst_pre_proj", -1);

    // 4 transformer layers (KV-shared with backbone)
    for (int il = 0; il < n_layer; ++il) {
        const bool is_swa = hparams.is_swa(il);
        const int64_t head_dim  = hparams.n_embd_head_k(il);
        const int64_t n_head    = hparams.n_head(il);
        const int     n_rot_l   = hparams.n_rot(il);
        const float   freq_base_l  = model.get_rope_freq_base(cparams, il);
        const float   freq_scale_l = model.get_rope_freq_scale(cparams, il);

        ggml_tensor * residual = x;

        // input_layernorm
        ggml_tensor * x_n = build_norm(x, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(x_n, "asst_attn_norm", il);

        // Q projection + per-head q_norm + RoPE
        ggml_tensor * Q = build_lora_mm(model.layers[il].wq, x_n); // [head_dim*n_head, n_tokens]
        Q = ggml_reshape_3d(ctx0, Q, head_dim, n_head, n_tokens);
        Q = build_norm(Q, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * freq_factors = is_swa ? nullptr : model.layers[il].rope_freqs;
        Q = ggml_rope_ext(ctx0, Q, inp_pos, freq_factors, n_rot_l, rope_type, n_ctx_orig,
                          freq_base_l, freq_scale_l, ext_factor, attn_factor, beta_fast, beta_slow);
        cb(Q, "asst_Q", il);

        // K/V supplied by backbone for this layer's type, sliced down to the
        // positions this layer actually attends over so the mul_mat cost scales
        // with the *used* context, not the allocated staging buffer.
        ggml_tensor * K;
        ggml_tensor * V;
        ggml_tensor * kq_mask_l;
        if (!is_swa) {
            // Full-attention layer: the full KV cache is not windowed, so buffer
            // slot k == absolute position k and the first valid_kv slots are
            // live. Slice to valid_kv (offset 0). This is the layer whose buffer
            // spanned the whole n_ctx — slicing it is what makes the drafter
            // stop getting slower as n_ctx grows.
            K = ggml_view_3d(ctx0, K_full, K_full->ne[0], K_full->ne[1], valid_kv,
                             K_full->nb[1], K_full->nb[2], 0);
            V = ggml_view_3d(ctx0, V_full, V_full->ne[0], V_full->ne[1], valid_kv,
                             V_full->nb[1], V_full->nb[2], 0);
            // Matching mask slice. soft_max_ext requires a contiguous mask, so
            // materialise the (strided) slice. All-0 over the live range, so
            // it's a no-op — kept so the input tensor stays live in the graph.
            kq_mask_l = ggml_cont(ctx0,
                ggml_view_2d(ctx0, asst_kq_mask, valid_kv, n_tokens,
                             asst_kq_mask->nb[1], 0));
        } else if (valid_kv <= swa_seq_len) {
            // Sliding layer, window not yet rolled past the buffer: slot k ==
            // absolute position k. This layer attends only over the last n_swa
            // positions, so slice to that window: [valid_kv - win, valid_kv).
            const int64_t win = std::min<int64_t>(valid_kv, hparams.n_swa);
            const int64_t off = valid_kv - win; // >= 0
            K = ggml_view_3d(ctx0, K_swa, K_swa->ne[0], K_swa->ne[1], win,
                             K_swa->nb[1], K_swa->nb[2], off * K_swa->nb[2]);
            V = ggml_view_3d(ctx0, V_swa, V_swa->ne[0], V_swa->ne[1], win,
                             V_swa->nb[1], V_swa->nb[2], off * V_swa->nb[2]);
            kq_mask_l = ggml_cont(ctx0,
                ggml_view_2d(ctx0, asst_kq_mask_swa, win, n_tokens,
                             asst_kq_mask_swa->nb[1], off * asst_kq_mask_swa->nb[0]));
        } else {
            // Sliding layer, window has rolled past the buffer: the staging
            // buffer's slot↔position mapping is the backbone's rolled layout,
            // so don't try to re-slice it — use the whole (already small,
            // context-independent) window buffer and let the mask do the work.
            K = K_swa;
            V = V_swa;
            kq_mask_l = asst_kq_mask_swa;
        }

        // Scaled dot-product attention. Layout matches the standard
        // build_attn_mha pattern so ggml's GQA broadcast (n_head must be a
        // multiple of n_head_kv) works through ggml_can_mul_mat.
        //   Q : [head_dim, n_head,    n_tokens]    -> permute(0,2,1,3) -> [head_dim, n_tokens, n_head]
        //   K : [head_dim, n_head_kv, kv_len]       -> permute(0,2,1,3) -> [head_dim, kv_len, n_head_kv]
        //   V : [head_dim, n_head_kv, kv_len]       -> permute(1,2,0,3) -> [kv_len, head_dim, n_head_kv]
        ggml_tensor * Q_p = ggml_permute(ctx0, Q, 0, 2, 1, 3);
        ggml_tensor * K_p = ggml_permute(ctx0, K, 0, 2, 1, 3);

        // KQ = K_p^T @ Q_p -> ne = [kv_len, n_tokens, n_head, 1]. GQA broadcast:
        // K_p.ne[2] = n_head_kv must divide Q_p.ne[2] = n_head.
        ggml_tensor * KQ = ggml_mul_mat(ctx0, K_p, Q_p);
        ggml_mul_mat_set_prec(KQ, GGML_PREC_F32);
        // Gemma 4 uses scaling = 1.0 (no 1/sqrt(d) factor); q_norm + k_norm
        // already normalise Q and K, matching the backbone's f_attention_scale.
        // The mask suppresses K positions past backbone_seq_len whose K/V are
        // zero-padded (without it those positions equally dilute the softmax).
        KQ = ggml_soft_max_ext(ctx0, KQ, kq_mask_l, /*scale=*/ 1.0f, /*max_bias=*/ 0.0f);
        cb(KQ, "asst_KQ", il);

        // attn = V_t @ KQ. Standard pattern from build_attn_mha:
        //   V starts as [head_dim, n_head_kv, kv_len, 1]
        //   permute(0,2,1,3) -> [head_dim, kv_len, n_head_kv, 1]
        //   transpose       -> [kv_len, head_dim, n_head_kv, 1]
        // Then mul_mat with KQ [kv_len, n_tokens, n_head, 1] yields
        //   [head_dim, n_tokens, n_head, 1]   (GQA broadcast over the head dim).
        ggml_tensor * V_p = ggml_permute(ctx0, V, 0, 2, 1, 3);
        V_p = ggml_cont(ctx0, ggml_transpose(ctx0, V_p));
        ggml_tensor * attn = ggml_mul_mat(ctx0, V_p, KQ);
        attn = ggml_cont(ctx0, ggml_permute(ctx0, attn, 0, 2, 1, 3)); // [head_dim, n_head, n_tokens, 1]
        attn = ggml_cont_2d(ctx0, attn, head_dim * n_head, n_tokens);

        attn = build_lora_mm(model.layers[il].wo, attn);
        cb(attn, "asst_attn_out", il);

        // post_attention_layernorm + residual
        attn = build_norm(attn, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        x = ggml_add(ctx0, residual, attn);
        cb(x, "asst_attn_residual", il);

        // pre_feedforward_layernorm
        ggml_tensor * ffn_residual = x;
        ggml_tensor * ffn_in = build_norm(x, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);

        // gated GELU (hidden_activation="gelu_pytorch_tanh" - approximated by LLM_FFN_GELU)
        ggml_tensor * ffn_out = build_ffn(ffn_in,
                model.layers[il].ffn_up,   nullptr, nullptr,
                model.layers[il].ffn_gate, nullptr, nullptr,
                model.layers[il].ffn_down, nullptr, nullptr,
                nullptr,
                LLM_FFN_GELU, LLM_FFN_PAR, il);

        // post_feedforward_layernorm + residual
        ffn_out = build_norm(ffn_out, model.layers[il].ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        x = ggml_add(ctx0, ffn_residual, ffn_out);
        cb(x, "asst_ffn_residual", il);

        // layer_scalar (Gemma 4: x *= self.layer_scalar)
        if (model.layers[il].out_scale) {
            x = ggml_mul(ctx0, x, model.layers[il].out_scale);
        }
    }

    // Final RMS norm + post-projection for next-step h_backbone + direct lm_head logits.
    ggml_tensor * xn = build_norm(x, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(xn, "asst_output_norm", -1);

    ggml_tensor * h_step = build_lora_mm(model.assistant_post_projection, xn);
    cb(h_step, "asst_h_pre_norm", -1);

    // Direct lm_head logits. The centroid-gated path (when configured) is
    // applied only in the n_chain==1 case, below.
    ggml_tensor * logits_step = build_lora_mm(model.output, xn);

    return { logits_step, h_step, xn };
    }; // end drafter_step lambda

    // ---- Run drafter_step n_chain times, chaining h_pre_norm forward ----
    //
    // For chained steps (i > 0), tok_embd_in is recomputed in-graph as:
    //   tok_id_i = argmax(logits_{i-1})                       // I32 [1]
    //   raw_row  = get_rows(backbone_tok_embd, tok_id_i)      // F16 [n_embd, 1]
    //   embd_i   = cast(raw_row, F32) * sqrt(n_embd)          // matches
    //                                                          Gemma4TextScaledWordEmbedding
    // This preserves the HF spec for chained drafts and avoids the GPU<->CPU
    // sync that a per-step llama_decode would force.
    const int n_chain = std::max(1, cparams.n_assistant_draft_chain);
    const float embd_scale = std::sqrt((float) backbone_hidden);

    std::vector<ggml_tensor *> chain_logits;
    chain_logits.reserve(n_chain);

    ggml_tensor * h_cur     = h_backbone;
    ggml_tensor * embd_cur  = tok_embd_in;   // step 0: CPU-supplied embedding
    ggml_tensor * h_next    = nullptr;
    ggml_tensor * x_normed  = nullptr;       // last step's post-norm (centroid path)

    for (int step = 0; step < n_chain; ++step) {
        auto [logits_step, h_step, xn_step] = drafter_step(h_cur, embd_cur);
        chain_logits.push_back(logits_step);
        h_next   = h_step;
        x_normed = xn_step;
        h_cur    = h_step; // chain h

        // Prepare next step's embedding from this step's argmax.
        if (step + 1 < n_chain) {
            GGML_ASSERT(backbone_tok_embd != nullptr &&
                "fused chain requires llama_assistant_set_backbone_tok_embd()");
            // ggml_argmax wants 2D input; logits_step is [n_vocab, n_tokens=1].
            ggml_tensor * tok_id_next = ggml_argmax(ctx0, logits_step); // I32 [1]
            // Gather the row (F16) and cast to F32, then scale.
            ggml_tensor * raw_row = ggml_get_rows(ctx0, backbone_tok_embd, tok_id_next);
            ggml_tensor * f32_row = ggml_cast(ctx0, raw_row, GGML_TYPE_F32);
            embd_cur = ggml_scale(ctx0, f32_row, embd_scale);
            cb(embd_cur, "asst_chain_embd_next", step);
        }
    }
    res->t_h_pre_norm = h_next;

    // Logits assembly: for n_chain > 1 we just concatenate the per-step
    // direct-lm_head logits along the token dim. For n_chain == 1 we may
    // additionally take the centroid-gated path (a faster equivalent that
    // masks all but the top-K * vocab_per_cluster candidates per token).
    ggml_tensor * logits;
    if (n_chain > 1) {
        // Concat the n_chain per-step logits [n_vocab, 1] -> [n_vocab, n_chain].
        logits = chain_logits[0];
        for (int step = 1; step < n_chain; ++step) {
            logits = ggml_concat(ctx0, logits, chain_logits[step], /*dim=*/ 1);
        }
    } else if (model.assistant_centroids && model.assistant_token_ordering &&
        hparams.num_centroids > 0 && hparams.centroid_intermediate_top_k > 0) {
        // Faithful port of Gemma4AssistantMaskedEmbedder.forward
        const int64_t n_centroids       = (int64_t) hparams.num_centroids;
        const int64_t vocab_size        = model.output->ne[1];
        const int     top_k             = (int) hparams.centroid_intermediate_top_k;
        GGML_ASSERT(vocab_size % n_centroids == 0 && "vocab_size must be divisible by num_centroids");
        const int64_t vocab_per_cluster = vocab_size / n_centroids;
        const int64_t n_select          = (int64_t) top_k * vocab_per_cluster;

        // 1) centroid_logits = centroids @ x_normed   -> [n_centroids, n_tokens]
        ggml_tensor * centroid_logits = build_lora_mm(model.assistant_centroids, x_normed);
        cb(centroid_logits, "asst_centroid_logits", -1);

        // 2) top_k cluster indices per token          -> [top_k, n_tokens] I32
        ggml_tensor * topk_idx = ggml_top_k(ctx0, centroid_logits, top_k);
        cb(topk_idx, "asst_topk_idx", -1);

        // 3) token_ordering [vocab] reshaped to [vocab_per_cluster, n_centroids]
        //    Each "row" along ne1 (n_centroids) holds one cluster's canonical token ids.
        ggml_tensor * tok_ord_2d = ggml_reshape_2d(ctx0, model.assistant_token_ordering,
                                                   vocab_per_cluster, n_centroids);

        // 4) Gather canonical token ids for selected clusters.
        //    Flatten topk indices to 1D for safe broadcast across n_tokens.
        ggml_tensor * topk_flat   = ggml_reshape_1d(ctx0, topk_idx, (int64_t) top_k * n_tokens);
        ggml_tensor * sel_canon_v = ggml_get_rows(ctx0, tok_ord_2d, topk_flat);
        // sel_canon_v: [vocab_per_cluster, top_k * n_tokens]
        // Reshape so dim 0 = (vocab_per_cluster within each cluster slot) flattened with
        // dim 1 = top_k slot, then dim 2 = n_tokens. Memory order matches HF flatten.
        ggml_tensor * sel_canon_2d = ggml_reshape_2d(ctx0, sel_canon_v, n_select, n_tokens);
        cb(sel_canon_2d, "asst_sel_canon", -1);

        // 5) Gather lm_head rows at the selected canonical positions.
        //    Flatten to 1D since get_rows's ne2/ne3 broadcast rules require matching dims.
        ggml_tensor * sel_canon_flat = ggml_reshape_1d(ctx0, sel_canon_2d, n_select * n_tokens);
        ggml_tensor * sel_embd_flat  = ggml_get_rows(ctx0, model.output, sel_canon_flat);
        // sel_embd_flat: [n_embd, n_select * n_tokens]
        ggml_tensor * sel_embd = ggml_reshape_3d(ctx0, sel_embd_flat, n_embd, n_select, n_tokens);

        // 6) Per-token batched dot products: scores[j, t] = <x_normed[:, t], sel_embd[:, j, t]>
        //    mul_mat(a [K, M, B], b [K, 1, B]) -> [M, 1, B]
        ggml_tensor * x_normed_3d = ggml_reshape_3d(ctx0, x_normed, n_embd, 1, n_tokens);
        ggml_tensor * scores_3d   = ggml_mul_mat(ctx0, sel_embd, x_normed_3d);
        // scores_3d: [n_select, 1, n_tokens] -> [n_select, n_tokens]
        ggml_tensor * scores = ggml_reshape_2d(ctx0, scores_3d, n_select, n_tokens);
        cb(scores, "asst_scores", -1);

        // 7) Scatter scores into a vocab-sized output filled with -inf for masked positions.
        //    Layout: dst as [1, vocab, n_tokens, 1] so each (token, vocab_idx) slot is one "row".
        //    src as  [1, n_select, n_tokens, 1] supplies n_select values per token.
        //    idx as  [n_select, n_tokens, 1, 1] picks which vocab idx within each token batch.
        ggml_tensor * dst_tmpl   = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32,
                                                      1, vocab_size, n_tokens, 1);
        ggml_tensor * dst_filled = ggml_fill(ctx0, dst_tmpl, -INFINITY);
        ggml_tensor * scores_src = ggml_reshape_4d(ctx0, scores, 1, n_select, n_tokens, 1);
        ggml_tensor * dst_set    = ggml_set_rows(ctx0, dst_filled, scores_src, sel_canon_2d);
        // dst_set: [1, vocab_size, n_tokens, 1] -> [vocab_size, n_tokens]
        logits = ggml_reshape_2d(ctx0, dst_set, vocab_size, n_tokens);
    } else {
        // n_chain == 1, no centroid path: the lambda already built direct-lm_head logits.
        logits = chain_logits[0];
    }
    cb(logits, "asst_result_output", -1);
    ggml_set_name(logits, "asst_logits");
    res->t_logits = logits;

    // Compute argmax in-graph so the driver can read n_chain drafted token
    // ids in one tiny tensor_get (n_chain * 4 bytes) instead of the full
    // [n_vocab, n_chain] logits matrix. Always exposed - the n_chain==1
    // case yields a 1-element tensor and the driver's loop handles either.
    {
        ggml_tensor * drafted = ggml_argmax(ctx0, logits);
        ggml_set_name(drafted, "asst_drafted_tokens");
        ggml_build_forward_expand(gf, drafted);
    }

    ggml_build_forward_expand(gf, logits);
    ggml_build_forward_expand(gf, h_next);
}

std::unique_ptr<llm_graph_context> llama_model_gemma4_assistant::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}
