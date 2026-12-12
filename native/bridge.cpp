#include "llama-context.h"
#include "llama-model.h"
#include "ggml-backend.h"
#include <memory>

#define API extern "C" __declspec(dllexport)

struct runtime {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_model_tensor_buft_override placement[3] = {};
    ~runtime() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }
};

API runtime * inky_open(const char * path, int capacity, int cpu, int spill, int shared) try {
    llama_backend_init();
    auto r = std::make_unique<runtime>();
    auto mp = llama_model_default_params();
    if (!cpu && !llama_supports_gpu_offload()) return nullptr;
    mp.n_gpu_layers = cpu ? 0 : 99;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    r->placement[0] = {spill
        ? R"(blk\.([0-6]|1[89]|2[0-3])\.ffn_.*_exps\.weight)"
        : R"(blk\.([0-5]|1[89]|2[0-3])\.ffn_.*_exps\.weight)", ggml_backend_cpu_buffer_type()};
    if (!cpu) {
        auto gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!gpu) return nullptr;
        r->placement[1] = {R"(token_embd\.weight)", ggml_backend_dev_buffer_type(gpu)};
    }
    mp.tensor_buft_overrides = r->placement;
    r->model = llama_model_load_from_file(path, mp);
    if (!r->model || r->model->arch != LLM_ARCH_INKLING2_LOOP) return nullptr;
    auto cp = llama_context_default_params();
    cp.n_ctx = capacity;
    cp.n_seq_max = 28;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_outputs_max = 28;
    cp.n_outputs_max_per_seq = 1;
    cp.kv_unified = shared != 0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    r->ctx = llama_init_from_model(r->model, cp);
    if (!r->ctx) return nullptr;
    return r.release();
} catch (...) { return nullptr; }

API int inky_limit(runtime * r) { return r->ctx->n_ctx_seq(); }

API size_t inky_memory(runtime * r, int cache) try {
    size_t bytes = 0;
    for (const auto & [type, sizes] : r->ctx->memory_breakdown()) {
        if (cache) bytes += sizes.context;
        else if (!ggml_backend_buft_is_host(type)) bytes += sizes.total();
    }
    return bytes;
} catch (...) { return 0; }

API void inky_close(runtime * r) { delete r; }
API const llama_vocab * inky_vocab(runtime * r) { return llama_model_get_vocab(r->model); }

API int inky_copy(runtime * r, int src, int dst) try {
    auto mem = llama_get_memory(r->ctx);
    if (!llama_memory_seq_rm(mem, dst, -1, -1)) return -1;
    if (src >= 0) llama_memory_seq_cp(mem, src, dst, -1, -1);
    return 0;
} catch (...) { return -1; }

API int inky_decode(runtime * r, int passes, int n, int * ids, int * seq, int * pos, float * out) try {
    if (passes < 1 || passes > 6 || n < 1 || n > 128) return -1;
    r->ctx->inky_set_passes(passes);
    llama_seq_id * lanes[128];
    int32_t counts[128];
    int8_t logits[128];
    for (int i = 0; i < n; ++i) {
        lanes[i] = seq + i;
        counts[i] = 1;
        logits[i] = out && (i == n-1 || seq[0] != seq[n-1]);
    }
    llama_batch b = {n, ids, nullptr, pos, counts, lanes, logits};
    int rc = llama_decode(r->ctx, b);
    if (rc) return rc;
    if (out) {
        const int v = llama_vocab_n_tokens(inky_vocab(r));
        for (int i = 0; i < n; ++i) if (logits[i]) {
            auto row = llama_get_logits_ith(r->ctx, i);
            if (!row) return -1;
            std::copy_n(row, v, out);
            out += v;
        }
    }
    return 0;
} catch (...) { return -1; }
