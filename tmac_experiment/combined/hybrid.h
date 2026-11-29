#pragma once

#include "ggml-alloc.h"
#include "ggml-cpu-aarch64.h"
#include "ggml-cpu-traits.h"
#include <cstdlib>
#include <cstring>
#include <memory>

namespace ggml_tmac {
class native_prefill {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
    ggml_tensor * weight = nullptr;
    bool enabled;
public:
    native_prefill() {
        const char * value = std::getenv("GGML_TMAC_PREFILL_NATIVE");
        enabled = value && !std::strcmp(value, "1");
    }
    void set(const ggml_tensor * original, const void * data, size_t size) {
        if (!enabled) return;
        if (!weight) {
            ctx.reset(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}));
            GGML_ASSERT(ctx);
            weight = ggml_new_tensor_2d(ctx.get(), original->type, original->ne[0], original->ne[1]);
            ggml_set_name(weight, original->name);
            buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_aarch64_buffer_type()));
            GGML_ASSERT(buffer && weight->extra);
        }
        GGML_ASSERT(size == ggml_nbytes(weight));
        ggml_backend_tensor_set(weight, data, 0, size);
        GGML_LOG_INFO("tmac: native_prefill tensor=%s bytes=%zu buffer=CPU_AARCH64\n", original->name, ggml_backend_buffer_get_size(buffer.get()));
    }
    bool selected(const ggml_tensor * op) const { return enabled && op->src[1]->ne[1] > 1; }
    void clear(uint8_t value) {
        if (buffer) ggml_backend_buffer_clear(buffer.get(), value);
    }
    bool work_size(int threads, const ggml_tensor * op, size_t & size) const {
        GGML_ASSERT(weight);
        ggml_tensor shadow = *op;
        shadow.src[0] = weight;
        return static_cast<ggml::cpu::tensor_traits *>(weight->extra)->work_size(threads, &shadow, size);
    }
    bool compute(ggml_compute_params * params, const ggml_tensor * op) const {
        GGML_ASSERT(weight);
        ggml_tensor shadow = *op;
        shadow.src[0] = weight;
        return static_cast<ggml::cpu::tensor_traits *>(weight->extra)->compute_forward(params, &shadow);
    }
};
}
