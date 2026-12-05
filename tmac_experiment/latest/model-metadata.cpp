#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

static void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

int main(int argc, char ** argv) {
    try {
        require(argc == 2, "usage: tmac-model-metadata MODEL");
        std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_from_file(argv[1], {true, nullptr}), gguf_free);
        require(bool(model), "GGUF metadata load failed");
        const auto arch = gguf_find_key(model.get(), "general.architecture");
        const auto layers = gguf_find_key(model.get(), "llama.block_count");
        require(arch >= 0 && gguf_get_kv_type(model.get(), arch) == GGUF_TYPE_STRING, "missing architecture string");
        require(layers >= 0 && gguf_get_kv_type(model.get(), layers) == GGUF_TYPE_UINT32, "missing layer count");
        require(!strcmp(gguf_get_val_str(model.get(), arch), "llama") && gguf_get_val_u32(model.get(), layers) == 32, "expected 32-layer Llama-3-8B");
        struct shape { const char * projection; int k, m; };
        const shape shapes[] = {{"attn_q", 4096, 4096}, {"attn_k", 4096, 1024}, {"attn_v", 4096, 1024},
                                {"attn_output", 4096, 4096}, {"ffn_gate", 4096, 14336}, {"ffn_up", 4096, 14336},
                                {"ffn_down", 14336, 4096}};
        std::printf("{\"status\":\"pass\",\"architecture\":\"llama\",\"layers\":32,\"target_tensors\":[");
        bool first = true;
        for (int layer = 0; layer < 32; ++layer) {
            for (const auto & s : shapes) {
                const std::string name = "blk." + std::to_string(layer) + "." + s.projection + ".weight";
                const auto id = gguf_find_tensor(model.get(), name.c_str());
                require(id >= 0, ("missing projection: " + name).c_str());
                const auto * dims = gguf_get_tensor_ne(model.get(), id);
                require(gguf_get_tensor_type(model.get(), id) == GGML_TYPE_Q4_0 && dims[0] == s.k && dims[1] == s.m && dims[2] == 1 && dims[3] == 1,
                        ("incompatible Q4_0 shape: " + name).c_str());
                std::printf("%s{\"name\":\"%s\",\"K\":%d,\"M\":%d,\"format\":\"Q4_0\"}", first ? "" : ",", name.c_str(), s.k, s.m);
                first = false;
            }
        }
        std::printf("]}\n");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "tmac-model-metadata: %s\n", error.what());
        return 1;
    }
}
