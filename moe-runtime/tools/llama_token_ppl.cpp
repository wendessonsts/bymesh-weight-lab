// Exact-token perplexity probe for the local llama.cpp API.
//
// Unlike llama-perplexity, this utility does not tokenize text: it consumes a
// comma/whitespace-separated list of token IDs and scores tokens[1..] from the
// logits produced by tokens[..len-1].  Its CPU/KV settings intentionally match
// the bymesh single-token reference run.

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

static std::vector<llama_token> read_tokens(const char * path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error(std::string("cannot open token file: ") + path);
    }
    std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    std::replace(text.begin(), text.end(), ',', ' ');
    std::istringstream stream(text);
    std::vector<llama_token> tokens;
    int64_t token = 0;
    while (stream >> token) {
        if (token < 0 || token > std::numeric_limits<llama_token>::max()) {
            throw std::runtime_error("token ID is outside llama_token range");
        }
        tokens.push_back(static_cast<llama_token>(token));
    }
    if (!stream.eof()) {
        throw std::runtime_error("token file contains a non-numeric field");
    }
    if (tokens.size() < 2) {
        throw std::runtime_error("at least two token IDs are required");
    }
    return tokens;
}

static double logsumexp_like_rust(const float * logits, int32_t count) {
    float maximum = -std::numeric_limits<float>::infinity();
    for (int32_t index = 0; index < count; ++index) {
        maximum = std::max(maximum, logits[index]);
    }
    double total = 0.0;
    for (int32_t index = 0; index < count; ++index) {
        // Both operands are float, so subtraction rounds to f32 before the
        // conversion to double, matching src/main.rs::logsumexp exactly.
        total += std::exp(static_cast<double>(logits[index] - maximum));
    }
    return static_cast<double>(maximum) + std::log(total);
}

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr, "usage: %s MODEL.gguf TOKENS.txt [THREADS]\n", argv[0]);
        return 2;
    }

    try {
        const std::vector<llama_token> tokens = read_tokens(argv[2]);
        const int32_t threads = argc == 4 ? std::stoi(argv[3]) : 12;
        if (threads <= 0) {
            throw std::runtime_error("THREADS must be positive");
        }

        llama_backend_init();

        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = 0;
        model_params.use_mmap = true;
        model_params.use_extra_bufts = false;
        model_params.no_host = false;

        llama_model * model = llama_model_load_from_file(argv[1], model_params);
        if (model == nullptr) {
            llama_backend_free();
            throw std::runtime_error("llama_model_load_from_file failed");
        }

        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int32_t vocab_size = llama_vocab_n_tokens(vocab);
        for (llama_token token : tokens) {
            if (token < 0 || token >= vocab_size) {
                llama_model_free(model);
                llama_backend_free();
                throw std::runtime_error("token ID is outside model vocabulary");
            }
        }

        const size_t scored = tokens.size() - 1;
        if (scored > std::numeric_limits<uint32_t>::max()) {
            llama_model_free(model);
            llama_backend_free();
            throw std::runtime_error("token sequence is too long for llama context API");
        }
        llama_context_params context_params = llama_context_default_params();
        // Only tokens[0..len-2] enter the KV cache, so this is the exact
        // capacity required by the scored fixture rather than an oversized
        // context whose strides could select different CPU kernels.
        context_params.n_ctx = static_cast<uint32_t>(scored);
        context_params.n_batch = 32;
        context_params.n_ubatch = 1;
        context_params.n_seq_max = 1;
        context_params.n_outputs_max = 1;
        context_params.n_threads = threads;
        context_params.n_threads_batch = threads;
        context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        context_params.type_k = GGML_TYPE_F32;
        context_params.type_v = GGML_TYPE_F32;
        context_params.embeddings = false;
        context_params.offload_kqv = false;
        context_params.op_offload = false;
        context_params.no_perf = false;

        llama_context * context = llama_init_from_model(model, context_params);
        if (context == nullptr) {
            llama_model_free(model);
            llama_backend_free();
            throw std::runtime_error("llama_init_from_model failed");
        }
        llama_set_causal_attn(context, true);

        const auto started = std::chrono::steady_clock::now();
        double negative_log_likelihood = 0.0;
        for (size_t position = 0; position + 1 < tokens.size(); ++position) {
            llama_token input = tokens[position];
            const llama_batch batch = llama_batch_get_one(&input, 1);
            const int32_t decode_result = llama_decode(context, batch);
            if (decode_result != 0) {
                llama_free(context);
                llama_model_free(model);
                llama_backend_free();
                throw std::runtime_error(
                    "llama_decode failed at position " + std::to_string(position) +
                    " with code " + std::to_string(decode_result));
            }
            const float * logits = llama_get_logits_ith(context, -1);
            if (logits == nullptr) {
                llama_free(context);
                llama_model_free(model);
                llama_backend_free();
                throw std::runtime_error("llama_get_logits_ith returned null");
            }
            const llama_token target = tokens[position + 1];
            negative_log_likelihood +=
                logsumexp_like_rust(logits, vocab_size) - static_cast<double>(logits[target]);

            if ((position + 1) % 64 == 0) {
                std::fprintf(stderr, "scored %zu/%zu tokens\n", position + 1, tokens.size() - 1);
            }
        }
        const auto stopped = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(stopped - started).count();
        const double perplexity = std::exp(negative_log_likelihood / static_cast<double>(scored));

        std::cout << std::fixed << std::setprecision(12)
                  << "{\n"
                  << "  \"input_tokens\": " << tokens.size() << ",\n"
                  << "  \"scored_tokens\": " << scored << ",\n"
                  << "  \"context_cells\": " << context_params.n_ctx << ",\n"
                  << "  \"first_token\": " << tokens.front() << ",\n"
                  << "  \"model_bos\": " << llama_vocab_bos(vocab) << ",\n"
                  << "  \"model_add_bos\": "
                  << (llama_vocab_get_add_bos(vocab) ? "true" : "false") << ",\n"
                  << "  \"vocab_size\": " << vocab_size << ",\n"
                  << "  \"negative_log_likelihood\": " << negative_log_likelihood << ",\n"
                  << "  \"perplexity\": " << perplexity << ",\n"
                  << "  \"seconds\": " << seconds << ",\n"
                  << "  \"tokens_per_second\": " << static_cast<double>(scored) / seconds << "\n"
                  << "}\n";

        llama_perf_context_print(context);
        llama_free(context);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
