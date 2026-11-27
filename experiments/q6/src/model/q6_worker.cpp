#include <algorithm>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "llama.h"

namespace {

void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int read_int(std::istream & input) {
    int value = 0;
    require(bool(input >> value), "expected an integer");
    return value;
}

class Verifier {
public:
    Verifier(llama_model * model, int context_size, int max_nodes)
        : vocab_size(llama_vocab_n_tokens(llama_model_get_vocab(model))),
          max_nodes(max_nodes) {
        auto params = llama_context_default_params();
        params.n_ctx = context_size;
        params.n_batch = context_size;
        params.n_seq_max = max_nodes + 1;
        params.kv_unified = true;
        context.reset(llama_init_from_model(model, params));
        require(bool(context), "could not create the llama.cpp context");
        batch.reset(llama_batch_ext_init(context.get()));
        require(bool(batch), "could not create the llama.cpp batch");
    }

    void reset(std::istream & input) {
        llama_memory_clear(memory(), false);
        llama_batch_ext_clear(batch.get());
        const int length = read_int(input);
        require(length >= 0 && unsigned(length) < llama_n_ctx(context.get()), "invalid prefix length");
        for (int pos = 0; pos < length; ++pos) {
            add(read_int(input), pos, {0}, false);
        }
        if (length != 0) {
            decode();
        }
    }

    std::vector<llama_token> evaluate(std::istream & input) {
        const int prefix_length = read_int(input);
        const int leaves = read_int(input);
        const int count = read_int(input);
        require(leaves > 0 && leaves <= count && count <= max_nodes, "invalid tree size");
        for (int seq = 1; seq <= leaves; ++seq) {
            if (prefix_length != 0) {
                llama_memory_seq_cp(memory(), 0, seq, 0, prefix_length);
            }
        }
        llama_batch_ext_clear(batch.get());
        for (int index = 0; index < count; ++index) {
            const int token = read_int(input);
            const int pos = read_int(input);
            const int width = read_int(input);
            require(width > 0 && width <= leaves, "invalid node membership");
            std::vector<llama_seq_id> sequences;
            for (int i = 0; i < width; ++i) {
                const int seq = read_int(input);
                require(seq > 0 && seq <= leaves, "invalid sequence ID");
                sequences.push_back(seq);
            }
            add(token, pos, sequences, true);
        }
        decode();
        std::vector<llama_token> selection;
        for (int index = 0; index < count; ++index) {
            selection.push_back(greedy(index));
        }
        return selection;
    }

    llama_token step(std::istream & input) {
        const int token = read_int(input);
        const int position = read_int(input);
        llama_batch_ext_clear(batch.get());
        add(token, position, {0}, true);
        decode();
        return greedy(0);
    }

    void retain(std::istream & input) {
        const int sequence = read_int(input);
        const int length = read_int(input);
        require(llama_memory_seq_rm(memory(), sequence, length, -1), "could not trim candidate KV");
        require(llama_memory_seq_rm(memory(), 0, -1, -1), "could not replace prefix KV");
        llama_memory_seq_cp(memory(), sequence, 0, 0, length);
        llama_memory_seq_keep(memory(), 0);
        require(llama_memory_seq_pos_max(memory(), 0) == length - 1, "invalid retained KV length");
    }

private:
    llama_token greedy(int index) const {
        const auto * row = llama_get_logits_ith(context.get(), index);
        require(row != nullptr, "missing logits row");
        return llama_token(std::max_element(row, row + vocab_size) - row);
    }

    llama_memory_t memory() const {
        return llama_get_memory(context.get());
    }

    void add(llama_token token, llama_pos pos, const std::vector<llama_seq_id> & sequences, bool logits) {
        require(token >= 0 && token < vocab_size, "token ID outside model vocabulary");
        require(pos >= 0 && unsigned(pos) < llama_n_ctx(context.get()), "position outside context");
        int index = llama_batch_ext_add_token(batch.get(), sequences.front(), token);
        require(index >= 0, "could not add token");
        for (size_t i = 1; i < sequences.size(); ++i) {
            require(llama_batch_ext_add_seq(batch.get(), index, sequences[i]), "could not share node");
        }
        require(llama_batch_ext_set_pos(batch.get(), index, &pos), "could not set position");
        require(llama_batch_ext_set_output_logits(batch.get(), index, logits), "could not set logits flag");
    }

    void decode() {
        require(llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                "llama.cpp decode failed (check context size and backend logs)");
    }

    int vocab_size;
    int max_nodes;
    std::unique_ptr<llama_context, decltype(&llama_free)> context{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};
};

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::cerr << "Usage: q6_worker MODEL.gguf GPU_LAYERS CONTEXT_SIZE MAX_NODES\n";
        return 2;
    }
    llama_backend_init();
    try {
        auto params = llama_model_default_params();
        params.n_gpu_layers = std::stoi(argv[2]);
        if (params.n_gpu_layers == 0) {
            // CPU repacking can select different quantized kernels for batches and single tokens.
            params.use_extra_bufts = false;
        }
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], params), llama_model_free);
        require(bool(model), "could not load GGUF model");

        Verifier verifier(model.get(), std::stoi(argv[3]), std::stoi(argv[4]));
        std::cout << "OK" << std::endl;
        for (std::string line; std::getline(std::cin, line);) {
            std::istringstream input(line);
            std::string action;
            input >> action;
            std::vector<llama_token> selection;
            try {
                if (action == "reset") {
                    verifier.reset(input);
                } else if (action == "eval") {
                    selection = verifier.evaluate(input);
                } else if (action == "step") {
                    selection.push_back(verifier.step(input));
                } else if (action == "keep") {
                    verifier.retain(input);
                } else {
                    throw std::runtime_error("unknown worker action");
                }
                std::cout << "OK";
                for (const auto token : selection) {
                    std::cout << ' ' << token;
                }
                std::cout << std::endl;
            } catch (const std::exception & error) {
                std::cout << "ERR " << error.what() << std::endl;
            }
        }
    } catch (const std::exception & error) {
        std::cerr << "Q6 worker: " << error.what() << '\n';
        llama_backend_free();
        return 1;
    }
    llama_backend_free();
}
