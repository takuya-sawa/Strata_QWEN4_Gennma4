#pragma once

#include "strata/artifact/gguf_reader.hpp"

// Gemma 4 validation imported from takuya-sawa/Strata_QUADROP2200_Gemma4 (MIT).
namespace strata {

inline std::string check_architecture_gemma4(const GgufFile& g) {
    if (g.has_duplicate_metadata()) return "Gemma 4 GGUF has duplicate metadata keys";
    const MetaValue* arch = g.get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "gemma4")
        return "general.architecture must be the string gemma4";
    struct UIntKey { const char* name; uint64_t value; };
    static const UIntKey keys[] = {
        {"general.file_type", 2}, {"general.quantization_version", 2},
        {"gemma4.block_count", 30}, {"gemma4.context_length", 262144},
        {"gemma4.embedding_length", 2816}, {"gemma4.feed_forward_length", 2112},
        {"gemma4.attention.head_count", 16}, {"gemma4.expert_count", 128},
        {"gemma4.expert_used_count", 8}, {"gemma4.expert_feed_forward_length", 704},
        {"gemma4.attention.key_length", 512}, {"gemma4.attention.value_length", 512},
        {"gemma4.attention.key_length_swa", 256}, {"gemma4.attention.value_length_swa", 256},
        {"gemma4.attention.sliding_window", 1024}, {"gemma4.attention.shared_kv_layers", 0},
        {"gemma4.embedding_length_per_layer_input", 0}, {"gemma4.rope.dimension_count", 512},
        {"gemma4.rope.dimension_count_swa", 256},
        {"tokenizer.ggml.bos_token_id", 2}, {"tokenizer.ggml.eos_token_id", 1},
        {"tokenizer.ggml.unknown_token_id", 3}, {"tokenizer.ggml.padding_token_id", 0},
        {"tokenizer.ggml.mask_token_id", 4},
    };
    for (const auto& k : keys) {
        const MetaValue* v = g.get(k.name);
        if (!v || v->type != MetaType::U32 || v->u != k.value)
            return std::string(k.name) + " must be U32 " + std::to_string(k.value);
    }
    struct FloatKey { const char* name; float value; };
    static const FloatKey floats[] = {
        {"gemma4.rope.freq_base", 1000000.0f}, {"gemma4.rope.freq_base_swa", 10000.0f},
        {"gemma4.attention.layer_norm_rms_epsilon", 1e-6f},
        {"gemma4.final_logit_softcapping", 30.0f},
    };
    for (const auto& k : floats) {
        const MetaValue* v = g.get(k.name);
        if (!v || v->type != MetaType::F32 || v->f != static_cast<double>(k.value))
            return std::string(k.name) + " has an unexpected F32 value";
    }
    const MetaValue* tokenizer = g.get("tokenizer.ggml.model");
    if (!tokenizer || tokenizer->type != MetaType::STRING || tokenizer->s != "gemma4")
        return "tokenizer.ggml.model must be the string gemma4";
    const MetaValue* tokens = g.get("tokenizer.ggml.tokens");
    if (!tokens || tokens->type != MetaType::ARRAY || tokens->elem != MetaType::STRING || tokens->count != 262144)
        return "tokenizer.ggml.tokens must contain 262144 strings";
    struct ArrayKey { const char* name; MetaType elem; uint64_t count; };
    static const ArrayKey arrays[] = {
        {"tokenizer.ggml.scores", MetaType::F32, 262144},
        {"tokenizer.ggml.token_type", MetaType::I32, 262144},
        {"tokenizer.ggml.merges", MetaType::STRING, 514906},
    };
    for (const auto& k : arrays) {
        const MetaValue* v = g.get(k.name);
        if (!v || v->type != MetaType::ARRAY || v->elem != k.elem || v->count != k.count)
            return std::string(k.name) + " has an unexpected array type or length";
    }
    for (const auto& k : {UIntKey{"tokenizer.ggml.add_space_prefix", 0}, UIntKey{"tokenizer.ggml.add_bos_token", 1}}) {
        const MetaValue* v = g.get(k.name);
        if (!v || v->type != MetaType::BOOL || v->u != k.value)
            return std::string(k.name) + " has an unexpected BOOL value";
    }
    const MetaValue* kv = g.get("gemma4.attention.head_count_kv");
    const MetaValue* swa = g.get("gemma4.attention.sliding_window_pattern");
    if (!kv || kv->type != MetaType::ARRAY || kv->elem != MetaType::I32 || kv->count != 30 || kv->items.size() != 30)
        return "gemma4.attention.head_count_kv must be an I32 array of 30 entries";
    if (!swa || swa->type != MetaType::ARRAY || swa->elem != MetaType::BOOL || swa->count != 30 || swa->items.size() != 30)
        return "gemma4.attention.sliding_window_pattern must be a BOOL array of 30 entries";
    for (size_t i = 0; i < 30; ++i) {
        const bool full = i % 6 == 5;
        if (kv->items[i].u != (full ? 2u : 8u))
            return "gemma4.attention.head_count_kv has an unexpected entry at layer " + std::to_string(i);
        if (swa->items[i].u != (full ? 0u : 1u))
            return "gemma4.attention.sliding_window_pattern has an unexpected entry at layer " + std::to_string(i);
    }
    return {};
}

inline std::string check_gemma4_layout(const GgufModel& m) {
    std::string err = check_architecture_gemma4(m.meta());
    if (!err.empty()) return err;
    if (m.size() != 1) return "Gemma 4 layout requires a single GGUF file";
    if (m.shard(0).alignment() != 32) return "Gemma 4 layout requires 32-byte alignment";
    std::set<std::string> expected;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    auto require = [&](const std::string& name, std::vector<uint64_t> shape, uint32_t type) -> std::string {
        expected.insert(name);
        size_t shard = 0;
        const TensorInfo* t = m.find(name, &shard);
        if (!t) return "missing " + name;
        if (t->shape != shape) return name + " has an unexpected shape";
        if (t->type != type) return name + " has an unexpected type";
        if (t->offset % m.shard(shard).alignment() != 0 || !m.in_bounds(*t, shard))
            return name + " has an unaligned or out-of-bounds payload";
        spans.emplace_back(t->offset, t->offset + tensor_payload_bytes(*t));
        return {};
    };
    auto need = [&](const std::string& name, std::vector<uint64_t> shape, uint32_t type) {
        if (err.empty()) err = require(name, std::move(shape), type);
    };
    need("token_embd.weight", {2816, 262144}, 14);
    need("output_norm.weight", {2816}, 0);
    need("rope_freqs.weight", {256}, 0);
    for (int i = 0; i < 30 && err.empty(); ++i) {
        const bool full = i % 6 == 5;
        const uint64_t head = full ? 512 : 256, nkv = full ? 2 : 8;
        const std::string p = "blk." + std::to_string(i) + ".";
        need(p + "attn_q.weight", {2816, head * 16}, 2);
        need(p + "attn_k.weight", {2816, head * nkv}, 2);
        if (!full) need(p + "attn_v.weight", {2816, head * nkv}, 2);
        need(p + "attn_output.weight", {head * 16, 2816}, 2);
        need(p + "attn_q_norm.weight", {head}, 0);
        need(p + "attn_k_norm.weight", {head}, 0);
        for (const char* n : {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight",
                              "post_ffw_norm.weight", "post_ffw_norm_1.weight", "post_ffw_norm_2.weight",
                              "pre_ffw_norm_2.weight", "ffn_gate_inp.scale"})
            need(p + n, {2816}, 0);
        need(p + "layer_output_scale.weight", {1}, 0);
        need(p + "ffn_gate_inp.weight", {2816, 128}, 0);
        need(p + "ffn_down_exps.scale", {128}, 0);
        need(p + "ffn_gate.weight", {2816, 2112}, 2);
        need(p + "ffn_up.weight", {2816, 2112}, 2);
        need(p + "ffn_down.weight", {2112, 2816}, 2);
        need(p + "ffn_gate_up_exps.weight", {2816, 1408, 128}, 2);
        need(p + "ffn_down_exps.weight", {704, 2816, 128}, 2);
    }
    if (!err.empty()) return err;
    for (const auto& t : m.shard(0).tensors())
        if (!expected.count(t.name)) return "unexpected tensor " + t.name;
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1; i < spans.size(); ++i)
        if (spans[i].first < spans[i - 1].second) return "overlapping Gemma 4 tensor payloads";
    return {};
}

}  // namespace strata
