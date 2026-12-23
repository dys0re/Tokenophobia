#pragma once
#include "core/abi/scalar.hpp"
#include "core/host/status.hpp"
#include <array>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace tp::motor {
// Small strict JSON reader shared by tokenizer and checkpoint metadata loading.
namespace detail {
struct Json {
    enum class Kind { Null, String, Number, Object, Array, Boolean } kind = Kind::Null;
    std::string scalar;
    std::map<std::string, Json> object;
    std::vector<Json> array;
    const Json& at(const std::string& key) const;
    std::uint64_t integer() const;
    static Json parse(std::string_view text);
};
}
class MotorLexicon {
public:
    static constexpr unsigned count = 512, hidden = 4096, vocab = 248320;
    tp::host::Status load(const std::string& path);
    tp::host::Status load_tokenizer(const std::string& path);
    int local_id(tp::abi::TokenId id) const;
    const std::string& text(tp::abi::TokenId id) const;
    bool ready() const { return weights.size() == std::size_t(count)*hidden; }
    bool strings_ready() const { return strings_ready_; }
    std::array<std::uint32_t, count> local_to_global{};
    std::vector<std::int32_t> global_to_local;
    std::vector<std::uint16_t> weights;
    std::array<std::string, count> token_strings{};
private:
    bool strings_ready_ = false;
};
}
