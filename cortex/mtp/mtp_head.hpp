#pragma once
#include "core/host/status.hpp"
#include <cuda_bf16.h>
#include <memory>
#include <string>

namespace tp::cortex {
// Caller owns cache storage and valid-prefix length, independently of position.
struct MtpKVCache {
    __nv_bfloat16 *keys{}, *values{};
    int capacity{}, past_len{};
};
// One owner stream; all storage is prepared at initialize, no runtime allocations.
// No dependency on motor, trunk, tape, GDN or cortex/attention.
class MtpHead {
public:
    MtpHead();
    ~MtpHead();
    MtpHead(const MtpHead&) = delete;
    MtpHead& operator=(const MtpHead&) = delete;
    host::Status initialize(const std::string& safetensors_path);
    host::Status predict_next_hidden(const __nv_bfloat16* prev_hidden,
        const __nv_bfloat16* token_embed, int position_id, MtpKVCache cache,
        __nv_bfloat16* out_hidden, cudaStream_t stream);
    std::size_t tensor_count() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
