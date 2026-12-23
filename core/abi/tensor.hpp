#pragma once
#include "core/abi/scalar.hpp"

namespace tp::abi {
struct alignas(16) BufferView { DeviceAddr data; std::uint64_t bytes; };
enum class NVFP4Layout : std::uint32_t { RowMajorLowNibbleFirst = 1 };
struct alignas(16) TensorView {
    DeviceAddr data;
    std::uint64_t bytes;
    std::uint32_t extent[4], stride_bytes[4];
    DType dtype;
    std::uint16_t rank;
    std::uint32_t layout;
    std::uint64_t reserved;
};
struct alignas(16) QuantizedWeightView {
    TensorView payload, block_scales;
    DeviceAddr tensor_scales;
    std::uint32_t block_size, packing_id;
};
static_assert(sizeof(BufferView) == 16 && std::is_trivially_copyable_v<BufferView>);
static_assert(sizeof(TensorView) == 64 && std::is_trivially_copyable_v<TensorView>);
static_assert(sizeof(QuantizedWeightView) == 144 && std::is_trivially_copyable_v<QuantizedWeightView>);
}
