#pragma once
#include "arena/layout/memory_plan.hpp"
#include "core/abi/control.hpp"
#include "core/host/handles.hpp"
namespace tp::arena {
class Arena {
public:
    Arena() = default;
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    Arena(Arena&&) = delete;
    Arena& operator=(Arena&&) = delete;
    host::Status allocate(const MemoryPlan&);
    host::Status rebind();
    host::Status write_partition(abi::PartitionId, std::uint64_t offset, const void* data, std::uint64_t bytes);
    host::Status verify_canaries() const;
    host::Status seal();
    const abi::DeviceBindings& bindings() const { return bindings_; }
    abi::DeviceAddr base() const { return reinterpret_cast<abi::DeviceAddr>(storage_.data()); }
    std::uint64_t size() const { return storage_.size(); }
    const MemoryPlan& plan() const { return plan_; }
    bool sealed() const { return sealed_; }
    static unsigned char canary_byte(abi::PartitionId, unsigned side, std::uint64_t index);
private:
    host::DeviceBuffer storage_;
    MemoryPlan plan_;
    abi::DeviceBindings bindings_{};
    bool sealed_ = false;
};
}
