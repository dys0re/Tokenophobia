#include "arena/binding/arena.hpp"
#include <array>
#include <limits>
namespace tp::arena {
namespace {
using host::Status; using host::StatusCode;
Status sealed_error() { return {StatusCode::kArenaSealed,"arena is SEALED"}; }
void* address(abi::DeviceAddr base, std::uint64_t offset) { return reinterpret_cast<void*>(base+offset); }
}
unsigned char Arena::canary_byte(abi::PartitionId id, unsigned side, std::uint64_t i) {
    return static_cast<unsigned char>(0xa5u ^ (static_cast<unsigned>(id)*17u) ^ (side*0x5bu) ^ (i*29u));
}
Status Arena::allocate(const MemoryPlan& plan) {
    if (sealed_) return sealed_error();
    if (storage_.data()) return {StatusCode::kInvalidState,"arena already allocated"};
    auto status=validate_memory_plan(plan); if (!status) return status;
    if (plan.arena_bytes>std::numeric_limits<std::size_t>::max()) return {StatusCode::kInvalidPlan,"arena exceeds addressable size"};
    // All host-side plan storage is prepared before the sole device allocation.
    plan_=plan;
    status=storage_.allocate(static_cast<std::size_t>(plan.arena_bytes)); if (!status) return status;
    status=Status::cuda(cudaMemset(storage_.data(),0,storage_.size()),"initialize arena"); if (!status) return status;
    for (const auto& r:plan_.allocations) for (unsigned side=0;side<2;++side) {
        std::array<unsigned char,256> guard{};
        for (unsigned i=0;i<guard.size();++i) guard[i]=canary_byte(r.partition,side,i);
        auto offset=side ? r.offset+r.bytes : r.offset-r.guard_bytes;
        status=Status::cuda(cudaMemcpy(address(base(),offset),guard.data(),guard.size(),cudaMemcpyHostToDevice),"initialize canary");
        if (!status) return status;
    }
    return rebind();
}
Status Arena::rebind() {
    if (sealed_) return sealed_error();
    if (!storage_.data()) return {StatusCode::kInvalidState,"arena not allocated"};
    abi::DeviceBindings bindings{};
    for (const auto& r:plan_.allocations) {
        auto addr=base()+r.offset;
        switch (r.partition) {
            case abi::PartitionId::Weights: bindings.model=addr; break;
            case abi::PartitionId::Lexicon: bindings.readouts=addr; break;
            case abi::PartitionId::KvData: bindings.tape=addr; break;
            case abi::PartitionId::FrontierBanks: bindings.frontiers=addr; break;
            case abi::PartitionId::DeltaPrimary: bindings.journal=addr; break;
            case abi::PartitionId::FrameRing: bindings.frames=addr; break;
            case abi::PartitionId::Workspace: bindings.workspace=addr; break;
            case abi::PartitionId::Control: bindings.control=addr; break;
            default: break;
        }
    }
    bindings_=bindings; return {};
}
Status Arena::write_partition(abi::PartitionId id, std::uint64_t offset, const void* data, std::uint64_t bytes) {
    if (sealed_) return sealed_error();
    if (!storage_.data() || (!data && bytes)) return {StatusCode::kInvalidState,"invalid arena write"};
    for (const auto& r:plan_.allocations) if (r.partition==id) {
        if (offset>r.bytes || bytes>r.bytes-offset) return {StatusCode::kInvalidArgument,"partition write out of bounds"};
        return Status::cuda(cudaMemcpy(address(base(),r.offset+offset),data,static_cast<std::size_t>(bytes),cudaMemcpyHostToDevice),"write partition");
    }
    return {StatusCode::kInvalidArgument,"partition not found"};
}
Status Arena::verify_canaries() const {
    if (!storage_.data()) return {StatusCode::kInvalidState,"arena not allocated"};
    for (const auto& r:plan_.allocations) for (unsigned side=0;side<2;++side) {
        std::array<unsigned char,256> guard{};
        auto offset=side ? r.offset+r.bytes : r.offset-r.guard_bytes;
        auto status=Status::cuda(cudaMemcpy(guard.data(),address(base(),offset),guard.size(),cudaMemcpyDeviceToHost),"read canary");
        if (!status) return status;
        for (unsigned i=0;i<guard.size();++i) if (guard[i]!=canary_byte(r.partition,side,i))
            return {StatusCode::kCanaryCorrupt,"partition canary mismatch"};
    }
    return {};
}
Status Arena::seal() {
    if (sealed_) return sealed_error();
    auto status=verify_canaries(); if (!status) return status;
    sealed_=true; return {};
}
}
