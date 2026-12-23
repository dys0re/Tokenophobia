#include "arena/staging/staging.hpp"
#include <cstring>
#include <limits>
namespace tp::arena {
namespace {
using host::Status; using host::StatusCode;
using Control=abi::DeviceStepControlBlock;
}
Staging::~Staging() { for (unsigned i=0;i<2;++i) if (pending_[i]) cudaEventSynchronize(events_[i].get()); }
Status Staging::initialize(std::size_t bytes) {
    if (controls_.data() || !bytes || bytes>std::numeric_limits<std::size_t>::max()/2)
        return {StatusCode::kInvalidState,"staging already initialized or invalid size"};
    auto status=controls_.allocate(4*sizeof(Control)); if (!status) return status;
    status=fallback_.allocate(2*bytes); if (!status) return status;
    for (auto& event:events_) { status=event.create(); if (!status) return status; }
    std::memset(controls_.data(),0,controls_.size());
    fallback_slot_bytes_=bytes; initialized_=true; return {};
}
Status Staging::wait(unsigned slot) {
    if (!initialized_ || slot>=2) return {StatusCode::kInvalidArgument,"invalid staging slot"};
    if (pending_[slot]) {
        auto status=Status::cuda(cudaEventSynchronize(events_[slot].get()),"wait staging slot");
        if (!status) return status;
        pending_[slot]=false;
    }
    return {};
}
Status Staging::acquire(unsigned slot, Control*& input) {
    auto status=wait(slot); if (!status) return status;
    input=static_cast<Control*>(controls_.data())+slot; acquired_[slot]=true; return {};
}
Status Staging::upload(unsigned slot, abi::DeviceAddr control, cudaStream_t stream) {
    if (!initialized_ || slot>=2 || !acquired_[slot] || pending_[slot] || !control || (control&255))
        return {StatusCode::kInvalidState,"staging slot not acquired or control misaligned"};
    auto* input=reinterpret_cast<const unsigned char*>(controls_.data())+slot*sizeof(Control);
    auto* output=reinterpret_cast<unsigned char*>(control);
    // Device-written accepted_len/status/error_code and reserved results survive H2D.
    constexpr std::size_t ranges[][2]={{0,68},{72,32},{112,64}};
    for (const auto& range:ranges) {
        auto status=Status::cuda(cudaMemcpyAsync(output+range[0],input+range[0],range[1],cudaMemcpyHostToDevice,stream),"stage control inputs");
        if (!status) { cudaStreamSynchronize(stream); return status; }
    }
    auto status=Status::cuda(cudaEventRecord(events_[slot].get(),stream),"record staging upload");
    if (!status) { cudaStreamSynchronize(stream); return status; }
    pending_[slot]=true; acquired_[slot]=false; return {};
}
Status Staging::download(unsigned slot, abi::DeviceAddr control, cudaStream_t stream) {
    if (!initialized_ || slot>=2 || !control || (control&255)) return {StatusCode::kInvalidArgument,"invalid staging readback"};
    if (pending_[slot]) {
        auto status=Status::cuda(cudaStreamWaitEvent(stream,events_[slot].get(),0),"wait staging upload"); if (!status) return status;
    }
    auto* output=static_cast<Control*>(controls_.data())+2+slot;
    auto status=Status::cuda(cudaMemcpyAsync(output,reinterpret_cast<const void*>(control),sizeof(Control),cudaMemcpyDeviceToHost,stream),"stage control readback");
    if (!status) return status;
    status=Status::cuda(cudaEventRecord(events_[slot].get(),stream),"record staging readback");
    if (!status) { cudaStreamSynchronize(stream); return status; }
    pending_[slot]=true; acquired_[slot]=false; return {};
}
Status Staging::result(unsigned slot, const Control*& output) {
    auto status=wait(slot); if (!status) return status;
    output=static_cast<const Control*>(controls_.data())+2+slot; return {};
}
Status Staging::acquire_fallback(unsigned slot, void*& data, std::size_t& bytes) {
    auto status=wait(slot); if (!status) return status;
    data=static_cast<unsigned char*>(fallback_.data())+slot*fallback_slot_bytes_;
    bytes=fallback_slot_bytes_; acquired_[slot]=true; return {};
}
Status Staging::upload_fallback(unsigned slot, abi::DeviceAddr destination, std::size_t bytes, cudaStream_t stream) {
    if (!initialized_ || slot>=2 || !acquired_[slot] || pending_[slot] || !destination || bytes>fallback_slot_bytes_)
        return {StatusCode::kInvalidState,"invalid fallback upload"};
    auto* data=static_cast<unsigned char*>(fallback_.data())+slot*fallback_slot_bytes_;
    auto status=Status::cuda(cudaMemcpyAsync(reinterpret_cast<void*>(destination),data,bytes,cudaMemcpyHostToDevice,stream),"stage fallback bytes");
    if (!status) return status;
    status=Status::cuda(cudaEventRecord(events_[slot].get(),stream),"record fallback upload");
    if (!status) { cudaStreamSynchronize(stream); return status; }
    pending_[slot]=true; acquired_[slot]=false; return {};
}
}
