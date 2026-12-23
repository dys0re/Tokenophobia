#include "retina/transport/shm_transport.hpp"
#include "core/abi/scalar.hpp"
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
namespace tp::retina {
using tp::host::Status;
using tp::host::StatusCode;
ShmTransport::~ShmTransport() { reset(); }
ShmTransport::ShmTransport(ShmTransport&& other) noexcept { *this = std::move(other); }
ShmTransport& ShmTransport::operator=(ShmTransport&& other) noexcept {
    if (this != &other) {
        reset();
        base_ = std::exchange(other.base_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
        slot_bytes_ = std::exchange(other.slot_bytes_, 0);
        stride_ = std::exchange(other.stride_, 0);
        count_ = std::exchange(other.count_, 0);
        name_ = std::move(other.name_);
        owner_ = std::exchange(other.owner_, false);
        pinned_ = std::exchange(other.pinned_, false);
    }
    return *this;
}
void ShmTransport::reset() noexcept {
    if (pinned_) cudaHostUnregister(base_);
    if (base_) munmap(base_, bytes_);
    if (owner_) shm_unlink(name_.c_str());
    base_ = nullptr; bytes_ = slot_bytes_ = stride_ = count_ = 0;
    pinned_ = owner_ = false; name_.clear();
}
Status ShmTransport::init(const ShmConfig& c) {
    if (base_ || c.name.size() < 2 || c.name[0] != '/' ||
        c.name.find('/', 1) != std::string::npos || !c.slot_count)
        return {StatusCode::kInvalidArgument, "invalid SHM configuration or already initialized"};
    const std::uint64_t payload = c.slot_bytes ? c.slot_bytes :
        std::uint64_t(c.max_pitch) * c.max_height;
    const auto stride = tp::abi::align_up_u64(payload);
    if (!payload || !stride || stride > std::uint64_t(std::numeric_limits<off_t>::max()) / c.slot_count ||
        stride > std::numeric_limits<std::size_t>::max() / c.slot_count)
        return {StatusCode::kInvalidArgument, "SHM size overflow"};
    const auto bytes = std::size_t(stride * c.slot_count);
    int fd = shm_open(c.name.c_str(), O_RDWR | (c.create ? O_CREAT | O_EXCL : 0), 0600);
    if (fd < 0) return {StatusCode::kInvalidState, std::string("shm_open: ") + std::strerror(errno)};
    name_ = c.name; owner_ = c.create;
    struct stat info {};
    if ((c.create && ftruncate(fd, static_cast<off_t>(bytes)) != 0) ||
        fstat(fd, &info) != 0 || info.st_size < static_cast<off_t>(bytes)) {
        close(fd); reset();
        return {StatusCode::kInvalidState, "SHM truncate/stat/size failure"};
    }
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { reset(); return {StatusCode::kInsufficientMemory, "mmap failed"}; }
    base_ = p; bytes_ = bytes; slot_bytes_ = payload; stride_ = stride; count_ = c.slot_count;
    auto error = cudaHostRegister(base_, bytes_, cudaHostRegisterPortable);
    if (error != cudaSuccess) { reset(); return Status::cuda(error, "cudaHostRegister SHM"); }
    pinned_ = true;
    return {};
}
void* ShmTransport::slot_ptr(std::uint32_t i) const {
    return i < count_ ? static_cast<unsigned char*>(base_) + i * stride_ : nullptr;
}
}
