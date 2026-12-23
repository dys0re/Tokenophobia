#include "arena/binding/arena.hpp"
#include "arena/image/image.hpp"
#include "arena/residency/solver.hpp"
#include "arena/staging/staging.hpp"
#include "core/host/device_probe.hpp"
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <limits>
#include <filesystem>
#include <chrono>
using namespace tp;
static void check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
static void require(host::Status status) { if (!status) throw std::runtime_error(status.message()); }
static void cuda_check(cudaError_t value) { require(host::Status::cuda(value,"E2E CUDA operation")); }
static void refresh_checksum(arena::BinaryImage& image) {
    std::uint64_t hash=14695981039346656037ull;
    for (std::size_t i=0;i<image.size();++i) hash=(hash^((i>=16 && i<24) ? 0 : std::to_integer<unsigned char>(image[i])))*1099511628211ull;
    std::memcpy(image.data()+16,&hash,sizeof(hash));
}
static void round_trip(const arena::MemoryPlan& plan) {
    arena::BinaryImage bytes,again;
    require(arena::serialize_memory_plan(plan,bytes));
    arena::MemoryPlan decoded;
    require(arena::deserialize_memory_plan(bytes,decoded));
    require(arena::serialize_memory_plan(decoded,again));
    check(bytes==again,".tpmemory round trip");
    for (std::size_t i=0;i<bytes.size();++i) {
        check(!arena::deserialize_memory_plan(std::span(bytes).first(i),decoded),"truncated memory image accepted");
        auto corrupt=bytes; corrupt[i]^=std::byte{0x80};
        check(!arena::deserialize_memory_plan(corrupt,decoded),"corrupt memory image accepted");
    }
    auto bad=bytes;
    abi::MemoryPlanHeader header{}; std::memcpy(&header,bad.data(),sizeof(header));
    header.record_count=UINT32_MAX; std::memcpy(bad.data(),&header,sizeof(header)); refresh_checksum(bad);
    check(!arena::deserialize_memory_plan(bad,decoded),"memory count overflow accepted");
    bad=bytes; abi::AllocationRecord record{};
    std::memcpy(&record,bad.data()+sizeof(header),sizeof(record));
    record.offset=UINT64_MAX-255; std::memcpy(bad.data()+sizeof(header),&record,sizeof(record)); refresh_checksum(bad);
    check(!arena::deserialize_memory_plan(bad,decoded),"checksummed invalid layout accepted");

    arena::Manifest manifest; manifest.weights_bytes=plan.arena_bytes;
    for (const auto& allocation:plan.allocations) {
        abi::ManifestTensorRecord tensor{};
        auto name="partition_"+std::to_string(static_cast<unsigned>(allocation.partition));
        std::memcpy(tensor.name,name.c_str(),name.size()+1);
        tensor.offset=allocation.offset; tensor.bytes=allocation.bytes;
        tensor.rank=1; tensor.dtype=abi::DType::U8;
        tensor.extent[0]=256; tensor.stride_bytes[0]=1;
        manifest.tensors.push_back(tensor);
    }
    arena::Manifest manifest_copy;
    require(arena::serialize_manifest(manifest,bytes)); require(arena::deserialize_manifest(bytes,manifest_copy));
    require(arena::serialize_manifest(manifest_copy,again)); check(bytes==again,".tpmanifest round trip");
    for (std::size_t i=0;i<bytes.size();++i) {
        check(!arena::deserialize_manifest(std::span(bytes).first(i),manifest_copy),"truncated manifest accepted");
        auto corrupt=bytes; corrupt[i]^=std::byte{1};
        check(!arena::deserialize_manifest(corrupt,manifest_copy),"corrupt manifest accepted");
    }
    bad=bytes; abi::ManifestHeader mh{}; std::memcpy(&mh,bad.data(),sizeof(mh));
    mh.record_count=UINT32_MAX; std::memcpy(bad.data(),&mh,sizeof(mh)); refresh_checksum(bad);
    check(!arena::deserialize_manifest(bad,manifest_copy),"manifest count overflow accepted");
    bad=bytes; abi::ManifestTensorRecord tensor{};
    std::memcpy(&tensor,bad.data()+sizeof(mh),sizeof(tensor)); tensor.offset=UINT64_MAX-255;
    std::memcpy(bad.data()+sizeof(mh),&tensor,sizeof(tensor)); refresh_checksum(bad);
    check(!arena::deserialize_manifest(bad,manifest_copy),"manifest overflowing bounds accepted");
    auto invalid=manifest; invalid.tensors[1].offset=invalid.tensors[0].offset;
    check(!arena::validate_manifest(invalid),"overlapping manifest accepted");
    invalid=manifest; invalid.tensors[0].rank=4;
    for (auto& extent:invalid.tensors[0].extent) extent=UINT32_MAX;
    check(!arena::validate_manifest(invalid),"manifest extent overflow accepted");
    // Exercise actual file I/O; temporary images are removed before returning.
    auto path=std::filesystem::temp_directory_path()/("tp-track-a-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".tpmanifest");
    require(arena::write_image(path.string(),bytes));
    auto status=arena::read_image(path.string(),again); std::filesystem::remove(path); require(status);
    check(bytes==again,"binary file round trip");
}
int main() try {
    abi::DeviceSpec spec{}; require(host::probe_device(0,spec));
    std::cout << host::format_device_spec(spec) << '\n';
    for (auto usable:{15923ull,23500ull,79000ull}) {
        auto synthetic=spec; synthetic.vram_bytes=synthetic.usable_vram_bytes=usable*arena::kMiB;
        abi::TargetProfile profile{}; require(arena::solve_target_profile(synthetic,{},profile));
        arena::MemoryPlan plan; require(arena::build_memory_plan(profile,plan)); require(arena::validate_memory_plan(plan));
        round_trip(plan);
        std::cout << usable << " MiB full plan: validation and binary integrity passed\n";
    }
    arena::SolverOptions options; options.allow_scaled_smoke_plan=true; options.scale_budget_bytes=256*arena::kMiB;
    abi::TargetProfile profile{}; require(arena::solve_target_profile(spec,options,profile));
    check(profile.reserved==abi::kScaledSmokeProfile,"smoke profile must be marked");
    arena::MemoryPlan plan; require(arena::build_memory_plan(profile,plan)); require(arena::validate_memory_plan(plan));
    arena::Arena gpu;
    check(!gpu.seal(),"unallocated arena sealed");
    require(gpu.allocate(plan));
    check(!gpu.allocate(plan),"incremental arena allocation accepted");
    const auto& bindings=gpu.bindings();
    const abi::DeviceAddr addresses[]={bindings.model,bindings.tape,bindings.frontiers,bindings.journal,
        bindings.readouts,bindings.frames,bindings.workspace,bindings.control};
    for (auto address:addresses) check(address && !(address&255) && address>=gpu.base() && address<=gpu.base()+gpu.size()-256,"binding outside one aligned allocation");
    require(gpu.verify_canaries());
    // Check every guard, on both sides of every partition, including the last byte.
    for (const auto& r:plan.allocations) for (unsigned side=0;side<2;++side) {
        auto offset=(side ? r.offset+r.bytes : r.offset-r.guard_bytes)+255;
        auto* address=reinterpret_cast<void*>(gpu.base()+offset);
        unsigned char original=0; cuda_check(cudaMemcpy(&original,address,1,cudaMemcpyDeviceToHost));
        unsigned char bad=original^0xff; cuda_check(cudaMemcpy(address,&bad,1,cudaMemcpyHostToDevice));
        check(gpu.verify_canaries().code()==host::StatusCode::kCanaryCorrupt,"canary corruption undetected");
        check(gpu.seal().code()==host::StatusCode::kCanaryCorrupt,"corrupt arena sealed");
        cuda_check(cudaMemcpy(address,&original,1,cudaMemcpyHostToDevice)); require(gpu.verify_canaries());
    }
    arena::Staging staging; require(staging.initialize(4096));
    host::CudaStream stream; require(stream.create());
    host::CudaStream readback_stream; require(readback_stream.create());
    // Exercise host-pinned fallback staging into existing workspace, no extra GPU owner.
    void* fallback=nullptr; std::size_t fallback_bytes=0;
    require(staging.acquire_fallback(0,fallback,fallback_bytes));
    check(fallback_bytes==4096,"fallback size"); std::memset(fallback,0x37,32);
    require(staging.upload_fallback(0,bindings.workspace,32,stream.get()));
    abi::DeviceStepControlBlock* input=nullptr; require(staging.acquire(0,input));
    unsigned char fallback_result[32]{};
    cuda_check(cudaMemcpy(fallback_result,reinterpret_cast<void*>(bindings.workspace),32,cudaMemcpyDeviceToHost));
    for (auto value:fallback_result) check(value==0x37,"fallback staging mismatch");
    require(gpu.seal());
    check(gpu.allocate(plan).code()==host::StatusCode::kArenaSealed,"post-SEAL allocation accepted");
    check(gpu.rebind().code()==host::StatusCode::kArenaSealed,"post-SEAL rebind accepted");
    check(gpu.write_partition(abi::PartitionId::Weights,0,nullptr,0).code()==host::StatusCode::kArenaSealed,"post-SEAL mutation accepted");
    // A sealed allocation still permits dynamic control updates through immutable bindings.
    abi::DeviceStepControlBlock outputs{}; outputs.accepted_len=3; outputs.status=17; outputs.error_code=23; outputs.reserved[0]=0x12345678;
    cuda_check(cudaMemcpy(reinterpret_cast<void*>(bindings.control),&outputs,sizeof(outputs),cudaMemcpyHostToDevice));
    for (unsigned round=0;round<6;++round) {
        auto slot=round%2; require(staging.acquire(slot,input));
        *input={}; input->step_id=round+1; input->transaction_id=100+round;
        input->tape_capacity=profile.max_tape_len; input->token_count=1; input->input_tokens=bindings.workspace;
        input->accepted_len=999; input->status=999; input->error_code=999; input->reserved[0]=999;
        auto expected=*input; expected.accepted_len=outputs.accepted_len; expected.status=outputs.status;
        expected.error_code=outputs.error_code; expected.reserved[0]=outputs.reserved[0];
        require(staging.upload(slot,bindings.control,stream.get()));
        check(!staging.upload(slot,bindings.control,stream.get()),"in-flight slot reused");
        require(staging.download(slot,bindings.control,readback_stream.get()));
        const abi::DeviceStepControlBlock* output=nullptr; require(staging.result(slot,output));
        check(std::memcmp(output,&expected,sizeof(expected))==0,"pinned control round trip or output preservation failed");
    }
    require(gpu.verify_canaries());
    std::cout << "Scaled GPU arena " << gpu.size() << " bytes: one-shot bindings, all canaries, corruption detection, SEAL and pinned double-buffer passed\n";
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
