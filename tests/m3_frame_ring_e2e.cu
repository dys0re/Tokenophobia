#include "retina/ring/frame_ring.hpp"
#include "retina/preprocess/frame_preprocess.hpp"
#ifdef TP_PREPROCESS_AUDIT
#include "tests/m1_test_utils.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
using namespace tp::retina;
using tp::abi::FrameFormat;
namespace {
void require(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }
void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void check(const tp::host::Status& s) { if (!s) throw std::runtime_error(s.message()); }
struct Stream {
    cudaStream_t value {};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamSynchronize(value); cudaStreamDestroy(value); }
};
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(std::size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
std::string unique_name(const char* suffix) {
    return "/tp_m3_" + std::to_string(getpid()) + "_" + suffix;
}
std::uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
unsigned char pattern(std::size_t i, std::uint64_t id) {
    return i < 8 ? static_cast<unsigned char>(id >> (i * 8)) :
        static_cast<unsigned char>((i * 37 + id * 13 + i / 251) & 255);
}
void fill_pattern(unsigned char* p, std::size_t n, std::uint64_t id) {
    for (std::size_t i = 0; i < n; ++i) p[i] = pattern(i, id);
}
void verify_payload(const unsigned char* p, std::size_t n, std::uint64_t id) {
    for (std::size_t i = 0; i < n; ++i) require(p[i] == pattern(i, id), "host payload overwritten");
}
__global__ void verify_gpu(const unsigned char* p, std::size_t n, std::uint64_t id, unsigned* errors) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += std::size_t(blockDim.x) * gridDim.x) {
        unsigned char expected = i < 8 ? static_cast<unsigned char>(id >> (i * 8)) :
            static_cast<unsigned char>((i * 37 + id * 13 + i / 251) & 255);
        if (p[i] != expected) atomicAdd(errors, 1u);
    }
}
__global__ void wait_gate(volatile const std::uint32_t* flag) {
    while (*flag == 0) __nanosleep(1000);
}
// A mapped flag gates only GPU execution, leaving the host free to enqueue
// copies and record events without blocking on a CUDA host callback.
struct GpuGate {
    std::uint32_t* host_flag = nullptr;
    std::uint32_t* device_flag = nullptr;
    cudaStream_t stream;
    explicit GpuGate(cudaStream_t s) : stream(s) {
        check(cudaHostAlloc(&host_flag, sizeof(std::uint32_t), cudaHostAllocMapped));
        auto error = cudaHostGetDevicePointer(&device_flag, host_flag, 0);
        if (error != cudaSuccess) { cudaFreeHost(host_flag); check(error); }
        std::atomic_ref<std::uint32_t>(*host_flag).store(0, std::memory_order_relaxed);
    }
    void release() {
        std::atomic_ref<std::uint32_t>(*host_flag).store(1, std::memory_order_release);
    }
    void enqueue() {
        wait_gate<<<1, 1, 0, stream>>>(device_flag);
        check(cudaGetLastError());
    }
    ~GpuGate() {
        release();
        cudaStreamSynchronize(stream);
        cudaFreeHost(host_flag);
    }
    GpuGate(const GpuGate&) = delete;
    GpuGate& operator=(const GpuGate&) = delete;
};
void test_ring() {
    constexpr unsigned w = 128, h = 64, pitch = w * 4 + 256;
    constexpr std::size_t bytes = pitch * h;
    ShmTransport shm;
    ShmConfig cfg; cfg.name = unique_name("stress"); cfg.slot_bytes = bytes;
    check(shm.init(cfg));
    require(shm.slot_count() == 4 && shm.slot_stride() % 256 == 0, "SHM alignment");
    FrameRing ring; check(ring.init(shm));
    Stream stream;
    VitGrid grid; check(compute_vit_grid(w, h, grid));
    Device<unsigned char> before(bytes), after(bytes);
    Device<__nv_bfloat16> out(grid.elements()); Device<unsigned> errors(1);
    check(cudaMemset(errors.p, 0, sizeof(unsigned)));
    GpuGate flight_gate(stream.value), retirement_gate(stream.value);
    // CUDA lazy kernel loading may synchronize on first use. Load every kernel
    // needed behind the gate before starting any deliberately blocked GPU work.
    check(cudaMemsetAsync(after.p, 0, bytes, stream.value));
    PreprocessInput warmup {after.p, w, h, pitch, FrameFormat::BGRX8888, {}};
    check(preprocess_bf16(warmup, grid, out.p, grid.elements(), stream.value));
    verify_gpu<<<1, 1, 0, stream.value>>>(after.p, 0, 0, errors.p);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream.value));
    std::atomic<bool> first_ready{false}, held{false}, done{false};
    std::atomic<unsigned> violations{0}; std::atomic<unsigned> protected_slot{0};
    std::exception_ptr producer_error;
    // The consumer's stream is gated until all remaining producer iterations finish.
    // This deterministically tests a slot held in flight over 999 writes, without
    // depending on GPU clock frequency or scheduling luck.
    std::thread producer([&] {
        try {
            for (unsigned iteration = 0; iteration < 1000; ++iteration) {
                if (iteration == 1) while (!held.load(std::memory_order_acquire)) std::this_thread::yield();
                FrameLease l;
                while (!ring.begin_produce(l)) std::this_thread::yield();
                if (iteration && (l.slot_idx == protected_slot.load() ||
                    ring.state(protected_slot.load()) != SlotState::GPU_IN_FLIGHT)) ++violations;
                auto* p = reinterpret_cast<unsigned char*>(l.frame.planes[0]);
                fill_pattern(p, bytes, l.frame.frame_id);
                check(ring.publish(l, w, h, pitch, FrameFormat::BGRX8888, now_ns()));
                if (!iteration) first_ready.store(true, std::memory_order_release);
            }
        } catch (...) { producer_error = std::current_exception(); }
        flight_gate.release();
        done.store(true, std::memory_order_release);
    });
    // Always join/unblock the producer, even when a verification throws.
    try {
        while (!first_ready.load(std::memory_order_acquire) && !done.load()) std::this_thread::yield();
        FrameLease l; require(ring.acquire_latest(l), "stress initial acquire");
        require(l.frame.frame_id == 1, "frame ids must begin at 1");
        auto* p = reinterpret_cast<unsigned char*>(l.frame.planes[0]);
        verify_payload(p, bytes, l.frame.frame_id);
        check(cudaMemcpyAsync(before.p, p, bytes, cudaMemcpyHostToDevice, stream.value));
        flight_gate.enqueue();
        check(cudaMemcpyAsync(after.p, p, bytes, cudaMemcpyHostToDevice, stream.value));
        PreprocessInput input {after.p, w, h, pitch, FrameFormat::BGRX8888, {}};
        check(preprocess_bf16(input, grid, out.p, grid.elements(), stream.value));
        verify_gpu<<<32, 256, 0, stream.value>>>(before.p, bytes, l.frame.frame_id, errors.p);
        verify_gpu<<<32, 256, 0, stream.value>>>(after.p, bytes, l.frame.frame_id, errors.p);
        check(cudaGetLastError());
        check(ring.mark_gpu_in_flight(l.slot_idx, stream.value));
        protected_slot.store(l.slot_idx); held.store(true, std::memory_order_release);
        while (!done.load(std::memory_order_acquire)) {
            require(ring.state(l.slot_idx) == SlotState::GPU_IN_FLIGHT, "in-flight invariant");
            verify_payload(p, bytes, l.frame.frame_id);
            std::this_thread::yield();
        }
        producer.join();
        if (producer_error) std::rethrow_exception(producer_error);
        check(cudaStreamSynchronize(stream.value));
        verify_payload(p, bytes, l.frame.frame_id);
        unsigned mismatches = 0;
        check(cudaMemcpy(&mismatches, errors.p, sizeof(unsigned), cudaMemcpyDeviceToHost));
        require(!mismatches && !violations.load(), "in-flight overwrite");
        check(ring.poll_retirements());
        require(ring.state(l.slot_idx) == SlotState::FREE, "event retirement failed");
        FrameLease latest; require(ring.acquire_latest(latest), "latest missing");
        require(latest.frame.frame_id == 1000, "latest-ready did not win");
        verify_payload(reinterpret_cast<unsigned char*>(latest.frame.planes[0]), bytes, 1000);
        check(ring.retire_slot(latest.slot_idx));
        const auto& t = ring.telemetry();
        require(t.produced == 1000 && t.acquired == 2 && t.reclaimed_stale_ready > 0, "stress telemetry");
        std::cout << "Stress PASS: produced=" << t.produced << " acquired=" << t.acquired
                  << " reclaimed=" << t.reclaimed_stale_ready << " dropped=" << t.dropped_no_slot
                  << " retired=" << t.retired << " skipped=998 protected_iterations=999"
                  << " state_violations=" << violations << " GPU_payload_mismatches=" << mismatches
                  << " host_payload_mismatches=0\n";
    } catch (...) {
        held.store(true); done.store(true);
        if (producer.joinable()) producer.join();
        flight_gate.release();
        cudaStreamSynchronize(stream.value);
        throw;
    }
    // Saturation: all four acquired slots are protected; no READY victim exists.
    std::vector<FrameLease> leases(4);
    for (auto& l : leases) {
        require(ring.begin_produce(l), "saturation produce");
        check(ring.publish(l, w, h, pitch, FrameFormat::RGBX8888, now_ns()));
        require(ring.acquire_latest(l), "saturation acquire");
    }
    FrameLease rejected;
    require(!ring.begin_produce(rejected), "reclaimed ACQUIRED slot");
    for (auto& l : leases) check(ring.retire_slot(l.slot_idx));
    // Pending events cannot be retired early; repeated invalid transitions fail.
    require(ring.begin_produce(rejected), "produce after saturation");
    check(ring.publish(rejected, w, h, pitch, FrameFormat::RGBX8888, now_ns()));
    require(ring.acquire_latest(rejected), "pending event acquire");
    retirement_gate.enqueue();
    check(ring.mark_gpu_in_flight(rejected.slot_idx, stream.value));
    bool early_rejected = !ring.retire_slot(rejected.slot_idx).ok();
    check(ring.poll_retirements());
    bool protected_state = ring.state(rejected.slot_idx) == SlotState::GPU_IN_FLIGHT;
    retirement_gate.release();
    check(cudaStreamSynchronize(stream.value)); check(ring.poll_retirements());
    require(early_rejected && protected_state, "early event retirement");
    require(!ring.retire_slot(rejected.slot_idx), "double retirement accepted");
    std::cout << "Ring saturation/early-retirement PASS\n";
}
// Independent CPU path traverses raster pixels and explicitly computes output
// patch coordinates, rather than decoding the GPU's packed linear thread index.
std::vector<float> cpu_reference(const std::vector<unsigned char>& src, unsigned w, unsigned h,
                                std::size_t pitch, FrameFormat format, const VitGrid& g,
                                const std::vector<unsigned char>& cursor, const CursorOverlay& cur) {
    std::vector<float> result(g.elements());
    auto sample = [&](int x, int y, int c) -> float {
        float value = src[std::size_t(y) * pitch + x * 4 + (format == FrameFormat::BGRX8888 ? 2-c : c)];
        long long cx = static_cast<long long>(x) - (static_cast<long long>(cur.x) - cur.hotspot_x);
        long long cy = static_cast<long long>(y) - (static_cast<long long>(cur.y) - cur.hotspot_y);
        if (!cursor.empty() && cx >= 0 && cy >= 0 && cx < cur.width && cy < cur.height) {
            const auto* p = cursor.data() + std::size_t(cy) * cur.pitch + std::size_t(cx) * 4;
            value = (float(p[c]) * p[3] + value * (255-p[3])) / 255.f;
        }
        return value;
    };
    for (unsigned y = 0; y < g.height; ++y) for (unsigned x = 0; x < g.width; ++x) {
        float sx = std::clamp((float(x)+.5f) * (float(w)/g.width)-.5f, 0.f, float(w-1));
        float sy = std::clamp((float(y)+.5f) * (float(h)/g.height)-.5f, 0.f, float(h-1));
        int x0 = int(sx), y0 = int(sy), x1 = std::min(x0+1, int(w-1)), y1 = std::min(y0+1, int(h-1));
        float dx = sx-x0, dy = sy-y0;
        std::size_t patch = (((y/32) * (g.grid_w/2) + x/32) * 2 + (y/16)%2) * 2 + (x/16)%2;
        for (int c = 0; c < 3; ++c) {
            float top = sample(x0,y0,c)*(1.f-dx) + sample(x1,y0,c)*dx;
            float bottom = sample(x0,y1,c)*(1.f-dx) + sample(x1,y1,c)*dx;
            float normalized = ((top*(1.f-dy)+bottom*dy)/255.f-.5f)/.5f;
            for (int t = 0; t < 2; ++t) {
                std::size_t elem = ((c*2+t)*16 + y%16)*16 + x%16;
                result[patch*1536+elem] = normalized;
            }
        }
    }
    return result;
}
void test_pixels() {
    constexpr unsigned w = 1280, h = 720, pitch = w*4+256;
    VitGrid g; check(compute_vit_grid(w,h,g));
    require(g.width==1280 && g.height==704 && g.grid_h==44 && g.grid_w==80 &&
            g.merged_tokens==880 && g.num_patches==3520 && g.elements()==3520u*1536, "smart resize grid");
    VitGrid other;
    check(compute_vit_grid(720,1280,other)); require(other.width==704 && other.height==1280, "portrait resize");
    check(compute_vit_grid(1,1,other)); require(other.width==256 && other.height==256, "min area resize");
    check(compute_vit_grid(8192,8192,other)); require(other.width==4096 && other.height==4096, "max area resize");
    require(!compute_vit_grid(0,720,other), "zero geometry accepted");
    Stream stream;
    Device<unsigned char> raw(std::size_t(pitch)*h), cursor_device(64*48*4);
    Device<float> fp(g.elements()); Device<__nv_bfloat16> bf(g.elements());
    std::vector<unsigned char> host(std::size_t(pitch)*h), cursor(64*48*4);
    std::vector<float> actual(g.elements()); std::vector<__nv_bfloat16> actual_bf(g.elements());
    const char* names[] = {"red","green","blue","horizontal","vertical","numbered_checkerboard","cursor"};
    double overall_fp = 0, overall_bf = 0; std::uint64_t total_mismatches=0; unsigned overall_ulp=0;
    for (auto format : {FrameFormat::BGRX8888, FrameFormat::RGBX8888}) for (int mode=0; mode<7; ++mode) {
        std::fill(host.begin(),host.end(),0xD7); // Poison padding to expose pitch errors.
        for (unsigned y=0; y<h; ++y) for (unsigned x=0; x<w; ++x) {
            unsigned char rgb[3] {};
            for (int c=0; c<3; ++c) {
                unsigned value = 0;
                if (mode<3) value = mode==c ? 255 : 0;
                else if (mode==3) value=x*255/(w-1);
                else if (mode==4) value=y*255/(h-1);
                else value=((y/16)*(w/16)+x/16)*unsigned(17+c*30)+(x%16)*7+(y%16)*11;
                rgb[c]=static_cast<unsigned char>(value);
            }
            auto* p=host.data()+std::size_t(y)*pitch+x*4;
            for (int c=0;c<3;++c) p[format==FrameFormat::BGRX8888 ? 2-c : c]=rgb[c];
            p[3]=0xA9;
        }
        CursorOverlay cur {};
        if (mode==6) {
            for (unsigned y=0;y<48;++y) for (unsigned x=0;x<64;++x) {
                auto* p=cursor.data()+(y*64+x)*4;
                p[0]=255; p[1]=x*3; p[2]=y*5;
                p[3]=static_cast<unsigned char>((x%4==0) ? 0 : (x%4==1 ? 255 : (x*17+y*13)%256));
            }
            check(cudaMemcpyAsync(cursor_device.p,cursor.data(),cursor.size(),cudaMemcpyHostToDevice,stream.value));
            // Negative origin tests clipping and a nonzero hotspot.
            cur={cursor_device.p,64*4,9,7,64,48,17,11};
        }
        check(cudaMemcpyAsync(raw.p,host.data(),host.size(),cudaMemcpyHostToDevice,stream.value));
        PreprocessInput in{raw.p,w,h,pitch,format,cur,ResizeMode::Bilinear};
        require(!preprocess_fp32(in,g,fp.p,g.elements()-1,stream.value), "short output accepted");
        check(preprocess_fp32(in,g,fp.p,g.elements(),stream.value));
        check(preprocess_bf16(in,g,bf.p,g.elements(),stream.value));
        check(cudaMemcpyAsync(actual.data(),fp.p,actual.size()*sizeof(float),cudaMemcpyDeviceToHost,stream.value));
        check(cudaMemcpyAsync(actual_bf.data(),bf.p,actual_bf.size()*sizeof(__nv_bfloat16),cudaMemcpyDeviceToHost,stream.value));
        check(cudaStreamSynchronize(stream.value));
        auto reference=cpu_reference(host,w,h,pitch,format,g,mode==6?cursor:std::vector<unsigned char>{},cur);
        double max_fp=0,max_bf=0; std::uint64_t mismatches=0; unsigned max_ulp=0;
        for (std::size_t i=0;i<g.elements();++i) {
            require(std::isfinite(actual[i]), "nonfinite preprocess output");
            max_fp=std::max(max_fp,std::abs(double(actual[i])-reference[i]));
            auto expected=__float2bfloat16_rn(reference[i]);
            auto a=std::bit_cast<std::uint16_t>(actual_bf[i]), b=std::bit_cast<std::uint16_t>(expected);
            unsigned ulp = a>b ? a-b : b-a;
            max_ulp=std::max(max_ulp,ulp); mismatches+=(a!=b);
            max_bf=std::max(max_bf,std::abs(double(__bfloat162float(actual_bf[i]))-__bfloat162float(expected)));
        }
        std::cout << "Pixels " << (format==FrameFormat::BGRX8888?"BGRX":"RGBX") << '/' << names[mode]
                  << " FP32_max_abs=" << max_fp << " BF16_max_abs=" << max_bf
                  << " BF16_mismatches=" << mismatches << " BF16_max_ULP=" << max_ulp << '\n';
        require(max_fp<=1e-3 && max_ulp<=1, "pixel comparison failed");
        overall_fp=std::max(overall_fp,max_fp); overall_bf=std::max(overall_bf,max_bf);
        overall_ulp=std::max(overall_ulp,max_ulp); total_mismatches+=mismatches;
    }
    std::cout << "Pixels PASS: FP32_max_abs=" << overall_fp << " BF16_max_abs=" << overall_bf
              << " BF16_mismatches=" << total_mismatches << " BF16_max_ULP=" << overall_ulp << '\n';
}
void test_latency() {
    constexpr unsigned w=1280,h=720,pitch=w*4+256;
    ShmTransport shm; ShmConfig cfg; cfg.name=unique_name("latency"); cfg.max_pitch=pitch;
    check(shm.init(cfg)); FrameRing ring; check(ring.init(shm)); Stream stream;
    VitGrid g; check(compute_vit_grid(w,h,g));
    Device<unsigned char> raw(std::size_t(pitch)*h); Device<__nv_bfloat16> out(g.elements());
    std::vector<unsigned char> source(std::size_t(pitch)*h);
    fill_pattern(source.data(),source.size(),17);
    std::vector<double> latencies;
#ifdef TP_PREPROCESS_AUDIT
    m1::audit_self_test();
    std::optional<m1::AllocationGuard> guard;
#endif
    for (int i=0;i<110;++i) {
#ifdef TP_PREPROCESS_AUDIT
        if (i==10) guard.emplace();
#endif
        auto start=std::chrono::steady_clock::now();
        FrameLease l; require(ring.begin_produce(l), "benchmark slot unavailable");
        std::memcpy(reinterpret_cast<void*>(l.frame.planes[0]),source.data(),source.size());
        check(ring.publish(l,w,h,pitch,FrameFormat::BGRX8888,now_ns()));
        require(ring.acquire_latest(l), "benchmark acquire");
        check(cudaMemcpyAsync(raw.p,reinterpret_cast<void*>(l.frame.planes[0]),source.size(),cudaMemcpyHostToDevice,stream.value));
        PreprocessInput in{raw.p,w,h,pitch,FrameFormat::BGRX8888,{}};
        check(preprocess_bf16(in,g,out.p,g.elements(),stream.value));
        check(ring.mark_gpu_in_flight(l.slot_idx,stream.value));
        do { check(ring.poll_retirements()); std::this_thread::yield(); }
        while (ring.state(l.slot_idx)!=SlotState::FREE);
        double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if (i>=10) latencies.push_back(elapsed);
    }
#ifdef TP_PREPROCESS_AUDIT
    guard->finish();
    std::cout << "Post-warmup GPU allocations=0 VRAM delta bytes=0\n";
#endif
    std::sort(latencies.begin(),latencies.end()); double mean=0;
    for (double x:latencies) mean+=x/latencies.size();
    auto percentile=[&](double q) { return latencies[std::size_t(std::ceil(q*latencies.size()))-1]; };
    std::cout << "Latency PASS (100 frames, 10 warmup, wall clock SHM write through event retirement):"
              << " min=" << latencies.front() << " mean=" << mean << " p50=" << percentile(.50)
              << " p95=" << percentile(.95) << " p99=" << percentile(.99) << " max=" << latencies.back() << " ms\n";
    require(latencies.back()<30., "latency exceeded 30ms");
}
void test_transport() {
    auto name=unique_name("lifecycle");
    {
        ShmConfig cfg; cfg.name=name; cfg.slot_count=2; cfg.slot_bytes=1001;
        ShmTransport first; check(first.init(cfg));
        require(first.slot_stride()==1024, "slot alignment incorrect");
        ShmTransport conflict; require(!conflict.init(cfg), "exclusive SHM collision accepted");
        *static_cast<unsigned char*>(first.slot_ptr(1))=42;
        cfg.create=false; ShmTransport attached; check(attached.init(cfg));
        require(*static_cast<unsigned char*>(attached.slot_ptr(1))==42, "SHM attachment");
        attached.reset();
        ShmTransport moved(std::move(first)); require(first.slot_count()==0, "SHM move source");
        ShmTransport assigned; assigned=std::move(moved);
        require(assigned.slot_count()==2 && !assigned.slot_ptr(2), "SHM move assignment");
    }
    int fd=shm_open(name.c_str(),O_RDWR,0600);
    if (fd>=0) close(fd);
    require(fd<0, "owned SHM leaked");
    std::cout << "SHM lifecycle PASS\n";
}
}
int main() {
    try {
        std::cout << std::setprecision(12);
        check(cudaFree(nullptr));
        test_transport(); test_ring(); test_pixels(); test_latency();
        std::cout << "M3-B ALL PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n'; return 1;
    }
}
