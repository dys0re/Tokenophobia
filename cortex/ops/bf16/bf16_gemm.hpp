#pragma once
#include "core/abi/device_spec.hpp"
#include "core/host/status.hpp"
#include <cstddef>
#include <cuda_bf16.h>
#include <cublasLt.h>

namespace tp::ops {
// Row-major Y[M,N] = X[M,K] @ W[N,K]^T. Strides are in elements.
struct GemmShape {
    int m{}, n{}, k{}, x_stride{}, w_stride{}, y_stride{};
    bool fp32_output{};
};
// One immutable cache entry: device ordinal + DeviceSpec + full shape/layout +
// minimum buffer alignments. Construct/prepare before capture; never copy across devices.
// A plan and its workspace are serialized on one stream (not concurrently reusable).
class Bf16GemmPlan {
public:
    Bf16GemmPlan() = default;
    ~Bf16GemmPlan();
    Bf16GemmPlan(const Bf16GemmPlan&) = delete;
    Bf16GemmPlan& operator=(const Bf16GemmPlan&) = delete;
    tp::host::Status prepare(const abi::DeviceSpec&, const abi::TargetProfile&, GemmShape,
                            const __nv_bfloat16* x, const __nv_bfloat16* w, void* y,
                            void* workspace, std::size_t workspace_bytes, cudaStream_t = nullptr);
    tp::host::Status run(const __nv_bfloat16*, const __nv_bfloat16*, void*, cudaStream_t = nullptr) const;
    tp::host::Status run_with_workspace(const __nv_bfloat16* x, const __nv_bfloat16* w, void* y,
                                        void* workspace, std::size_t workspace_bytes,
                                        cudaStream_t = nullptr) const;
    const GemmShape& shape() const { return shape_; }
    const abi::DeviceSpec& device_spec() const { return spec_; }
    bool ready() const { return ready_; }
private:
    cublasLtHandle_t handle_{};
    cublasLtMatmulDesc_t op_{};
    cublasLtMatrixLayout_t a_{}, b_{}, c_{};
    cublasLtMatmulAlgo_t algo_{};
    GemmShape shape_{};
    abi::DeviceSpec spec_{};
    void* workspace_{};
    std::size_t workspace_bytes_{};
    unsigned align_x_{}, align_w_{}, align_y_{};
    int ordinal_{};
    bool ready_{};
};
tp::host::Status bf16_gemm(const Bf16GemmPlan&, const __nv_bfloat16*, const __nv_bfloat16*, void*, cudaStream_t);
}
