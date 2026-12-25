# Tokenophobia — 系统架构与模块分解规范（v1.1 定稿）

> **核心定位（Model-Specialized, Hardware-Portable）**：净室实现（运行时零 PyTorch / vLLM / SGLang / FlashInfer 依赖）的 CUA 专用事务型神经运动引擎。**对目标模型电路与 CUA 负载极致定制，对 GPU 架构与显存规格零硬编码。**
> **模型级深度定制对象**：`OpenSkydive-9B` / Qwen3.5 Hybrid 固定电路（`[GDN×3 → FullAttn]^8` 共 32 层 + `27 × ViT + Merger`，`248,320` vocab，原生 `<|action_start|>dx dy wheel<|action_sep|>S0..S5<|action_end|>` 协议），围绕 `ActionPacket` 事务提交、`CompactLexiconHead`、`Suffix Burst`、`Transactional GDN Delta Journal`、`Dual-Layer Decision API`、`Readout ABI` 与 `Execution Receipt` 构建端到端实时闭环。
> **硬件可移植边界**：通过 **`DeviceSpec / TargetProfile`** 运行时探测与离线参数化求解，原生覆盖 NVIDIA Ampere / Ada / Hopper / Blackwell（`sm_80 / sm_89 / sm_90 / sm_100 / sm_120+`）及 **16GB–80GB+** 任意显存规格；最高支持 **256K（262,144 tokens）轨迹上下文**，暂不考虑语音输入。

---

## 1. 架构公理与模型/硬件解耦基线

Tokenophobia **不是**通用 LLM Serving Framework 的精简版；它的核心对象不是 Request、Batch 或 Sequence Scheduler，而是**单主时间线上持续演进的世界状态，以及可验证、可提交、可对账的物理动作**。

### 1.1 七条不可违背的架构公理

| # | 公理 | 工程约束 |
|---|---|---|
| 1 | **Single Canonical Timeline** | 运行时永远只有一条已提交的模型主时间线（`Epoch` 单调递增） |
| 2 | **Speculation Is Transactional** | 所有投机与分支验证必须在隔离事务中完成，绝不污染已提交状态 |
| 3 | **State Is Explicit** | KV Tape、GDN 递归状态、Conv1d 尾窗、M-RoPE 时钟、语法状态、预测/真实键鼠状态全部显式建模 |
| 4 | **Memory Is Compiled** | 显存生命周期与着色由离线编译器 `forge` 按 `TargetProfile / --vram-budget` 参数化编译，`arena` 启动后 `SEAL`，运行时 **0 `cudaMalloc`** |
| 5 | **Graph Is Static, Data Is Dynamic** | CUDA Graph 固化拓扑与地址，动态维度通过 256B `DeviceStepControlBlock` 表达，运行时 **0 Graph Recapture** |
| 6 | **Readout Is Replaceable** | `cortex` 主干不认识 action token，输出头通过 `Readout ABI` 热插拔（`CompactLexiconHead` / `DecisionProbeHead` / `DirectMotorHead` / `FullVocabulary`） |
| 7 | **Model-Specialized, Hardware-Portable** | 极致定制 `[GDN×3 → FullAttn]^8` 电路与 CUA 事务协议；所有算子具备 `sm_80+` 跨架构通用基线，架构特化指令仅以可选 **Arch Backend Plugin** 通过 Capability Dispatch 挂载 |

### 1.2 OpenSkydive-9B-Single256K-NVFP4 模型电路与权重基线（与卡无关的模型固有属性）

| 权重模块 | 精度/格式 | 固有字节占用 (MiB) | 模型级定制说明 |
|---|---|---:|---|
| `mlp.{gate,up,down}_proj` (32 层) | `W4A16_NVFP4` (`g=16`) + E4M3 scale | `2,592.00` | `gate`/`up` 共享 `weight_scale_2` |
| `lm_head` (`248320 × 4096`) | `BF16` | `1,940.00` | 紧凑模式下由 `CompactLexiconHead`（~4 MiB）替代；大显存卡可按 `ResidencyPolicy` 选择常驻 GPU 加速 `THOUGHT_ESCAPE` |
| `embed_tokens` (`248320 × 4096`) | `BF16` | `1,940.00` | 默认常驻 GPU；极限显存配置支持热词表 GPU + 冷词表 Host-Pinned 分层 |
| `self_attn` (8 层, 索引 3,7,11,15,19,23,27,31) | `BF16` | `896.01` | 16 Q / 4 KV heads, `head_dim=256`, `attn_output_gate=true`, M-RoPE `[11,11,10]` (`partial=0.25`) |
| `visual` (27 层 ViT `h=1152` + Merger `out=4096`) | `BF16` | `869.77` | `patch=16`, `spatial_merge=2`, `temporal_patch=2`, Dense 默认 `K=880` |
| `linear_attn.in_proj_qkv` (24 层) | `W4A16_NVFP4` (`g=16`) | `432.00` | `in_proj_qkv`/`in_proj_z` 共享 `weight_scale_2` |
| `linear_attn.in_proj_z` (24 层) | `W4A16_NVFP4` (`g=16`) | `216.00` | `linear_num_key_heads=16`, `linear_num_value_heads=32`, `head_dim=128` |
| `linear_attn.out_proj` (24 层) | `W4A16_NVFP4` (`g=16`) | `216.00` | 共 168 个 NVFP4 矩阵 |
| `linear_attn.in_proj_{a,b}` (24 层) | `BF16` | `12.00` | `6.00 + 6.00 MiB` |
| `conv1d` (`k=4`) + `norm` | `BF16` / `FP32` | `2.01` | `1.50 + 0.51 MiB` |
| **全量权重总计** | | **`9,115.80`** (`8.902 GiB`) | 紧凑模式 GPU 权重净载荷 = **`7,179.80 MiB`**（不含 `lm_head` + 含 4 MiB Compact Head） |

- **特殊 Token ID（模型协议冻结）**：`<|im_start|>=248045`, `<|im_end|>=248046`, `<|vision_start|>=248053`, `<|vision_end|>=248054`, `<|vision_pad|>=248055`, `<|image_pad|>=248056`, `<|action_start|>=248077`, `<|action_end|>=248078`, `<|action_sep|>=248079`, `<|thought_start|>=248080`, `<|thought_end|>=248081`。
- **可选扩展资产**：`recurrent_router.pt`（`6.25M` params，BF16 约 `11.92 MiB`，`HybridRetinaVisualRouter`）与 `model-mtp-preserved.safetensors`（15 个 byte-exact SASH MTP tensors）。

---

## 2. 子系统与子模块分解

### 2.1 完整目录树

`core` 定义名词与硬件能力契约（零业务逻辑），业务模块实现动词，`clock` 决定时间顺序，`engine` 作为唯一组合根负责装配，`forge` 与 `oracle` 属于离线域，运行时二进制绝不链接。

```text
tokenophobia/
├── CMakeLists.txt
├── CMakePresets.json
├── ARCHITECTURE.md                 # 本文档
│
├── core/                           # L0/L1：公共契约与基础原语（零业务逻辑）
│   ├── abi/                        # 纯 C++20 Header-only，禁止包含任何 CUDA Header
│   │   ├── scalar.hpp              # 基础别名、DType、SpecialTokenIds
│   │   ├── device_spec.hpp         # DeviceSpec、TargetProfile、ResidencyPolicy、BackendCaps
│   │   ├── tensor.hpp              # BufferView、TensorView、QuantizedWeightView、NVFP4Layout
│   │   ├── model.hpp               # ModelDescriptor、LayerSpec、NormContract
│   │   ├── memory.hpp              # AllocationRecord、MemoryPlanHeader、WorkspaceRequirement
│   │   ├── state.hpp               # TapeView、RopeClock、MotorState、FrontierView、PositionPlan
│   │   ├── transaction.hpp         # Transaction、ActionPacket、DeltaNode、DeltaJournalView
│   │   ├── readout.hpp             # ReadoutDescriptor、ReadoutKind、DecisionResult
│   │   ├── frame.hpp               # FrameView、VisualTokenPlan
│   │   ├── receipt.hpp             # ExecutionReceipt、ReceiptPhase
│   │   └── control.hpp             # DeviceStepControlBlock (256B)、DeviceBindings
│   ├── host/                       # Host 侧 Status、DeviceSpec 探测、Stream/Event 句柄
│   │   ├── status.hpp
│   │   ├── device_probe.hpp        # 运行时探测 sm_arch/vram/sm_count/l2/fp8/fp4/tma
│   │   └── handles.hpp
│   └── device/                     # 仅 CUDA 使用的设备端数值与 Warp 原语（sm_80+ 通用）
│       ├── numeric.cuh
│       ├── vector.cuh
│       └── primitives.cuh
│
├── arena/                          # L2：唯一 GPU 显存所有者（启动期按 TargetProfile 分配，之后 SEAL）
│   ├── image/                      # .tpweights / .tpmanifest 加载与完整性校验
│   ├── layout/                     # Memory Plan 解析与固定地址绑定
│   ├── residency/                  # 参数化驻留策略（CompactOnly / FullLmHeadResident / HotEmbedTiered）
│   ├── staging/                    # Pinned Host Control / Fallback Double-Buffer
│   └── binding/                    # 生成不可变 DeviceBindings
│
├── retina/                         # L2–L4：无 PNG 视觉感知输入管线
│   ├── transport/                  # SHM (P0 必达) + DMA-BUF (能力探测优选)
│   ├── ring/                       # 4 槽异步 FrameRing 状态机
│   ├── preprocess/                 # GPU 融合 RGBX/BGRX/NV12 → Patch Tensor
│   ├── vit/                        # 27 层 ViT (BF16, axial RoPE)
│   ├── merger/                     # Spatial Merger → [K, 4096] + PositionPlan
│   └── router/                     # [Ext] HybridRetinaVisualRouter (K=200/64 + 4-patch Fovea)
│
├── cortex/                         # L2–L4：固定 [GDN×3 → FullAttn]^8 电路主干（严禁认识 action token）
│   ├── ops/                        # 通用数值算子 + Capability Dispatch 后端表
│   │   ├── dispatch/               # 启动期按 DeviceSpec 绑定最优 Kernel 函数指针表
│   │   ├── backends/               # 后端分层：通用基线必编，架构特化为可选 Plugin
│   │   │   ├── generic/            # [必编] sm_80+ 标准 CUDA / CUTLASS / cuBLASLt 基线
│   │   │   ├── arch_sm90a/         # [可选 Plugin] Hopper TMA / WGMMA / FP8 特化
│   │   │   ├── arch_sm100a/        # [可选 Plugin] Blackwell DC TMA / FP8 / FP4 特化
│   │   │   └── arch_sm120a/        # [可选 Plugin] Blackwell Workstation/GeForce 特化
│   │   ├── nvfp4/                  # W4A16 E2M1 解码、Decode GEMV (M=1..8)、Prefill GEMM
│   │   ├── bf16/                   # cuBLASLt 固定算法 Plan + 静态 Workspace
│   │   ├── norm/                   # RMSNorm (区分 1+w vs w)、Gated RMSNorm、SiLU
│   │   └── rope/                   # Partial Interleaved M-RoPE [11,11,10]
│   ├── tape/                       # 参数化长度（最高 256K）FP8 Flat KV Tape + FP16 Scale
│   ├── attention/                  # 8 层 Full Attention (GQA 16:4, head_dim=256, Split-KV, Output Gate)
│   ├── gdn/                        # 24 层 GatedDeltaNet (FP32 递推 + Causal Conv1d k=4)
│   ├── scan/                       # Prefill Chunkwise Delta Scan (chunk=32/64)
│   ├── delta/                      # [P1] Transactional GDN Delta Journal + Apply2 + Branch Overlay
│   ├── trunk/                      # [GDN×3 → FullAttn]^8 固定电路前向编排（仅消费非拥有型 View）
│   └── mtp/                        # [Ext] IProposalSource MTP 扩展（15 个 preserved tensors）
│
├── motor/                          # L2–L4：输出解释、语法约束与候选提议（不拥有 GDN/KV）
│   ├── lexicon/                    # Compact 512 词表映射 (global ↔ local)
│   ├── grammar/                    # 动作协议 DFA 语法状态机与合法 Token Mask
│   ├── readout/                    # IReadoutHead：CompactLexiconHead / FullVocabulary / DecisionProbe / DirectMotor
│   ├── burst/                      # P0 单链 Suffix Burst 提议与前缀接受长度归约
│   ├── decision/                   # [Ext] Dual-Layer Decision API (L1 感知 + L2 认知探针)
│   └── codec/                      # Token Span ↔ ActionPacket / Typed Motor Command 编解码
│
├── islands/                        # [P1] 局部 Persistent Islands（参数化 Tile，适配任意 SM/SMEM）
│   ├── gdn_island/                 # Island A：Conv + Norm + Gate + Apply2 + Journal + GatedNorm
│   └── motor_island/               # Island B：Final RMSNorm + CompactHead + Mask + Argmax + PrefixAccept
│
├── clock/                          # L5：唯一时间线、事务、CUDA Graph 与外部执行协调者
│   ├── graph/                      # 预实例化 Graph Pool + 256B DeviceStepControlBlock 调度
│   ├── transaction/                # P0 双 Frontier Bank / P1 Delta Journal 提交与 O(1) 回滚
│   ├── schedule/                   # 3-Stream (S_ingress / S_compute / S_egress) 事件编排
│   ├── receipt/                    # ExecutionReceipt 三阶段状态机 (Propose/Dispatch/Reconcile)
│   ├── reconcile/                  # 模型预期状态 vs 外部真实观察对账与补偿
│   └── actuator/                   # 外部 OS 键鼠执行抽象（Mock / Real）
│
├── engine/                         # L6：唯一组合根
│   ├── bootstrap/                  # DeviceSpec 探测、TargetProfile 求解、Arena SEAL、Graph Warmup
│   ├── session/                    # 实时闭环 Session 主循环
│   └── main.cpp
│
├── forge/                          # [离线域] 模型编译器（Python / C++20，不链接进运行时）
│   ├── ingest/                     # safetensors 解析与全量 Tensor 编目（零未识别 Tensor）
│   ├── inspect/                    # Shape / Norm / Gate / M-RoPE 契约核验
│   ├── pack/                       # NVFP4 / BF16 可逆重排（输出与硬件无关的逻辑布局 + 可选多布局包）
│   ├── lexicon/                    # 抽取 512 行 Compact Head 与语法 DFA
│   ├── planner/                    # 参数化显存着色求解器（--vram-budget / TargetProfile → .tpmemory）
│   └── emit/                       # 生成 .tpweights / .tpmanifest / .tpmemory / .tplexicon
│
├── oracle/                         # [离线域] 独立参考实现与 O0–O7 差分审计
│   ├── export/                     # 从 PyTorch / vLLM 冻结三套参考线 Golden
│   ├── reference/                  # 独立数学参考（NVFP4 / M-RoPE / GDN / FP8 Tape / Transaction）
│   ├── fixture/                    # *.tpfixture 二进制读写与校验（Python + C++20）
│   └── compare/                    # max_abs / rel_l2 / cosine / margin-aware Top-1 报告
│
└── tests/                          # Phase 0 → Phase 4 独立 CTest 套件
```

### 2.2 模块职责与分期矩阵

| 子模块 | 唯一核心职责 | 输入契约 | 输出契约 | 分期 |
|---|---|---|---|---|
| `core/abi` | 跨 Host/CUDA 二进制契约与 `DeviceSpec` 定义 | 编译期常量 | POD 结构体、Layout ID、`static_assert` | P0 |
| `core/host/device_probe` | 运行时探测真实 GPU 能力 | CUDA Device Attributes | `DeviceSpec` | P0 |
| `forge/*` | 离线权重重排、词表裁剪与参数化显存着色 | `safetensors` + `config.json` + `--vram-budget` | `.tpweights` / `.tpmanifest` / `.tpmemory` / `.tplexicon` | P0 |
| `arena/*` | 唯一 GPU 显存所有者与地址绑定 | `.tpweights` + `TargetProfile` / `.tpmemory` | 不可变 `DeviceBindings`（启动后 `SEAL`） | P0 |
| `retina/transport+ring` | 无 PNG 帧采集与 4 槽生命周期保护 | SHM / DMA-BUF 帧 | `FrameView` 租约（保护 `GPU_IN_FLIGHT`） | P0 |
| `retina/preprocess+vit+merger` | GPU 融合预处理与 Dense `K=880` 视觉编码 | `FrameView` | `VisualTokenPlan` (`[880, 4096]` + `PositionPlan`) | P0 |
| `retina/router` | 稀疏注视点选择与 4-patch 光标中央凹 | ViT Features + Cursor + Router State | `VisualTokenPlan` (`K=200/64` + 原始坐标) | Ext |
| `cortex/ops` | 数值算子与 Capability Dispatch（通用基线 + 可选 Arch Plugin） | `DeviceSpec` + `TensorView` + Workspace | `TensorView` | P0 |
| `cortex/tape` | 参数化长度（最高 256K）FP8 KV 历史追加与 64-bit 寻址 | K/V + `tape_pos` | `TapeView` + FP16 Scales | P0 |
| `cortex/attention` | 8 层 Full Attention（GQA 16:4 + Output Gate + Split-KV） | Q/K/V + `TapeView` + `PositionPlan` | Hidden States | P0 |
| `cortex/gdn` + `scan` | 24 层 FP32 递推、Causal Conv1d 与 Prefill Scan | Hidden + `FrontierView` | Hidden + 更新后 State | P0 |
| `cortex/delta` | 低秩增量日志、`Apply2` 免物化分支验证与提交 | Parent + $(\alpha_t, u_t, k_t)$ + `BranchKVOverlay` | `DeltaJournalView` | P1 |
| `cortex/trunk` | `[GDN×3 → FullAttn]^8` 固定电路编排（不含动作逻辑） | Embeddings + State Views + `ControlBlock` | Final Hidden States | P0 |
| `cortex/mtp` | 多 Token 投机提议源（实现 `IProposalSource`） | Hidden + 15 个 preserved MTP tensors | `CandidateBuffer` | Ext |
| `motor/lexicon+grammar+codec` | 512 紧凑词表映射、DFA 语法掩码、`ActionPacket` 编解码 | Global/Local Token ID + Grammar State | Legal Mask / `ActionPacket` | P0 |
| `motor/readout` | 可插拔读出头（`CompactLexiconHead` / `FullVocabulary` 等） | Final Hidden + `ReadoutDescriptor` | Restricted Logits / Full Logits / Probe Scores | P0 |
| `motor/burst` | 单链 Suffix Burst 候选提议与接受前缀归约 | Committed History + Readout Scores | Candidate Chain + `accepted_len` | P0 |
| `motor/decision` | L1 感知 + L2 认知 0-decode-token 概率探针 | Hidden State + Probe Weights | `DecisionResult` | Ext |
| `islands/*` | GDN State Island (A) 与 Motor Verification Island (B) | `DeviceBindings` + `ControlBlock` + `DeviceSpec` | 融合状态推进与验证结果 | P1 |
| `clock/graph+schedule` | 固定分桶 Graph Pool 与 3-Stream 事件流水线 | `DeviceStepControlBlock` (256B) | 零重捕获执行与完成事件 | P0 |
| `clock/transaction` | 事务生命周期（P0 双 Bank / P1 Delta Journal） | `Transaction` + `accepted_len` | 原子提交或 O(1) 回滚 | P0/P1 |
| `clock/receipt+reconcile` | 不可逆物理执行三阶段状态机与现实对账 | `ActionPacket` + 外部回执/新帧 | `ExecutionReceipt` + 补偿计划 | P0 |
| `oracle/*` | O0–O7 独立参考、Fixture 导出与差分审计 | 模型 + `*.tpfixture` | 逐层数值与不变量审计报告 | P0 |

### 2.3 三条必须坚守的硬隔离规则

1. **`cortex` 不认识 action token**：只消费输入 embedding、位置计划与状态视图，绝不引入语法或动作协议。
2. **`motor` 不拥有 GDN 或 KV**：只能提出候选、计算读出分数与接受长度，绝不直接修改 `Tape` 或 `Frontier`。
3. **`clock` 不实现模型数学**：只编排事务版本、CUDA Stream/Event、Graph 重放和外部执行回执。

---

## 3. 严格依赖 DAG 与编译隔离

### 3.1 模块依赖 DAG（零循环依赖）

> 箭头方向统一表示 **依赖方 → 被依赖方**（静态编译依赖），虚线表示离线域仅共享 `core/abi`；可选 Arch Backend Plugins 以独立静态/对象库挂载到 `cortex/ops/dispatch`。

```mermaid
flowchart TD
    ENGINE["L6: engine / bootstrap + session"]

    CLOCK["L5: clock / schedule"]
    GRAPH["L5: clock / graph"]
    TX["L5: clock / transaction"]
    RECEIPT["L5: clock / receipt + reconcile"]
    ACT["L5: clock / actuator"]

    RETINA["L4: retina / pipeline"]
    VIT["L3: retina / vit + merger"]
    FR["L2: retina / transport + ring"]
    ROUTER["L3: retina / router (Ext)"]

    TRUNK["L4: cortex / trunk"]
    ATTN["L4: cortex / attention"]
    SCAN["L4: cortex / scan"]
    TAPE["L3: cortex / tape"]
    GDN["L3: cortex / gdn"]
    DELTA["L3: cortex / delta (P1)"]
    MTP["L3: cortex / mtp (Ext)"]
    ISLANDS["L4: islands (P1)"]

    BURST["L4: motor / burst"]
    DECISION["L4: motor / decision (Ext)"]
    READOUT["L3: motor / readout"]
    GRAMMAR["L3: motor / grammar + codec"]
    LEX["L2: motor / lexicon"]

    ARENA["L2: arena / layout + residency"]
    OPS["L2: cortex / ops (dispatch + generic)"]
    PLUGINS["L2-Opt: arch plugins (sm90a / sm100a / sm120a)"]
    DEVICE["L1: core / device (.cuh)"]
    HOST["L1: core / host (device_probe + handles)"]
    ABI["L0: core / abi (C++20 Header-only)"]

    FORGE["Offline: forge"]
    ORACLE["Offline: oracle"]

    ENGINE --> CLOCK
    ENGINE --> ARENA
    ENGINE --> HOST

    CLOCK --> GRAPH
    CLOCK --> TX
    CLOCK --> RECEIPT
    CLOCK --> RETINA
    CLOCK --> TRUNK
    CLOCK --> BURST
    CLOCK --> DECISION
    CLOCK --> MTP
    CLOCK --> ISLANDS

    GRAPH --> HOST
    TX --> TAPE
    TX --> GDN
    TX --> DELTA
    RECEIPT --> ACT
    RECEIPT --> GRAMMAR
    ACT --> HOST

    RETINA --> FR
    RETINA --> VIT
    RETINA --> ROUTER
    FR --> HOST
    VIT --> OPS
    ROUTER --> OPS

    ISLANDS --> GDN
    ISLANDS --> DELTA
    ISLANDS --> READOUT

    TRUNK --> ATTN
    TRUNK --> GDN
    TRUNK --> SCAN
    TRUNK --> OPS
    TRUNK --> TAPE
    ATTN --> TAPE
    ATTN --> OPS
    SCAN --> GDN
    GDN --> DELTA
    GDN --> OPS
    MTP --> OPS
    DELTA --> DEVICE
    TAPE --> DEVICE

    BURST --> READOUT
    BURST --> GRAMMAR
    DECISION --> READOUT
    READOUT --> LEX
    READOUT --> OPS
    GRAMMAR --> LEX
    LEX --> ABI

    ARENA --> HOST
    OPS --> DEVICE
    OPS -.->|optional capability mount| PLUGINS
    PLUGINS --> DEVICE
    DEVICE --> ABI
    HOST --> ABI

    FORGE -.-> ABI
    ORACLE -.-> ABI
```

M2 编译落地：`tp_trunk` 的 `fp8_tape_attention` 适配器直接依赖 `tp_tape`，
由初始化期提供 `DeviceSpec` 与固定 Split-KV workspace；前向仅追加 KV 和计算因果注意力。
M1 的 `tp_attention` 保留独立 BF16 基线，`TP_PHASE=0/1` 不引入 M2 Tape 依赖。
`tp_motor` 只依赖 ABI、Host、Ops 和 Compact Head；只有集成测试组合 Trunk 与 Motor。
`cmake/VerifyRuntimeDAG.cmake` 在配置期检查实际目标依赖、无环性及源码包含隔离。

### 3.2 破除三大循环依赖陷阱

1. **`arena ↔ cortex`**：绝不允许 `cortex` 调用 `arena` 分配 workspace，也不允许 `arena` 运行时查询 `cortex`。正确路径：`forge`（或启动期规划器）根据 `TargetProfile` 生成 `MemoryPlan` → `arena` 生成只读 `DeviceBindings` → `cortex` 仅接收非拥有型视图。
2. **`motor/burst ↔ cortex/trunk`**：绝不允许 `burst` 内部调用 `trunk` 或反之。正确路径由 `clock` 串联：`motor.propose()` → `cortex.verify()` → `motor.accept()` → `transaction.commit()`。
3. **`retina ↔ clock/receipt`**：`retina` 只输出带 `frame_id` 和时间戳的观察帧，不感知 `Receipt`；由 `clock/reconcile` 负责将新帧证据与已下发动作回执对齐。

### 3.3 C++20 ABI 与 CUDA 编译隔离规则

`core/abi`（Target `tp_abi INTERFACE`）**严禁**出现：
- 任何 CUDA Header（`cuda_runtime.h`, `cuda_bf16.h`, `cuda_fp8.h`）；
- `cudaStream_t`、`cudaGraphExec_t` 等驱动句柄；
- STL 容器、虚函数、引用成员、未定宽枚举、`bool` 跨 ABI 字段；
- 原生拥有型指针（一律用 `DeviceAddr = uint64_t` 表达设备地址，离线镜像用 `ByteOffset = uint64_t`）。

---

## 4. 核心 C++20/CUDA 数据结构与 ABI 契约

### 4.1 `DeviceSpec` 与 `TargetProfile`（硬件无关性的核心契约，`core/abi/device_spec.hpp`）

所有显存着色、Tape 容量、驻留策略与 Kernel 后端选择均由以下 POD 契约驱动，彻底消灭任何硬编码卡型常量：

```cpp
namespace tp::abi {

enum class ResidencyPolicy : std::uint32_t {
    CompactOnly        = 1, // 仅常驻 512 行 CompactHead，全量 lm_head 放 Host-Pinned Fallback (16GB 推荐)
    FullLmHeadResident = 2, // 全量 lm_head 常驻 GPU，支持 0-copy 极速 THOUGHT_ESCAPE (24GB+ 推荐)
    HotEmbedTiered     = 3  // 极限显存模式：仅热词表 embed + CompactHead 常驻 GPU
};

struct alignas(16) DeviceSpec {
    std::uint32_t sm_arch;              // e.g. 80, 89, 90, 100, 120
    std::uint32_t sm_count;             // Multiprocessor count
    std::uint64_t vram_bytes;           // Total physical VRAM
    std::uint64_t usable_vram_bytes;    // Free VRAM after CUDA context init
    std::uint32_t l2_bytes;             // L2 cache size
    std::uint32_t max_smem_per_block;   // Opt-in dynamic shared memory per CTA
    std::uint32_t fp8_tc;               // 1 if native FP8 Tensor Core supported (sm_89+)
    std::uint32_t fp4_tc;               // 1 if native FP4 Tensor Core supported (sm_100/120+)
    std::uint32_t tma_support;          // 1 if Tensor Memory Accelerator supported (sm_90+)
    std::uint32_t bf16_tc;              // 1 if native BF16 Tensor Core supported (sm_80+)
    std::uint32_t arch_plugin_mask;     // Bitmask of compiled & verified Arch Backend Plugins
    std::uint32_t reserved;
};
static_assert(sizeof(DeviceSpec) == 64 && std::is_trivially_copyable_v<DeviceSpec>);

struct alignas(16) TargetProfile {
    std::uint64_t   vram_budget_bytes;  // 来自 forge --vram-budget 或运行时 usable_vram_bytes
    std::uint64_t   external_reserve;   // 预留给 Graph/cuBLASLt/Driver 的外部显存
    std::uint64_t   workspace_bytes;    // WORKSPACE_COLORED 上限
    std::uint32_t   max_tape_len;       // 求解出的最大轨迹长度 (最大 262144)
    std::uint32_t   delta_max_nodes;    // P1 Delta Journal 容量 (如 64 / 128)
    std::uint32_t   delta_max_depth;    // P1 Delta Journal 最大深度 (如 8)
    std::uint32_t   frame_ring_slots;   // FrameRing 槽位数 (默认 4)
    ResidencyPolicy residency;          // CompactOnly / FullLmHeadResident / HotEmbedTiered
    std::uint32_t   enable_p1_delta;
    std::uint32_t   enable_islands;
    std::uint32_t   reserved;
};
static_assert(sizeof(TargetProfile) == 64 && std::is_trivially_copyable_v<TargetProfile>);

} // namespace tp::abi
```

### 4.2 基础视图与权重描述符（`core/abi/scalar.hpp`, `tensor.hpp`）

严格区分 **Owner**（生命周期）、**View**（POD 非拥有设备视图）、**Descriptor**（不可变结构）与 **Control**（每步动态控制参数）。

```cpp
namespace tp::abi {

using DeviceAddr = std::uint64_t;
using ByteOffset = std::uint64_t;
using TokenId    = std::uint32_t;
using NodeId     = std::uint32_t;
using Epoch      = std::uint64_t;

inline constexpr NodeId  kRootNode     = 0xFFFFFFFFu;
inline constexpr TokenId kInvalidToken = 0xFFFFFFFFu;

enum class DType : std::uint16_t { BF16, FP16, FP32, FP8_E4M3, NVFP4, I32, U8 };
enum class ScaleConvention : std::uint32_t { Multiply, Divide };

struct alignas(16) TensorView {
    DeviceAddr    data;
    std::uint64_t bytes;
    std::uint32_t extent[4];
    std::uint32_t stride_bytes[4];
    DType         dtype;
    std::uint16_t rank;
    std::uint32_t layout;
    std::uint64_t reserved;
};
static_assert(sizeof(TensorView) == 64 && std::is_trivially_copyable_v<TensorView>);

struct alignas(16) QuantizedWeightView {
    TensorView    payload;       // NVFP4 packed E2M1 (2 nibbles/byte)
    TensorView    block_scales;  // FP8 E4M3, group_size=16
    DeviceAddr    tensor_scales; // FP32 weight_scale_2 (shared across fused pairs)
    std::uint32_t block_size;    // 16
    std::uint32_t packing_id;    // 绑定逻辑重排格式与 Kernel Contract
};

} // namespace tp::abi
```

### 4.3 三大一级抽象：`Tape`、`Frontier`、`Transaction`（`core/abi/state.hpp`, `transaction.hpp`）

#### A. `Tape`（不可变追加式历史 KV）
- 逻辑布局：`K[8][4][capacity][256]` 与 `V[8][4][capacity][256]`（FP8 E4M3，`capacity = TargetProfile.max_tape_len`，最高 `262,144`）。
- 每 token 固有开销：`8 × 2 × 4 × 256 = 16 KiB` Payload + `8 × 2 × 4 × 2 = 128 B` 独立 FP16 Scale（即每 64K tokens 精确占用 `1,024 MiB` Payload + `8 MiB` Scale；256K 满长精确 `4,096 MiB + 32 MiB`）。
- **不变量**：`[0, committed_pos)` 已提交不可改；`[committed_pos, speculative_end)` 为 P0 单链投机尾部；达到 `capacity` 拒绝追加（不隐式环形覆盖）。所有跨层地址乘法强制 64-bit。

```cpp
struct alignas(16) TapeView {
    DeviceAddr    keys;
    DeviceAddr    values;
    DeviceAddr    key_scales;
    DeviceAddr    value_scales;
    std::uint32_t capacity;           // 来自 TargetProfile.max_tape_len (<= 262144)
    std::uint32_t layer_count;        // 8
    std::uint32_t kv_heads;           // 4
    std::uint32_t head_dim;           // 256
    std::uint32_t token_stride;
    std::uint32_t layer_stride;
    std::uint32_t scale_block_tokens; // 1 (P0 per-token)
    std::uint32_t layout;
};
static_assert(sizeof(TapeView) == 64);
```

#### B. `Frontier`（继续推进所需的最小充分状态）
- 包含 24 层 GDN FP32 递归状态 $S \in \mathbb{R}^{24 \times 32 \times 128 \times 128}$（`48.0 MiB`）、Conv1d 最近 `k-1=3` 步尾窗（`~1.0 MiB`）、**`last_hidden[4096]` BF16（`8 KiB`，防止 Suffix Burst off-by-one 错位）**、独立 `RopeClock`（M-RoPE 坐标与 `tape_pos` 解耦）、语法状态、以及 `predicted_motor`（模型预测键鼠状态，与外部真实状态严格分离）。

```cpp
struct alignas(16) RopeClock {
    std::int64_t temporal, height, width, position_delta;
};

struct alignas(16) MotorState {
    std::uint64_t pressed_keys[4];
    std::int32_t  cursor_x, cursor_y;
    std::uint32_t mouse_buttons, modifiers;
    std::uint64_t last_event_seq, reserved;
};

struct alignas(16) FrontierView {
    DeviceAddr    recurrent;          // [24, 32, 128, 128] FP32 (48 MiB)
    DeviceAddr    convolution;        // [24, 3, conv_channels] BF16
    DeviceAddr    last_hidden;        // [4096] BF16 (8 KiB) for burst h_0 alignment
    DeviceAddr    router_state;       // [Ext] HybridRetinaVisualRouter 递推状态
    std::uint32_t recurrent_bank;     // P0: 0=Canonical A, 1=Shadow B
    std::uint32_t conv_bank;
    RopeClock     rope;
    MotorState    predicted_motor;
    Epoch         epoch;
    std::uint32_t tape_pos;
    std::uint32_t grammar_state;
};

struct alignas(16) PositionPlan {
    DeviceAddr    positions_t;        // 由 retina 显式输出，禁止用 tape_pos 猜测
    DeviceAddr    positions_h;
    DeviceAddr    positions_w;
    std::uint32_t count;
    std::uint32_t layout;
};
```

#### C. `Transaction` 与 `ActionPacket`（模型状态的原子推进单位）
- **P0 实现（双 Frontier Bank）**：Canonical Bank A + Shadow Bank B（共 `104 MiB` 含 Conv 与对齐）。全接受直接发布 B；全拒绝丢弃 B；**部分接受必须从 A 重放已接受前缀到 B 再发布**，严禁直接沿用超前推进的 B 造成 GDN 静默污染。
- **M10 锚点**：推理引擎使用第三个 Frontier Bank 保存锚点。回滚先将锚点复制到非活动 Bank，等待复制所在的 CUDA stream 成功完成后再发布该 Bank。Clock 负责编排事务与复制，GDN 遥测归约和衰减 CUDA 内核属于 Cortex 的 `tp_gdn`。延迟提交仅用于持久会话。

```cpp
enum class TransactionPhase : std::uint32_t {
    Empty, Open, Proposed, Verified, Committing, Committed, Aborted
};

struct alignas(16) Transaction {
    std::uint64_t    transaction_id;
    Epoch            base_epoch;
    std::uint32_t    base_tape_pos;
    std::uint32_t    proposed_len;     // 候选长度 L
    std::uint32_t    accepted_len;     // 通过验证前缀 a (0 <= a <= L)
    std::uint32_t    materialized_len; // 已物化进入待提交状态的长度
    NodeId           root_node;
    NodeId           accepted_leaf;
    std::uint32_t    journal_begin;
    std::uint32_t    journal_count;
    std::uint32_t    shadow_bank;
    TransactionPhase phase;
    std::uint64_t    receipt_id;
};
static_assert(sizeof(Transaction) == 64);
```

### 4.4 可插拔 `Readout ABI` 与 `Dual-Layer Decision API`（`core/abi/readout.hpp`）

采用 **Host 策略接口（初始化/Graph 构图期）+ Device 纯数据 `ReadoutDescriptor` + 编译期特化 Kernel**，杜绝设备端虚函数。

```cpp
enum class ReadoutKind : std::uint32_t {
    CompactLexicon = 1, // 512 行紧凑动作词表 (4 MiB)
    DecisionProbe  = 2, // Ext: L1 感知 + L2 认知 0-decode-token 探针
    DirectMotor    = 3, // Ext: 未来连续坐标/按键直出头
    FullVocabulary = 4  // 全词表头：大显存卡 GPU 直算 / 紧凑模式 Host-Pinned 双缓冲 Fallback
};

enum class ScoreSemantics : std::uint32_t {
    RawLogits, RestrictedProbability, FullVocabularyProbability,
    PairwiseLogOdds, Regression, StructuredAction
};

struct alignas(16) ReadoutDescriptor {
    DeviceAddr     weights;
    DeviceAddr     bias;
    DeviceAddr     token_ids;      // local -> global TokenId
    DeviceAddr     legal_mask;     // 来自 motor/grammar DFA
    DeviceAddr     auxiliary;
    DeviceAddr     output;
    std::uint32_t  hidden_dim;     // 4096
    std::uint32_t  output_dim;     // Compact: <= 512; Full: 248320
    std::uint32_t  row_stride;
    std::uint32_t  output_stride;
    ReadoutKind    kind;
    ScoreSemantics semantics;
    DType          weight_dtype;
    DType          output_dtype;
    std::uint32_t  flags;
};
static_assert(sizeof(ReadoutDescriptor) == 80);

struct alignas(16) DecisionResult {
    std::uint32_t action_class;
    std::uint32_t flags;
    float         confidence, margin;
    float         cursor_dx, cursor_dy;
    float         urgency, uncertainty;
};
```

> **Compact Motor Verifier 语义界定（ADR-005）**：Compact Head 计算选定行精确 logit $z_i = h^\top W_i$，其受限 Softmax $P_{\mathcal A}(i)$ 不等于全词表 Softmax $P_{\mathcal V}(i)$。P0 紧凑模式正式定义为 **Grammar-Constrained Motor Decoding**；进入 `<|thought_start|>` 逃逸模式（`THOUGHT_ESCAPE`）时，依据 `TargetProfile.residency` 自动路由至 GPU 常驻全量 `lm_head`（24GB+ 卡）或 Host-Pinned 分块双缓冲 Fallback（16GB 卡）。

### 4.5 `ExecutionReceipt` 与无 PNG `FrameRing`（`core/abi/receipt.hpp`, `frame.hpp`）

> **核心隔离**：模型状态可回滚，但发往操作系统的键鼠事件不可逆。必须由独立于 `Transaction` 的 `ExecutionReceipt` 状态机管理外部副作用。

```mermaid
flowchart TD
    P["Propose: 生成 ActionPacket + 语法边界检查"]
    V["Verify: 模型事务验证"]
    C["Commit: 发布 Canonical Frontier"]
    D["Dispatch: 按 receipt_id+cmd_idx 幂等下发 OS"]
    A["Ack: 记录按键/鼠标执行进度"]
    R["Reconcile: 比对 Expected vs Observed + 新帧证据"]
    OK["Reconciled"]
    FIX["补偿 / 注入真实状态事实"]
    X["Abort (零外部副作用)"]
    U["Unknown (禁止盲目重发)"]

    P --> V
    V -->|拒绝| X
    V -->|接受| C
    C --> D
    D --> A
    A --> R
    R -->|一致| OK
    R -->|偏差| FIX
    D -->|超时/部分执行| U
    U --> R
    FIX --> OK
```

```cpp
enum class ReceiptPhase : std::uint32_t {
    Proposed, Dispatching, Dispatched, Reconciling, Reconciled, Rejected, Failed, Unknown
};

struct alignas(16) ExecutionReceipt {
    std::uint64_t receipt_id, transaction_id;
    Epoch         model_epoch;
    std::uint64_t source_frame_id;
    std::uint64_t proposed_ns, dispatched_ns, reconciled_ns;
    std::uint32_t command_begin, command_count, acknowledged_count;
    ReceiptPhase  phase;
    std::uint32_t error_code, flags;
    MotorState    expected, observed;
};

struct alignas(16) FrameView {
    DeviceAddr    planes[2];
    std::uint32_t pitches[2];
    std::uint32_t width, height;
    std::uint32_t format;        // RGBX8888 / BGRX8888 / NV12
    std::uint32_t transport;     // SharedMemory (P0 必达) / ImportedExternalMemory (DMA-BUF)
    std::uint64_t frame_id, timestamp_ns;
    std::uint32_t color_space, flags;
};
static_assert(sizeof(FrameView) == 64);
```

- **FrameRing 生命周期**：4 槽环（`FREE → PRODUCING → READY → ACQUIRED → GPU_IN_FLIGHT → RETIRED → FREE`），采用 `Latest-ready-frame wins`，严禁覆盖 `GPU_IN_FLIGHT` 槽位。

---

## 5. 跨模块机制一：参数化静态显存着色（`forge` + `arena`）

### 5.1 参数化显存求解模型（零硬编码卡型）

`forge planner` 与运行时 `engine/bootstrap` 共享同一套静态求解公式，输入为 `DeviceSpec`（或离线 `--vram-budget <bytes>`），输出为 `TargetProfile` 与 `MemoryPlan`：

$$B_{\text{arena}} = B_{\text{usable}} - B_{\text{external\_reserve}} - B_{\text{headroom}}$$

$$B_{\text{arena}} \ge B_{\text{weights}}(\text{residency}) + B_{\text{frontier}} + B_{\text{delta}}(N_{\text{nodes}}) + B_{\text{frame\_ring}} + B_{\text{workspace}} + B_{\text{meta}} + L_{\text{tape}} \cdot (16\text{ KiB} + 128\text{ B})$$

其中各模型固有项：
- **基础权重 $B_{\text{weights}}$**：
  - `CompactOnly`：`7,180 MiB`（不含全量 `lm_head`，含完整 `embed_tokens` + `4 MiB` Compact Head）
  - `FullLmHeadResident`：`9,120 MiB`（含完整 `lm_head`，支持 0-copy 极速 `THOUGHT_ESCAPE`）
  - `HotEmbedTiered`：`~5,244 MiB`（仅热词表 `embed_tokens` + Compact Head 常驻 GPU）
- **KV Tape 单 Token 成本**：精确 `16,512 B/token`（`16 KiB` FP8 Payload + `128 B` FP16 Scale）
- **GDN Frontier Banks**：传统双 Bank 布局预留 `104 MiB`，M10 引擎通过 `kAnchorBankProfile` 为三 Bank 预留 `156 MiB`（含 Conv、`last_hidden` 与对齐）。
- **Delta Journal (P1)**：$N_{\text{nodes}} \times 0.7529\text{ MiB} + B_{\text{aux}}$（例如 64 节点约 `80 MiB`）

### 5.2 多档显存自动弹性策略表（16GB → 80GB+）

| GPU 显存档位 | 自动选择的 `ResidencyPolicy` | 默认 `max_tape_len` | `WORKSPACE_COLORED` | `THOUGHT_ESCAPE` 策略 | 弹性扩展能力 |
|---|---|---|---|---|---|
| **16 GB 级**（如 16GB 消费卡） | `CompactOnly`（完整 `embed` GPU 常驻） | **256K** (`262,144`) | `2,048 MiB` | Host-Pinned 分块双缓冲 Fallback | 保留 ~9% 安全余量，支持完整 P0 + P1 Delta Journal (`64 nodes`) |
| **24 GB – 32 GB 级**（如 RTX 4090 / 5090 / 专业工作站卡） | **`FullLmHeadResident`**（全量 `lm_head` GPU 常驻） | **256K** (`262,144`) | `3,072 – 4,096 MiB` | **GPU 原生直算（0 PCIe 延迟）** | 更大 Delta Journal (`128+ nodes`)、更大 cuBLASLt 搜索空间、可选 MTP/Router 零开销常驻 |
| **48 GB – 80 GB+ 级**（如 L40S / H100 / H200 / B200） | **`FullLmHeadResident`**（可选全 BF16 权重对照） | **256K**（严格单轨迹） | `4,096+ MiB` | **GPU 原生直算** | **严格单轨迹（Single-Trajectory）架构，不做多会话并发**；大显存用于常驻全量 `lm_head`、全量 BF16 权重无损精度对照、更大 Workspace / Delta Journal 深度与更大 Prefill Bucket |

> 16GB 消费卡的逐项字节级配置实例见 **[附录 A](#附录-a16gb-消费卡静态显存配置实例参考示例)**。

### 5.3 `WORKSPACE_COLORED` 逻辑子区与着色规则

- **逻辑子区（按 `TargetProfile.workspace_bytes` 比例缩放，基础 2,048 MiB 基准）**：
  - `WS_VISION (25%)`：27 层 ViT Patch 序列（按 Merger 前真实 Patch 数计算）
  - `WS_GEMM (12.5%)`：cuBLASLt / CUTLASS 工作区（Decode / Prefill / Vision 按上限过滤算法）
  - `WS_DEQUANT (12.5%)`：W4A16 分块解量化参考/基线（单 `4096×4096` BF16 仅 `32 MiB`）
  - `WS_MLP / WS_ATTN / WS_GDN (各 12.5%)`：MLP 激活、Split-KV Partial（128 splits × 8 tokens ≈ `16.1 MiB`）、Chunkwise Scan 临时矩阵
  - `WS_HIDDEN (6.25%)` + `WS_CONTROL (1.56%)` + `WS_GUARD (4.69%)`：Hidden Ping-Pong、Reduction/Grammar、256B 对齐与 Canary 防护带
- **图着色合法性**：两个资源可共享物理偏移当且仅当由 CUDA Stream/Event/Graph 依赖保证严格 Happens-Before（$\text{LastUse}(A) \prec \text{FirstUse}(B)$ 或反之）。
- **启动到 `SEAL`**：`Probe DeviceSpec → Solve TargetProfile → Validate MemoryPlan → One-Shot Static Alloc → Bind DeviceAddr → Load Weights → Bind Capability Dispatch → Capture & Instantiate Graph Pool → Warmup → Verify Headroom → SEAL`。
- **`SEAL` 后铁律**：**0 `cudaMalloc` / 0 `cudaMallocAsync` / 0 `cudaFree` / 0 动态 Workspace 扩容 / 0 动态 Graph Capture / 0 热路径 Host Heap 分配**。

---

## 6. 跨模块机制二：CUDA Graph 分桶池与动态控制

### 6.1 `DeviceStepControlBlock`（256B 固定地址）

核心模式：**Graph captures stable addresses; Kernels read dynamic values.** 每次重放仅将 Pinned Host Slot 异步 H2D 到固定 `DeviceStepControlBlock`（Host 输入区与 Device 输出区严格分区，防止覆盖在途结果）。

```cpp
struct alignas(256) DeviceStepControlBlock {
    std::uint64_t step_id, transaction_id, base_epoch, frame_id;
    std::uint32_t tape_pos, tape_capacity, token_count, context_len;
    std::uint32_t delta_begin, delta_len, branch_count, active_depth;
    std::uint32_t proposed_len, accepted_len, bucket_capacity, visual_token_count;
    std::uint32_t readout_id, grammar_state, frontier_bank, frame_slot;
    std::uint32_t mode, flags, status, error_code;
    DeviceAddr    input_tokens, candidate_nodes, position_plan, legal_mask;
    DeviceAddr    readout_output, transaction, frontier, reserved_ptr;
    std::uint64_t reserved[10];
};
static_assert(sizeof(DeviceStepControlBlock) == 256);

struct alignas(16) DeviceBindings {
    DeviceAddr model, tape, frontiers, journal;
    DeviceAddr readouts, frames, workspace, control;
};
```

### 6.2 预实例化 Graph Pool 分桶表

严禁按 `tape_pos`、`delta_len` 或 `TokenId` 建 Graph，仅对候选长度、Prefill 块大小与视觉预算分桶：

| Graph Bucket | 固定容量 | 设备端动态参数 | 分期 |
|---|---|---|---|
| `decode_1` | 1 token | `tape_pos`, `token_id`, `frontier_bank` | P0 |
| `burst_{2,4,8}` | 2 / 4 / 8 tokens | `valid_len <= bucket_capacity`, `tape_pos` | P0 |
| `vision_880` | 880 visual tokens | `frame_slot`, `PositionPlan` | P0 |
| `prefill_{64,256,1024}` | 64 / 256 / 1024 tokens | `valid_len`, `tape_pos` | P0 |
| `commit_prefix` | max single-chain `L` | `accepted_len` | P0 |
| `delta_verify_{16,64}` | 16 / 64 DAG nodes | `node_count`, `active_depth` | P1 |
| `delta_commit` | `max_depth=8` | `accepted_leaf` | P1 |
| `vision_{200,64}` / `decision_probe` | 200 / 64 / fixed probe | `VisualTokenPlan` / `hidden_slot` | Ext |

### 6.3 三大动态正确性约束

1. **动态 `tape_pos` (0..`max_tape_len`)**：Attention 使用按 `DeviceSpec.sm_count` 参数化启动的 Grid-Stride / Split-KV 分片（`active_tiles = ceil(context_len / B_K)`），不启动满长空转块，也不为每个长度重建 Graph。
2. **Bucket Padding 恒等语义**：例如 `burst_8` 仅 5 个有效 token 时，后 3 个 padding 槽位**不能仅将 embedding 置零**（Gate/Bias/Decay 仍会推进状态），必须强制恒等状态变换 $\alpha_{\text{pad}} = 1, u_{\text{pad}} = 0$，且不写 KV、不推进 Conv/RoPE/Grammar，同时避免 Block Barrier 内部分线程提前返回。
3. **Suffix Burst Logit 对齐**：候选序列 $c_1, \dots, c_L$ 必须与 $h_0, h_1, \dots, h_{L-1}$ 逐位对齐验证（$c_1 \leftarrow \text{Readout}(h_0)$），由 `Frontier.last_hidden` 提供 $h_0$；严禁 $c_i \leftrightarrow h_i$ 的 off-by-one 错位。

### 6.4 三逻辑流流水线

```mermaid
flowchart LR
    F["Frame Ready (S_ingress)"] --> I["Async H2D + Preprocess"]
    I --> E1["Event: FrameReady"]
    E1 --> V["Vision Graph (S_compute)"]
    V --> P["Prefill Graph"]
    P --> B["Burst / Decode Graph"]
    B --> C["Commit Graph"]
    C --> E2["Event: Committed"]
    E2 --> O["Async D2H Readback (S_egress)"]
    O --> R["ExecutionReceipt Dispatch"]
```

- 帧 $n+1$ 的采集搬运（`S_ingress`）可与帧 $n$ 的推理（`S_compute`）重叠；写同一 Canonical Frontier 的 Graph 严禁并发。

---

## 7. P1 原创核武器：Transactional GDN Delta Journal 与局部 Persistent Islands

### 7.1 免物化分支验证数学与布局

GDN 单步递推为 rank-1 更新 $S_t = \alpha_t S_{t-1} + u_t k_t^\top$（$S_t \in \mathbb{R}^{128 \times 128}, u_t, k_t \in \mathbb{R}^{128}$）。从已提交根状态 $S_0$ 沿深度 $d$ 路径展开：

$$S_d = A_d S_0 + \sum_{i=1}^{d} B_{i,d} u_i k_i^\top, \quad A_d = \prod_{j=1}^{d} \alpha_j, \quad B_{i,d} = \prod_{j=i+1}^{d} \alpha_j$$

对任意查询向量 $x \in \{k_t, q_t\}$，免物化求值：

$$S_d x = A_d (S_0 x) + \sum_{i=1}^{d} B_{i,d} u_i (k_i^\top x)$$

- **双查询融合 `Apply2(parent, k_t, q_t)`**：因 $u_t = \beta_t (v_t - \alpha_t S_{\text{parent}} k_t)$ 同样依赖 $S_{\text{parent}} k_t$，单次读取根状态 $S_0$ Tile 同时完成 $S_0 k_t$ 与 $S_0 q_t$。
- **逆向累乘防下溢**：从 `parent` 逆向遍历祖先链，维护 `coeff = 1; output += coeff * U[node] * dot(K[node], x); coeff *= alpha[node]`，严禁除法 $B_{i,d} = A_d / A_i$（$\alpha_i \to 0$ 时数值爆炸）。
- **精确单节点存储**：24 层 × 32 heads × (`2 × 128 + 1`) × 4B = **`789,504 B ≈ 0.7529 MiB/node`**（SoA 布局，容量由 `TargetProfile.delta_max_nodes` 参数化，默认 `64` / `max_depth=8`）。
- **拓扑与隔离**：`parent[node] < node`，兄弟节点共享前缀但严禁互相可见（Full Attn 使用 `BranchKVOverlay`，Conv1d 沿祖先链恢复最近 3 步）。
- **回滚 vs 提交**：逻辑回滚为 **$O(1)$**（重置 `journal_cursor`，整代池回收）；提交由 `CommitDeltaKernel` 按 Tile 单次读写 $S_0$ 并合并已接受路径的 rank-1 更新，再同步发布 KV / Conv / RoPE / Epoch。

```cpp
struct alignas(16) DeltaNode {
    NodeId        parent, branch;
    TokenId       token;
    std::uint32_t depth, logical_pos, flags;
    std::uint32_t kv_slot, conv_slot;
    Epoch         epoch;
    std::uint32_t grammar_state, reserved;
};
static_assert(sizeof(DeltaNode) == 48);

struct alignas(16) DeltaJournalView {
    DeviceAddr    nodes, alpha, update_u, update_k;
    DeviceAddr    conv_input, branch_kv, branch_scales, position_snapshots;
    std::uint32_t capacity, max_depth, layout, generation;
};
static_assert(sizeof(DeltaJournalView) == 80);
```

### 7.2 局部 Persistent Islands（拒绝 32 层全量 Megakernel）

- **Island A（GDN State Island）**：融合 `Conv Tail → Q/K Norm → Gate/Decay → Apply2 Root+Delta → Construct Update → Journal Write → Gated Norm`（线性投影仍交给专用 GEMM Kernel）。Tile 尺寸（`16×128 / 32×128 / 64×128`）根据 `DeviceSpec.max_smem_per_block` 与 `sm_count` 参数化选择，不假设某张特定卡的 SMEM/寄存器配额。
- **Island B（Motor Verification Island）**：融合 `Final RMSNorm → Compact Head → Grammar Mask → Argmax/Top-K → Prefix Acceptance → Transaction Result`。

---

## 8. 未来演进一等公民扩展点

1. **`Dual-Layer Decision API`**：`motor/decision` 通过 `DecisionProbeHead`（实现 `IReadoutHead`）直接消费已有 Hidden State，分别输出 L1 感知变化与 L2 认知策略信号（0-decode-token，无需追加 KV/GDN 步；注：探针概率必须经校准验证）。
2. **可插拔 `Readout ABI`**：`CompactLexiconHead` / `FullVocabulary` / `DecisionProbeHead` / 未来 `DirectMotorHead` 共享 `ReadoutDescriptor` 与 `IReadoutHead`，零改动 `cortex/trunk`。
3. **`HybridRetinaVisualRouter`（`recurrent_router.pt`）**：P0 即固定 `VisualTokenPlan`（`48 B`）ABI。离线 `forge` 将 `6.25M` 参数转为纯权重镜像（BF16 约 `11.92 MiB`）。支持 Dense `K=880`（默认，256K 约 297 帧）与 Sparse `K=200/64`（256K 约 1,310 / 4,096 帧）+ 包含式 4-patch 光标中央凹（$K_{\text{total}} = K_{\text{global}} + K_{\text{fovea}}$），稀疏模式保留原始空间坐标并将 `router_state` 纳入 `Frontier` 版本管理。
4. **`model-mtp-preserved.safetensors`**：通过 `IProposalSource` 抽象统一 `SuffixProposalSource` (P0) 与 `MtpProposalSource` (Ext)。MTP 仅提议候选，不越过 `cortex` 验证与 `Transaction` 提交契约。

---

## 9. 多架构 CMake 构建与双层 Kernel 后端设计

### 9.1 硬件无关 CMake 构建策略

- **标准与参数化多架构**：C++20、CUDA C++20、Ninja；**取消对单一 CUDA 版本、单一 GCC 版本或单一 SM 架构的硬绑定**。
  - 通过标准 `CMAKE_CUDA_ARCHITECTURES` 参数化（默认 `80;89;90;100;120`，用户可按需传 `-DCMAKE_CUDA_ARCHITECTURES=native` 或任意列表）。
  - 兼容任意受当前 CUDA Toolkit 官方支持的 Host C++20 编译器，**禁止**默认加 `-allow-unsupported-compiler`。
  - 默认 `CMAKE_CUDA_SEPARABLE_COMPILATION OFF`（全关 RDC，设备函数走 `.cuh` 内联）与 `Fast Math OFF`。
- **可选 Arch Backend Plugins**：`TP_ENABLE_ARCH_PLUGINS`（可选 `sm_90a / sm_100a / sm_120a`）作为独立 `OBJECT` Target，仅在构建期编译探测通过时编入并注册到 `KernelDispatchTable`；未启用或探测失败时零报错，运行期自动使用通用基线。
- **阶段门控选项**：`-DTP_PHASE={0..4}` 控制编译子目录；`TP_BUILD_OFFLINE=OFF` 保证运行时与 Python/PyTorch 彻底隔离。

### 9.2 双层 Kernel 后端与 Capability Dispatch

所有算子强制遵循 **Tier 1 通用基线必编 + Tier 2 架构插件可选**，由启动期 `cortex/ops/dispatch` 读取 `DeviceSpec` 一次性绑定函数指针表（Graph 捕获前锁定，运行时零分支开销）：

| 算子类别 | 数学/精度语义 | Tier 1：跨架构通用基线（`sm_80+` 必编） | Tier 2：可选 Arch Backend Plugin（Capability Dispatch） | 静态 Workspace 与防呆 |
|---|---|---|---|---|
| **W4A16 NVFP4** (`168` 矩阵) | `E2M1 × E4M3(g=16) × scale_2`，激活保持 BF16（**严禁静默降级为 W4A4**） | Decode (`M=1..8`)：标准 CUDA Warp GEMV / Register-tiled Small GEMM；Prefill (`M=64..1024`)：分块解量化 (`32 MiB/tile`) + cuBLASLt BF16 | `sm_90a` WGMMA Mixed-Input Mainloop；`sm_100a / sm_120a` Blackwell CUTLASS Mixed-Input / TMA 异步流式解量化 | `NVFP4Layout` 锁定 nibble 端序、`scale_2` 乘除约定与共享关系 |
| **BF16 GEMM** (`self_attn`, `visual`, `in_proj_ba`, `Readout`) | BF16 输入，FP32 累积 | `cuBLASLt` 启动期启发式选择 + 冻结算法（天然跨 `sm_80..120+`） | 同 cuBLASLt 自动按当前硬件选最优算法 | Workspace 上限由 `TargetProfile` 裁剪，启动期在真实 Arena 地址预热并冻结 |
| **Full Attention** (8 层) | `GQA 16:4`, `head_dim=256`, `FP8 KV + FP16 Scale`, `attn_output_gate`, Interleaved M-RoPE `[11,11,10]` | 标准 CUDA GQA KV 复用 + 在线 Softmax + Split-KV（`sm_80` 软件 FP8 解码，`sm_89+` 硬件 FP8 指令） | `sm_90a / sm_100a / sm_120a` TMA 异步 KV 预取 + WGMMA FlashAttention | Split-KV Partial 仅需 `~16.1 MiB`（8 tokens × 128 splits），所有索引 64-bit |
| **GatedDeltaNet** (24 层) | FP32 状态 $S$, Causal Conv1d (`k=4`), `beta=sigmoid(b)`, `g=-exp(A_log)*softplus(a+dt_bias)` | P0: 标准 CUDA FP32 Sequential + Chunkwise Scan (`chunk=32/64`)；P1: 通用 `Apply2` Delta Journal | `sm_90a+` TMA 根状态 Tile 异步加载 + 参数化 SMEM Persistent Island A | Sequential 为真值基线，Scan / Delta / Island 逐级对齐 |

---

## 10. Oracle 差分验证体系（O0–O7）

### 10.1 三条参考线与单变量消融阶梯

- **Reference A (`R0`)**：`OpenSkydive-9B-preview` BF16（高精度结构参考）
- **Reference B (`R1`)**：`OpenSkydive-9B-Single256K-NVFP4` 独立解量化权重 + BF16 KV（同权重数学参考）
- **Reference C (`R2`)**：同 NVFP4 权重 + 目标 FP8 KV + 受限语法（目标执行语义参考）
- **消融阶梯**：`R1 → T0 (CUDA Ref)` 定位解码与基础数学；`T0 → T1 (W4A16 Generic)` 定位通用 NVFP4 Kernel；`T1 → T1p (Arch Plugin)` 验证架构插件与通用基线等价；`T1 → T2 (FP8 KV)` 定位 KV 量化；`T2 → T3 (Shadow+Graph)` 定位事务与 Graph；`T3 → T4 (Delta)` 定位低秩重排；`T4 → T5 (Island)` 定位融合误差。

### 10.2 `*.tpfixture` 二进制格式

Little-endian、零 Python Pickle、`FixtureHeader` (128B) + `FixtureTensorRecord[N]` (128B/条) + Metadata/String Table + **256B 对齐** Payload；记录 `model_fingerprint`、`input_fingerprint` 与每张量 CRC 校验，读取期强制检查偏移、乘法溢出与截断。

### 10.3 O0–O7 验收门限矩阵（设 $R = \max(1, \|r\|_\infty)$）

| 级别 | 审计对象 | 数值门限（同数学语义参考） | 离散 / 不变量要求 |
|---|---|---|---|
| **O0** | 权重镜像、NVFP4 重排、Compact 行映射 | **Bit-exact** | 100% 匹配，0 未识别 Tensor |
| **O1** | 单算子（通用基线 & 可选 Arch Plugin） | FP32 GEMM `3e-5R`/`1e-5`；BF16 GEMM `1.6e-2R`/`6e-3`；NVFP4 同解量化 `2e-2R`/`8e-3`；FP32 GDN `5e-5R`/`2e-5` | NVFP4 解码 & FP8 同规则量化 Bit-exact；Plugin 与 Generic 同语义 |
| **O2** | 单层 Decoder（Full Attn & GDN） | `max_abs <= 0.04R`, `rel_l2 <= 0.015`, `cos >= 0.9998` | Shape / 位置 / 门控映射 100% |
| **O3** | Tape / GDN / Conv State | FP8 KV Bit-exact；GDN 局部递推 `rel_l2 <= 1e-4` | Cursor / Epoch / Clock 100% |
| **O4** | 32 层全模型 + Readout | `max_abs <= 0.08R`, `rel_l2 <= 0.03`, `cos >= 0.999` | Margin $m > 2\delta$ 样本 Top-1 **100%**，全样本 $\ge 99.5\%$ |
| **O5** | Transaction / Suffix Burst / Delta Journal | Rollback **Bit-exact**；Delta (depth $\le 8$) `2e-4R`/`5e-5` | 全部 $0 \le a \le L$ 接受长度与提交路径 **100%** 一致 |
| **O6** | Eager vs CUDA Graph Replay | 固定算法与顺序下 **Bit-exact** | 100% 一致，SEAL 后 0 分配 / 0 重捕获 |
| **O7** | FrameRing + ExecutionReceipt 闭环 | 连续 10,000 步无泄漏与异常漂移 | 去重、超时 Unknown 不重发、在途帧保护 100% |

---

## 11. 最易踩的 10 个致命实现陷阱与防呆检查

| # | 致命陷阱 | 自动化防呆检查（`forge` / `oracle`） |
|---|---|---|
| 1 | **RMSNorm `1+w` vs `w` 混用**（Qwen3.5 主干与 Gated/Visual Norm 偏移不同，或提前 BF16 舍入） | `forge` 为每个 Norm 固化 `norm_kind / weight_offset / accum_dtype`；`oracle` 必测 `weight=0` 与 `weight=1` |
| 2 | **Full Attn Q/Gate 8192 维排布与门控位置错误**（`[Q0..Q15\|G0..G15]` vs `[Q0,G0\|...]`，或把 $\sigma(g)$ 放 $W_o$ 之后） | `forge` 校验 `q_proj.rows==8192, gate_layout!=UNKNOWN`；`oracle` 用每 Head 唯一标记验证拆分与 $W_o(o \odot \sigma(g))$ |
| 3 | **GDN Q/K/V Head 非对称（16/16/32）与 Conv1d 通道/方向错误**（误将 8192 三等分，或让 `z/a/b` 经过 Conv） | `forge` 断言 `q+k+v == qkv_rows == conv_channels` 且 `v_heads % k_heads == 0`；`oracle` 跑单通道脉冲 + 4 步滑窗测试 |
| 4 | **GDN `A_log` / `dt_bias` / `a,b` 顺序与符号错误**（漏负号、漏 `exp(A_log)` 或重复 `exp`） | 断言 `log_decay <= 0`, `0 <= alpha, beta <= 1`；Golden 必测 `a,b in {-20, 0, +20}` + 非零 `dt_bias`/`A_log`/初始状态 |
| 5 | **M-RoPE `[11,11,10]` 与 `partial_rotary_factor=0.25` 错位**（64 通道=32 旋转对、192 非旋转通道；交错 vs 分段） | `forge` 导出 `rope_axis_map[32]` 与 `inv_freq[32]`；`oracle` 必测 `t != h != w`（纯文本 `t=h=w` 测不出交错错误） |
| 6 | **NVFP4 Nibble 端序、Group-16 跨界、共享 `scale_2` 与 W4A4 混淆** | `oracle` 穷举全部 16 E2M1 与 256 packed byte，重点测 `k=15→scale[0]` / `k=16→scale[1]` 与非单位 `scale_2` |
| 7 | **256K FP8 KV 32-bit 地址溢出**（`4,096 MiB = 2^32 B`，32-bit 乘法右值溢出） | 强制 64-bit 索引；`oracle` 必测 `token = {0, 131071, 131072, 262143}` + 越界 `capacity` 拒绝 + Canary 保护 |
| 8 | **cuBLASLt 对齐漂移、跨卡算法缓存误复用与 Graph Capture 冲突** | 算法选择结果与 `DeviceSpec` 绑定不跨卡盲用；启动期在真实 Arena 地址按所有 Shape/对齐预热、冻结 Plan，`SEAL` 后监控 0 分配 |
| 9 | **Suffix Burst Logit 错位（$c_i \leftrightarrow h_i$）、Padding 泄漏与部分接受 GDN 超前** | `Frontier` 保存 `last_hidden` ($h_0$)；Padding 强制 $\alpha=1, u=0$；穷举 $L=1..8$ 全部 44 种 $(L, a)$ 组合与 Sequential 对齐 |
| 10 | **视觉 RGBX/BGRX、Pitch、Patch 网格与 Merger 顺序错位** | `oracle` 用纯色 R/G/B、水平/垂直渐变、编号棋盘格逐级审计 `Raw → RGB → Patch → ViT → Merger → PositionPlan` |

---

## 12. 增量开发路线与分阶段验收清单（Phase 0 → Phase 4）

> **三条实施铁律**：1) **Correctness before Fusion**（先非融合验收再融合）；2) **Reference before Optimization**（每算子保留独立参考与通用基线）；3) **No Silent Approximation**（任何近似显式声明）。

```mermaid
flowchart TD
    P0["Phase 0: ABI + DeviceSpec + Forge + Arena + Fixture"] --> G0{"Gate 0"}
    G0 --> P1["Phase 1: Generic Ops + Optional Arch Plugins + Single Layer"]
    P1 --> G1{"Gate 1"}
    G1 --> P2["Phase 2: 32L Cortex + 256K FP8 Tape + Compact Verifier"]
    P2 --> G2{"Gate 2"}
    G2 --> P3["Phase 3: Shadow Tx + Burst + Graph + Retina + Receipt"]
    P3 --> G3{"Gate 3 (P0 RELEASE)"}
    G3 --> P4["Phase 4: Delta Journal + Persistent Islands + Ext ABI"]
    P4 --> G4{"Gate 4 (P1 RELEASE)"}
```

### Phase 0：地基、硬件能力探测、离线编译器与数据契约
- **Targets**：`tp_abi`, `tp_host`（含 `device_probe`）, `tp_device`, `tp_arena`, `tp_fixture`, `tp_abi_check`, `tp_device_probe_test`, `tp_image_inspect`, `tp_arena_smoke` + 离线 `forge` / `oracle_export`。
- **Exit Gate 0**：
  - [ ] `tp_abi_check` 纯 C++20 编译器（无 CUDA Header）通过，且与 CUDA 编译单元 `sizeof/alignof/offsetof` 一致；
  - [ ] `DeviceSpec` 运行时探测与 `forge --vram-budget` 参数化求解在模拟 16GB / 24GB / 80GB Profile 下均生成合法无重叠 `MemoryPlan`；
  - [ ] 原始模型 0 未识别 Tensor；NVFP4 重排与 Compact Head 512 行逐字节可逆；Fixture 损坏检测通过。

### Phase 1：单算子（通用基线 + 可选插件）与单层数值对齐
- **Targets**：`tp_numeric`, `tp_ops_dispatch`, `tp_ops_generic`, `tp_gemm_bf16`, `tp_nvfp4_{reference,decode,prefill}`, `tp_norm`, `tp_rope`, `tp_attention`, `tp_gdn`, `tp_scan`, `tp_decoder_layer`, `tp_opcheck`, `tp_layercheck`（+ 可选 `tp_arch_sm*`）。
- **Exit Gate 1**：
  - [ ] Tier 1 通用基线通过全部 O1 单算子与 O2 单层（Full Attn + GDN）数值门限；
  - [ ] 任意已启用的 Tier 2 Arch Backend Plugin 与 Tier 1 通用基线通过同语义差分审计；
  - [ ] 覆盖模型全部真实 GEMM Shape，Decode `M=1..8`，Prefill `M={63,64,65,255,256,257,880,1024}`；
  - [ ] GDN Sequential 与 Chunkwise Scan 在非零初始状态下对齐；M-RoPE 通过 `t != h != w` 测试。

### Phase 2：32 层全模型 + 256K FP8 Tape + Compact Motor Verifier
- **Targets**：`tp_tape`, `tp_cortex`, `tp_embedding`, `tp_lexicon`, `tp_grammar`, `tp_readout`, `tp_motor`, `tp_decode`, `tp_modelcheck`, `tp_tape_stress`, `tp_motor_verify`。
- **Exit Gate 2**：
  - [ ] 32 层逐层 Hidden、24 层 GDN 状态、8 层 KV 有效前缀通过 O2–O4 审计；
  - [ ] 256K FP8 Tape 精确 `4,294,967,296 B` + `33,554,432 B` Scale，`capacity-1` 可写、`capacity` 拒绝；
  - [ ] `CompactOnly` 模式下全量 `lm_head` 不驻留 GPU，`FullLmHeadResident` 模式下 GPU 直算全词表通过验证；
  - [ ] 实际 GPU 显存峰值严格落在求解出的 `MemoryPlan` 内。

### Phase 3：P0 完整事务闭环（**P0 Release**）
- **Targets**：`tp_transaction`, `tp_burst`, `tp_graph`, `tp_retina`, `tp_frame_ring`, `tp_receipt`, `tp_actuator`, `tp_clock`, `tp_engine` + 对应 check/replay 测试。
- **Exit Gate 3（P0 Release）**：
  - [ ] 全部 44 种 $(L \in 1..8, 0 \le a \le L)$ 事务接受组合与 Sequential 等价，回滚 Bit-exact；
  - [ ] CUDA Graph Pool 全部启动期捕获/实例化/预热，Eager vs Graph Bit-exact，**`SEAL` 后 0 分配 / 0 重捕获**；
  - [ ] Dense `880 × 4096` ViT + Merger 通过 Golden；FrameRing 保护 `GPU_IN_FLIGHT`；
  - [ ] `ExecutionReceipt` 超时/部分执行零盲目重发；连续 10,000 步录制轨迹压力回放 0 泄漏/0 崩溃。

### Phase 4：P1 核武器与未来扩展接入（**P1 Release**）
- **Targets**：`tp_delta`, `tp_branch_overlay`, `tp_gdn_island`, `tp_motor_island`, `tp_delta_check`, `tp_island_bench`, `tp_extension_check`。
- **Exit Gate 4（P1 Release）**：
  - [ ] Delta Journal 单节点主载荷精确 `789,504 B`，免物化 `Apply2` 与 Sequential 误差满足 O5 门限；
  - [ ] 兄弟分支零 KV/Conv/GDN 污染，任意丢弃路径 O(1) 回滚且不改 Canonical State；
  - [ ] Island A / B 参数化 Tile 适配不同 SM/SMEM 规格，与非融合实现数值一致且有可复现净性能收益；
  - [ ] `DecisionProbeHead`、`HybridRetinaVisualRouter`、`MtpProposalSource` 三大扩展点均可在零改动 `cortex` ABI 下独立绑定验证。

### 第一批立即创建的 12 个启动文件
```text
CMakeLists.txt                   CMakePresets.json
core/abi/scalar.hpp              core/abi/device_spec.hpp
core/abi/tensor.hpp              core/abi/model.hpp
core/abi/memory.hpp              core/host/device_probe.hpp
forge/inspect/model_catalog.py   forge/pack/nvfp4.py
oracle/fixture/schema.py         tests/abi_layout.cpp
```

---

## 13. 架构决议总表（ADR-001 ~ ADR-032）

| ADR | 决议摘要 | 阶段 |
|---|---|---|
| ADR-001 | 新增纯 C++20 Header-only `core/abi`，严禁包含 CUDA Header 与业务逻辑 | P0 |
| ADR-002 | `engine` 为唯一组合根，`clock` 为唯一时间线协调者 | P0 |
| ADR-003 | `Tape`、`Frontier`、`Transaction` 为三大一级抽象 | P0 |
| ADR-004 | 权重驻留由 `TargetProfile.residency` 参数化决定：16GB 默认 `CompactOnly`（完整 `embed` GPU 常驻、移除全量 `lm_head`），24GB+ 自动允许 `FullLmHeadResident` | P0 |
| ADR-005 | `CompactLexiconHead` 默认容量 512（4 MiB），明确定义为 Grammar-Constrained Motor Decoding | P0 |
| ADR-006 | 参数化长度（最高 256K）FP8 Flat KV Tape + 每 Token 每 Head 独立 FP16 Scale（`16 KiB + 128 B / token`） | P0 |
| ADR-007 | P0 采用双 Frontier Bank（A/B）+ 部分接受前缀重放，杜绝 GDN 超前污染 | P0 |
| ADR-008 | `forge` 按 `TargetProfile / --vram-budget` 参数化编译 `MemoryPlan`，`arena` 启动后 `SEAL`（运行时 0 分配） | P0 |
| ADR-009 | 256B `DeviceStepControlBlock` + 预实例化分桶 CUDA Graph Pool（运行时 0 重捕获） | P0 |
| ADR-010 | 无 PNG 4 槽 `FrameRing`，SHM 必达、DMA-BUF 启动期能力探测优选 | P0 |
| ADR-011 | 模型 `Transaction` 与物理执行 `ExecutionReceipt` 双状态机严格分离 | P0 |
| ADR-012 | P0 单链 `Suffix Burst`，确定性受限贪心优先，`Frontier` 保存 `last_hidden` 防 off-by-one | P0 |
| ADR-013 | P1 FP32 `Transactional GDN Delta Journal`（`0.7529 MiB/node`, 容量参数化，默认 `64 nodes / depth 8`） | P1 |
| ADR-014 | P1 配套 `BranchKVOverlay`、祖先链 Conv 恢复与融合 `Apply2` + 逆向累乘 | P1 |
| ADR-015 | P1 采用两个参数化局部 Persistent Island（GDN State Island + Motor Verification Island） | P1 |
| ADR-016 | `IReadoutHead`、`VisualTokenPlan`、`IProposalSource` 作为一等公民可替换边界 | Ext |
| ADR-017 | `DecisionProbeHead`、`HybridRetinaVisualRouter`、`MTP` 独立扩展，不侵入主干 | Ext |
| ADR-018 | Phase 0–4 各自独立构建，硬性 Exit Gate 阻止跨阶段推进 | P0 |
| ADR-019 | `oracle` 建立 BF16 / 同 NVFP4 权重 / 目标执行语义三条参考线与单变量消融阶梯 | P0 |
| ADR-020 | `*.tpfixture` 采用版本化、Little-endian、256B 对齐二进制格式，零 Pickle | P0 |
| ADR-021 | 每个关键算子保留独立 Reference 实现，遵循 Correctness before Fusion | P0 |
| ADR-022 | 标准多架构参数化 `CMAKE_CUDA_ARCHITECTURES`（覆盖 `sm_80..120+`），C++20 / CUDA C++20、`RDC OFF`、`Fast Math OFF`，不绑定单一宿主机编译器版本 | P0 |
| ADR-023 | 架构特化 Kernel（`sm_90a / sm_100a / sm_120a`）仅作为可选 **Arch Backend Plugin**，经独立构建/运行 Probe 挂载，失败则透明回退通用基线 | P0 |
| ADR-024 | 严格区分 `W4A16_NVFP4` 与原生 `W4A4`，禁止静默改变激活精度 | P0 |
| ADR-025 | `cuBLASLt` 全部算法在启动期于当前 `DeviceSpec` 真实 Arena 地址选择、预热、校验并冻结 | P0 |
| ADR-026 | 每个 Kernel 提供静态 `WorkspaceRequirement` Contract 供 `forge` 参数化着色 | P0 |
| ADR-027 | 所有模型特殊数学语义（Norm 偏移、Q/Gate 排布、GDN 符号、M-RoPE 轴表）由 Forge+Oracle 双锁 | P0 |
| ADR-028 | Tape 所有跨层/跨 Token 地址与容量计算强制使用 64-bit 安全运算 | P0 |
| ADR-029 | GDN Sequential 为递推真值基线，Chunkwise Scan / Delta Journal / Island 逐级验收 | P0/P1 |
| ADR-030 | 任何性能优化必须对应相同数学语义、相同输入与相同接受策略的可复现净收益 | P0/P1 |
| ADR-031 | 确立 **Model-Specialized, Hardware-Portable** 原则，引入 `DeviceSpec / TargetProfile` 彻底解耦硬件规格 | P0 |
| ADR-032 | 建立双层 Kernel 后端体系（`sm_80+` 必编通用基线 + 启动期 Capability Dispatch 挂载可选 Arch Plugin） | P0 |

---

## 附录 A：16GB 消费卡静态显存配置实例（参考示例）

> 本附录仅为 `forge --vram-budget 15923MiB` 在典型 16GB 消费级 GPU（例如 RTX 5060 Ti 16GB，总显存 `16,311 MiB`、初始化 CUDA Context 后可用 `~15,923 MiB`）上的一个具体求解实例，**不代表引擎对 16GB 或该卡型的任何硬编码**。

| 静态分区 | 求解预算 (MiB) | 生命周期 | 实例说明（`ResidencyPolicy = CompactOnly`, `max_tape_len = 262,144`） |
|---|---:|---|---|
| `W_BASE` | `7,176` | Permanent | 移除 `lm_head` 后的常驻权重（含完整 `embed_tokens`、`visual`、`self_attn`、168 NVFP4 矩阵） |
| `W_LEXICON` | `4` | Permanent | `CompactLexiconHead`（512 行 × 4096 × 2B = `4.0 MiB`） |
| `KV_DATA` | `4,096` | Permanent | 256K FP8 KV Flat Tape（`4,294,967,296 B`） |
| `KV_SCALE` | `32` | Permanent | 每 Token 每 Head 独立 FP16 Scale（`33,554,432 B`） |
| `FRONTIER_BANKS` | `104` | Permanent | 双 GDN Bank（`2 × 48 MiB`）+ 双 Conv 尾窗 + `last_hidden` + 对齐 |
| `DELTA_PRIMARY` | `64` | Reserved (P1) | 64 节点 FP32 Delta Journal 主载荷（`48.19 MiB` + 元数据与对齐） |
| `DELTA_AUX` | `16` | Reserved (P1) | `BranchKVOverlay` 与 Conv 增量 |
| `FRAME_RING` | `128` | Permanent | 4 槽 4K RGBX 上限（`126.56 MiB`） |
| `WORKSPACE_COLORED` | `2,048` | Aliased | ViT / Prefill / Decode / Split-KV / Scan / Fallback 着色复用区 |
| `WEIGHT_LAYOUT_META` | `256` | Permanent | 重排填充、Quant Descriptor、LUT、256B Control Block |
| `GRAPH_RUNTIME` | `512` | External Reserve | CUDA Graph 实例、cuBLASLt / 驱动内部缓冲预留 |
| **预算总计** | **`14,436`** | | 应用自管 Arena 上限 = **`13,924 MiB`** |
| **安全余量** | **`1,487`** | | **9.34%** 余量（对比 `15,923 MiB` 可用基线） |
