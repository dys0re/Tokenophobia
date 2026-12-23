# Tokenophobia — 8 周工程实施路线图（ROADMAP v1.0）

> **核心原则**：以**每周可展示的 Benchmark 战果**驱动开发，以 **Oracle Gate（O0–O7）** 决定是否允许进入下一阶段。  
> **实施铁律**：`Correctness before Fusion` · `Reference before Optimization` · `No Silent Approximation` · **可砍优化，不可砍 Gate**。  
> **架构依据**：[ARCHITECTURE.md](ARCHITECTURE.md)（v1.1，Model-Specialized, Hardware-Portable，严格单轨迹）  
> **实测基线**：[../bench/baseline_results.json](../bench/baseline_results.json)（vLLM `0.35.0` & SGLang `1.0.1` on OSWorld 3-Task Baseline）

---

## 1. 里程碑全景（M0 → M6+，共 8 周 / 40 人天）

```mermaid
flowchart LR
    M0["M0 Foundation<br/>W1 (D1-5)<br/>Phase 0 + O0"] --> M1["M1 Kernels & Layers<br/>W2-3 (D6-15)<br/>Phase 1 + O1-O2"]
    M1 --> M2["M2 Full Cortex & Tape<br/>W4 (D16-20)<br/>Phase 2 + O3-O4"]
    M2 --> M3["M3 Closed Loop (Eager)<br/>W5 (D21-25)<br/>Phase 3a"]
    M3 --> M4["M4 P0 Release<br/>W6 (D26-30)<br/>Phase 3b + O5-O7"]
    M4 --> M5["M5 P1 Release<br/>W7-8 (D31-40)<br/>Phase 4 + Gate 4"]
    M5 -.-> M6["M6+ Extensions<br/>Post-W8 (~6d)<br/>Decision / Router / MTP"]
```

| 里程碑 | 时间 | 对应架构阶段 | 核心交付 | 每周可展示战果（可进 README / 面试） | 必过门限 |
|---|---|---|---|---|---|
| **M0 Foundation** | W1 · D1–5 | Phase 0 | `core/abi`、`device_probe`、`forge` 参数化着色、`arena`、`oracle` Fixture 导出 | 权重地图、`lm_head` **1,940 MiB → 4 MiB（485× 缩减）**、16/24/80GB Profile 求解图 | Gate 0 (`O0`) |
| **M1 Kernels & Layers** | W2–3 · D6–15 | Phase 1 | Tier 1 通用算子（NVFP4/BF16/Norm/M-RoPE/Attn/GDN）+ 双类 Decoder Layer | **Early Win**：真实 Hidden State 下 Compact vs Full Head 实测延迟/带宽图 + GEMM Roofline | Gate 1 (`O1–O2`) |
| **M2 Full Cortex & Tape** | W4 · D16–20 | Phase 2 | 32 层全模型、256K FP8 Flat Tape、`CompactLexiconHead` + Grammar 状态机 | 首次脱离 PyTorch/vLLM 生成真实 `ActionPacket` + 256K 显存平直曲线 | Gate 2 (`O3–O4`) |
| **M3 Closed Loop (Eager)** | W5 · D21–25 | Phase 3a | 27 层 ViT + Merger、SHM 无 PNG `FrameRing`、双 Bank Shadow Tx、`ExecutionReceipt` | 首个 OSWorld 任务端到端 Eager **PASS** + 无 PNG 采集延迟对比 | 闭环对齐 |
| **M4 P0 Release** | W6 · D26–30 | Phase 3b | 单链 `Suffix Burst`、分桶预实例化 CUDA Graph Pool、万步压测、双榜全量对比 | **3/3 OSWorld PASS** + 公平榜/产品榜对比 vLLM `0.35.0` & SGLang `1.0.1` + Nsight 报告 | Gate 3 (`O5–O7`) |
| **M5 P1 Release** | W7–8 · D31–40 | Phase 4 | `Transactional GDN Delta Journal` + `BranchKVOverlay` + 2 个局部 Persistent Islands + 扩展 ABI 绑定 | **核心系统论文级消融**：全快照 vs 重放 vs 低秩日志（延迟/HBM/误差曲线）+ Island 净收益 | Gate 4 (`O5–O6`) |
| **M6+ Extensions** | Post-W8 (~6d) | Ext | `DecisionProbeHead`、`HybridRetinaVisualRouter`、`MtpProposalSource` 实测 | 0-token 决策校准曲线、`K=880/200/64` 对比、MTP 接受率消融 | Ext Gate |

---

## 2. 40 天精细执行表（W1 → W8）

### W1（D1–D5）：M0 Foundation — 地基、契约与 Fixture 先行

> **核心策略**：W1 同步把 ViT、单层、32 层的 `*.tpfixture` Golden 全部离线导出完毕，避免拖到 W5 才找参考答案。

| 天数 | 任务内容 | 产出文件 / CMake Target | 验收动作 |
|---|---|---|---|
| **D1** | 初始化 CMake 多架构构建骨架（`CMAKE_CUDA_ARCHITECTURES` 参数化、`RDC OFF`、`Fast Math OFF`）与 `core/abi` 纯 C++20 头文件 | `CMakeLists.txt`, `CMakePresets.json`, `core/abi/{scalar,device_spec,tensor,model,memory}.hpp`, `tests/abi_layout.cpp` | `tp_abi_check` 纯 g++（无 CUDA header）与 nvcc `sizeof/alignof/offsetof` 100% 一致 |
| **D2** | 实现运行时硬件探测 `core/host/device_probe.hpp` + `core/abi/{state,transaction,readout,receipt,frame}.hpp` | `tp_abi`, `tp_host`, `tp_device_probe_test` | 实机探测输出完整 `DeviceSpec`；静态断言全部 ABI POD 尺寸 |
| **D3** | 编写离线 `forge` 模型检视、NVFP4 重排与 512 行 `CompactLexiconHead` 打包器 | `forge/inspect/model_catalog.py`, `forge/pack/{nvfp4,lexicon}.py` | 原始 checkpoint **0 未识别 Tensor**；NVFP4 与 512 行 Compact Head **O0 Bit-exact** 可逆 |
| **D4** | 编写 `forge` 参数化静态显存着色器（`--vram-budget`）与运行时 `arena`（支持 `SEAL` 与 Canary 哨兵） | `forge/plan/memory_colorer.py`, `arena/`, `tp_arena_smoke` | 模拟 16GB / 24GB / 80GB Profile 均生成合法无重叠 `MemoryPlan`；`SEAL` 后 0 分配 |
| **D5** | 编写 `oracle` 256B 对齐二进制 `*.tpfixture`（零 Pickle）导出器，提前导出 R0/R1/R2 单算子、单层与 ViT Golden | `oracle/fixture/schema.py`, `oracle/export_goldens.py`, `tp_fixture`, `tp_image_inspect` | **Gate 0 通过**：损坏/截断检测 100% 拦截；拿到 **Early Win #0**（重量地图 + 485× Head 体积缩减） |

---

### W2–W3（D6–D15）：M1 Kernels & Layers — 十大陷阱按爆炸半径逐个拆弹

| 天数 | 任务内容 | 拆弹目标（对应 ARCHITECTURE §11） | 验收动作 |
|---|---|---|---|
| **D6–D7** | **Early Win #1**：实现 `CompactLexiconHead`（512×4096）+ Fused Tile-Local Argmax vs 全词表（248,320×4096）GEMV 独立基准 | 验证核心卖点，W2 初即出第一组真实 CUDA Event 加速数据 | `M=1/8/16` 延迟、有效 DRAM 带宽、合法词表 Top-1 一致率 100% |
| **D8–D9** | 实现 `tp_ops_dispatch` + Tier 1 通用基线：NVFP4 参考解码、Generic W4A16 GEMM（`cuBLASLt` / CUTLASS）与 BF16 GEMM | **陷阱 1 & 6**：NVFP4 Nibble 端序、Group-16 跨界、共享 `scale_2` | 穷举 16 E2M1 / 256 packed byte Bit-exact；覆盖真实 Shape `M=1..8` & `M={63,64,65,255,256,257,880,1024}` |
| **D10** | 实现 `tp_norm`（固化 `1+w` vs `w` 偏移）与 `tp_rope`（M-RoPE `[11,11,10]` 交错 + `partial_rotary_factor=0.25`） | **陷阱 1 & 5**：`weight=0/1` 测试；`t != h != w` 三轴错位测试 | 通过 O1 门限 |
| **D11–D12** | 实现 Full Attention（8192 维 Q/Gate 拆分与 $W_o(o \odot \sigma(g))$）与单层 Full-Attn Decoder (`layers.3`) | **陷阱 2**：每 Head 唯一标记验证拆分与门控位置 | 单层 Full-Attn 通过 O2（`rel_l2 <= 0.015`, `cos >= 0.9998`） |
| **D13–D14** | 实现 GDN Sequential（16/16/32 非对称 Head + Conv1d kernel=4 + `A_log`/`dt_bias` 符号与范围）与 Chunkwise Scan | **陷阱 3 & 4**：单通道脉冲 + `a,b ∈ {-20,0,+20}` + 非零初态长序列对齐 | Sequential 与 Chunkwise 在非零初态下 `rel_l2 <= 1e-4` |
| **D15** | 组装单层 GDN Decoder (`layers.0`) + 可选 Tier 2 Arch Plugin 接口验证（不阻塞） | 完成 `tp_opcheck` & `tp_layercheck` 全量回归 | **Gate 1 通过**：Tier 1 通用基线全过 O1–O2；产出 GEMM Roofline 图 |

---

### W4（D16–D20）：M2 Full Cortex & Tape — 32 层全模型与 256K FP8 磁带

| 天数 | 任务内容 | 拆弹目标 | 验收动作 |
|---|---|---|---|
| **D16–D17** | 实现 256K FP8 Flat KV Tape（`16 KiB + 128 B / token`）与 64-bit 安全寻址、Canary 越界保护 | **陷阱 7**：`4,096 MiB = 2^32 B` 32-bit 乘法溢出 | `tp_tape_stress`：`token = {0, 131071, 131072, 262143}` 读写正确，`capacity` 拒绝越界 |
| **D18** | 串联 32 层 `[GDN×3 → FullAttn]^8` 电路、`tp_embedding` 与双 Residency Policy（16GB `CompactOnly` / 24GB+ `FullLmHeadResident`） | 32 层误差累积审计 | `tp_modelcheck`：32 层 Hidden、24 层 GDN 状态、8 层 KV 通过 O2–O4 |
| **D19** | 实现 `motor/lexicon`、`motor/grammar`（OpenSkydive `<\|action_start\|>dx dy wheel<\|action_sep\|>S0..S5<\|action_end\|>` 有限状态机）与 `IReadoutHead` | 双模态 `MOTOR_PACKET` vs `THOUGHT_ESCAPE`（`thought_start=248080` 首 token 仲裁） | Margin $m > 2\delta$ 样本 Top-1 **100%**，全样本 $\ge 99.5\%$ |
| **D20** | 联调离线多步文本/视觉 Prompt 生成真实 `ActionPacket`，测 256K 显存占用与单步 eager decode 延迟 | 显存峰值核对 | **Gate 2 通过**：首次零 PyTorch/vLLM 吐出真实 `ActionPacket`；峰值显存严格落在 `MemoryPlan` 内 |

---

### W5（D21–D25）：M3 Closed Loop (Eager) — 视觉、无 PNG 帧环与 OSWorld 闭环

| 天数 | 任务内容 | 拆弹目标 | 验收动作 |
|---|---|---|---|
| **D21–D22** | 实现 `retina`：27 层静态 ViT 电路 + 2×2 Spatial Merger + `VisualTokenPlan`（Dense `K=880`） | **陷阱 10**：纯色 R/G/B、渐变、编号棋盘格逐级对齐 | `880 × 4096` ViT 输出与 W1 导出的 Golden 对齐 |
| **D23** | 实现无 PNG 4 槽 SHM `FrameRing`（融合 GPU Kernel：BGRX→RGB、双线性 1280×720、指针合成、Normalize、Patch Packing） | 保护 `GPU_IN_FLIGHT` 槽位；校验输入分布与协议一致性 | 采集+预处理从 `214–573 ms` 压至 `< 30 ms`；像素级对齐参考实现 |
| **D24** | 实现 `clock/transaction`（P0 双 Frontier Bank A/B + 部分接受前缀重放）与 `clock/receipt`（`Propose → Dispatch → Reconcile`） | **陷阱 9**：`Frontier` 保存 `last_hidden` 防 off-by-one；超时 Unknown 零盲目重发 | 全部 44 种 $(L \in 1..8, 0 \le a \le L)$ 事务接受组合与 Sequential 100% 等价 |
| **D25** | 接入 OSWorld VirGL 环境（严守 GPU 隔离红线），Eager 模式跑通第一个 Baseline 任务 | 端到端闭环打通 | **Milestone 战果**：首个 OSWorld 任务（如 `os/f9be0997`）端到端 **PASS (`score=1.0`)** |

---

### W6（D26–D30）：M4 P0 Release — Suffix Burst、CUDA Graph 与全量对标验收

| 天数 | 任务内容 | 拆弹目标 | 验收动作 |
|---|---|---|---|
| **D26** | 实现单链 `motor/burst`（`dx dy` 后确定低熵后缀 `wheel + S0..S5 + END` 一次前向验证）与 Padding 恒等约束（$\alpha_{\text{pad}}=1, u_{\text{pad}}=0$） | 实测真实 OSWorld 轨迹后缀命中率与 `CommittedTokensPerWeightSweep` | 通过 O5 门限，回滚 Bit-exact |
| **D27–D28** | 实现 `clock/graph`：256B `DeviceStepControlBlock` + 预实例化分桶 CUDA Graph Pool + `cuBLASLt` 启动期真实地址预热冻结 + 3 逻辑流（`S_ingress / S_compute / S_egress`） | **陷阱 8**：`cuBLASLt` 算法缓存绑定 `DeviceSpec`，杜绝 Graph 期间隐式分配 | **O6 Bit-exact**（Eager vs Graph）；**`SEAL` 后 0 分配 / 0 重捕获** |
| **D29** | 连续 10,000 步录制轨迹压力回放（O7）+ 3 个 OSWorld Baseline 任务双榜全量对比测试（vLLM `0.35.0` / SGLang `1.0.1` / Tokenophobia P0） | 0 显存泄漏 / 0 崩溃 / 3/3 PASS | 生成完整对比 JSON、Nsight Compute Roofline 与延迟拆解图 |
| **D30** | 修复回归缺陷、冻结 **P0 Release** Tag 与复现文档 | 若任意 Gate 未过，发 `P0-RC` 而不造假过关 | **Gate 3（P0 Release）全绿通关** |

---

### W7–W8（D31–D40）：M5 P1 Release — 原创核武器与扩展 ABI 绑定

| 天数 | 任务内容 | 核武器交付 | 验收动作 |
|---|---|---|---|
| **D31–D33** | 实现 `cortex/delta`：FP32 `Transactional GDN Delta Journal`（精确 `789,504 B/node`，64 节点 / 深度 8）+ 逆向累乘防下溢 + 融合 `Apply2(parent, k_t, q_t)` | 数学与 Kernel 深度天花板 | `tp_delta_check`：depth $\le 8$ 满足 O5（`2e-4R / 5e-5`） |
| **D34–D35** | 实现 `BranchKVOverlay` + 祖先链 Conv 恢复 + 三方案同台基准（**全快照 vs 回滚重放 vs 低秩 Delta Journal**） | 实测延迟、HBM 流量、峰值显存、数值误差四维曲线 | 兄弟分支零污染，任意丢弃路径 O(1) 回滚 |
| **D36–D37** | 实现两个参数化局部 Persistent Islands：`islands/gdn_state_island`（GDN 递推 + Journal + Norm）与 `islands/motor_verify_island`（Compact Verifier + Grammar + Argmax） | 参数化 Tile 适配不同 SM/SMEM 规格 | 与非融合实现 O5–O6 一致且具备可复现净性能收益 |
| **D38** | 完成三大扩展接口独立绑定验证（零改动 `cortex` ABI）：`DecisionProbeHead`、`HybridRetinaVisualRouter`、`MtpProposalSource` | `tp_extension_check` 编译与契约测试通过 | 接口冻结，支持 M6+ 即插即用 |
| **D39–D40** | 3 个 OSWorld 任务 P1 全量复测 + 256K 满血长上下文延迟/显存曲线 + 最终 Nsight 逐字节性能审计报告 | 冻结 **P1 Release** Tag | **Gate 4（P1 Release）全绿通关** |

---

## 3. 性能记分牌：双榜严格分离（对齐 `baseline_results.json`）

实测基线来自 [../bench/baseline_results.json](../bench/baseline_results.json)（3 个官方通过任务共 66 步合并 P50；以下目标列均为**工程验收目标，非实测**；注意各分项 P50 不可直接机械相加）：

### 3.1 核心对比榜（合并 66 步 P50，单位 `ms`）

| 指标 | vLLM `0.35.0` (实测) | SGLang `1.0.1` (实测) | **P0 公平榜目标** *(同 5 帧重算)* | **P0 产品榜目标** *(持久 Tape + SHM)* | **P1 产品榜目标** *(+ Delta + Islands)* |
|---|---:|---:|---:|---:|---:|
| **Capture（采集+预处理）** | `214` | `222` | `214` *(同输入)* | **`~30`** *(SHM 帧环)* | **`~15`** *(流重叠)* |
| **Prefill / TTFT** | `1,995` | `2,088` | `~1,700` | **`~420`** *(5 帧→1 帧)* | **`~300`** |
| **Decode（~15–18 tok）** | `714` | `784` | **`~450`** *(Compact+Burst+Graph)* | **`~450`** | **`~250`** *(Islands+Delta)* |
| **纯 GPU 推理（Pre+Dec 估算）** | `~2,709` | `~2,872` | `~2,150` (`~1.26×`) | **`~870` (`~3.1×`)** | **`~550` (`~4.9×`)** |
| **Exec（VM 物理播放+等待）** | `313` | `310` | `313` *(不可压缩物理时间)* | `313` | `313` |
| **单步端到端（Step 预算）** | **`3,186`** | **`3,347`** | `~2,700` (`1.18×`) | **`~1,250` (`2.55×`)** | **`~900` (`3.54×`)** |
| **3 任务成功率** | **3 / 3** | 1 / 3 | **3 / 3** | **3 / 3** | **3 / 3** |

> **汇报纪律（绝不掺水）**：
> 1. **公平榜（Same-Semantics）**：强制相同 5 帧重算、相同 PNG/JPEG q78 输入、相同约束解码，纯粹隔离 C++/CUDA 引擎 + Compact Head + Suffix Burst + Graph 的真实净收益。
> 2. **产品榜（Stateful Persistent Tape）**：稳态每步只送 1 帧（`4,400 → 880` visual tokens，减少 80% 视觉工作量）+ 无 PNG SHM 帧环。因持久 Tape 改变了上下文语义（5 帧滑窗 → 连续轨迹），**必须单列报告**，且同步汇报逐任务 P50/P95、总墙钟时间、总步数与 `score=1.0` 成功率。

### 3.2 三个 Baseline 任务的基准锚点（vLLM `0.35.0` 实测）

| 任务 ID | 任务描述 | 步数 | 总墙钟 | `cap / pre / dec / exec / step` P50 (ms) |
|---|---|---:|---:|---|
| `os/f9be0997-4b7c-45c5-b05c-4612b44a6118` | 开启系统免打扰模式 | 13 | `44.68 s` | `573 / 1992 / 708 / 315 / 3566` |
| `chrome/93eabf48-6a27-4cb6-b963-7d5fe1e0d3a9` | 关闭 Chrome 暗色模式 | 18 | `56.30 s` | `238 / 1996 / 675 / 309 / 3207` |
| `chrome/12086550-11c0-466b-b367-1d9e75b3910e` | 导航至 Chrome 密码管理页 | 35 | `111.29 s` | `248 / 1995 / 731 / 310 / 3260` |

---

## 4. 风险前置与 3 天止损开关（Kill Switch）

> **最大工期风险**：不是 CUDA Graph，而是 **GDN Chunkwise Scan 数值对齐** 与 **27 层 ViT + Merger 对齐**。

| 里程碑 | 若卡住超过 **3 天**，立即触发的降级动作 | 不可妥协的底线 |
|---|---|---|
| **M0** | 砍掉 CLI 美化与多余可视化，只保参数化 `MemoryPlan` 求解与 `*.tpfixture` | Gate 0 (`O0`) 与多 Profile 求解必须 100% 通过 |
| **M1** | 砍掉所有 Tier 2 Arch Plugin（`sm_90a/100a/120a`），全量走 Tier 1 通用基线；GDN 先用 Sequential 定位 Scan 误差 | O1–O2 数值门限不可放宽 |
| **M2** | 砍掉所有跨算子融合，保留逐层参考路径打通 32 层 | 256K 64-bit 边界测试与显存峰值必过 |
| **M3** | 砍掉 DMA-BUF 零拷贝探测，只保 SHM `FrameRing`；ViT 走非融合标准算子 | `ExecutionReceipt` 不重发不变量与首个 PASS 必过 |
| **M4** | 砍掉 3 流复杂重叠，保留静态分桶 CUDA Graph + 双 Bank Shadow + 单链 Suffix Burst | **3/3 OSWorld PASS + `SEAL` 后 0 分配**；未过则发 `P0-RC` |
| **M5** | 若 Island 融合负优化则回退非融合内核，保 **`Transactional GDN Delta Journal`** 完整三方案消融报告 | 必须有可复现 Nsight 证据解释每一处加速或回退 |

**单人并行加速技巧**：白天写 C++/CUDA 代码与单测，夜间自动跑 GPU 差分回归（O0–O6）、10,000 步压测回放与 OSWorld 闭环基准；D29–D30 和 D39–D40 专门留作缓冲与验收日。

---

## 5. M6+ 演进路线（Post-P1，约 6 天验证三大模型协同接口）

在 M5 已冻结 ABI 绑定的前提下，各用 ~2 天完成最小闭环消融，**零改动 `cortex` 核心代码**：

1. **`DecisionProbeHead`（Dual-Layer Decision API，~2 天）**：
   - 基于录制轨迹的真实 Hidden State 离线回放，测量 `target_absent / task_done / need_annotate` 的校准误差（ECE / Brier）与 **0 新增 decode token** 的延迟开销。
2. **`HybridRetinaVisualRouter`（`recurrent_router.pt`，~2 天）**：
   - 导入本地 `v62_hybrid_retina` 权重，将 256-dim GRU 状态纳入 `Frontier` 事务回滚；同台对比 `K = 880 / 200 / 64` 在 3 个 OSWorld 任务上的延迟与成功率（验证 `Dense Sensing, Sparse Thinking` 的必要性）。
3. **`MtpProposalSource`（`model-mtp-preserved.safetensors`，~2 天）**：
   - 加载本地 15 个 BF16 MTP Tensor，替换 Suffix/头部的静态提议源，实测高熵 `dx dy` 头的接受率与端到端净延迟变化，验证提交与回滚完全复用同一套 `Transaction`。

---

## 6. Day 1 立即执行指令

从明天（D1）起，严格按 [ARCHITECTURE.md §12](ARCHITECTURE.md) 首批 12 个启动文件开干：
```text
CMakeLists.txt                   CMakePresets.json
core/abi/scalar.hpp              core/abi/device_spec.hpp
core/abi/tensor.hpp              core/abi/model.hpp
core/abi/memory.hpp              core/host/device_probe.hpp
forge/inspect/model_catalog.py   forge/pack/nvfp4.py
oracle/fixture/schema.py         tests/abi_layout.cpp
```
并在 **D6–D7** 立刻打出第一个可进简历的实测战果：**`CompactLexiconHead`（4 MiB）vs 全量 `lm_head`（1,940 MiB）真实 Hidden State CUDA Event 对比基准**。
