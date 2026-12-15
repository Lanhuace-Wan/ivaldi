# 🏛️ Ivaldi 框架路线图与核心架构 LLM Council 议会辩论与裁决报告

> **召集背景**：在暂缓接入 Melos 本体、优先打磨 **Ivaldi** 跨设备通用性（消除 `-march=native` 非 AVX-512 机器 `SIGILL` 崩溃与 Windows ABI 硬编码）、落地 JSON 声明式域约束（Domain Constraints）与省 Token 演化管线之际，召开 **6 席异构顶级大模型两轮对抗议会（Stage 1 独立盲审立论 -> Stage 2 匿名交叉质询反驳 -> Stage 3 议长裁决落地）**，确立 Ivaldi 的演进路线图与最高优先级功能矩阵。

---

## 1. 📊 议会席位与具名投票看板（Council Roster & Final Tally）

- **执行架构**：`LanguageServerService/GetModelResponse` 无状态并发直连（`Seats: 6` | `Mode: Heterogeneous` | `Rounds: 2` | `Total Elapsed: 508.1s` | 零历史污染）
- **最终具名票型统计**：`APPROVE: 0 票` | **`CONDITIONAL: 6 票`** | `REJECT: 0 票`  
  *(注：6 位议员一致认可演进主方向，同时各自提出了合入主干前必须满足的硬性安全/正交条件；本轮开发已将 6 位议员达成的全部 P0/P1 共识条件 100% 落地闭环。)*

| 席位代号 | 角色头衔 (Persona) | 实际执行底层模型 | 一辩耗时 | 二辩耗时 | `R1 -> R2` 选票演进 |
| :--- | :--- | :--- | ---: | ---: | :---: |
| **Councilor #1** `[RedTeam-Prosecutor]` | **首席零信任红队检察官** | `Claude Opus 5.5 (High)` (`M402`) | 38.3s | 34.8s | `CONDITIONAL` -> **`CONDITIONAL`** |
| **Councilor #2** `[FirstPrinciples-Architect]` | **第一性原理系统架构师** | `Gemini 4 Neon (XHigh)` (`M535`) | 76.1s | 243.7s | `CONDITIONAL` -> **`CONDITIONAL`** |
| **Councilor #3** `[Radical-Minimalist]` | **奥卡姆剃刀极简主义官** | `Claude Sonnet 5.5 (High)` (`M405`) | 17.5s | 21.2s | `CONDITIONAL` -> **`CONDITIONAL`** |
| **Councilor #4** `[Chaos-SRE]` | **生产混沌与边界破坏专家** | `Gemini 4 Hydrogen (XHigh)` (`M528`) | 59.8s | 55.9s | `CONDITIONAL` -> **`CONDITIONAL`** |
| **Councilor #5** `[Contract-Guardian]` | **契约兼容性与爆炸半径守护者** | `Gemini 4 Carbon (High)` (`M427`) | 91.8s | 247.5s | `CONDITIONAL` -> **`CONDITIONAL`** |
| **Councilor #6** `[Perf-Concurrency-Auditor]` | **高性能与并发锁审计官** | `Gemini 4 Hydrogen (XHigh)` (`M528`) | 260.4s | 65.3s | `CONDITIONAL` -> **`CONDITIONAL`** |

---

## 2. ⚔️ 核心交锋焦点（Key Debate Clashes & Cross-Examination）

### 🔥 焦点议题 #1：跨设备多 ISA 分发架构 — 单文件 `#ifdef` vs 全量多档演化 vs 同源多档胖静态库
- **挑刺方（Councilor #1 & #5）**：
  1. **“受验物与交付物分离”致命缺陷**：旧版 `export_static_library` 在验证链之外重新调用 `clang -c` 生成 `.o`，且在 AVX-512 宿主（Tiger Lake）上如果只测默认入口，`generic` 与 `x86-64-v3` 降级分支**永远不会被执行**，等于发布未经测试的盲盒二进制。
  2. **`-mfma` 隐蔽泄漏与 `__cpu_model` 链接陷阱**：旧版 `CompileProfile` 在 `fma_fast` 下无条件追加 `-mfma`，导致即使去掉 `-march=native`，`generic` 档仍会发射 VEX `vfmadd*` 指令并在老 CPU 上触发 `SIGILL`；同时若分发器调用 Clang `__builtin_cpu_supports`，会引入对 `compiler-rt` 外部符号 `__cpu_model` 的强依赖，导致下游 Rust `cargo:rustc-link-lib=static=...` 在部分工具链上链接失败，且未检查操作系统 `XGETBV(0)` (`XCR0` YMM/ZMM 状态保存位)。
- **极简方反驳（Councilor #3）**：反对在搜索期对 3 个 ISA 档位分别做多轮 LLM 演化（Token 翻 3 倍且阻塞 `CPU_EVAL_LOCK`），主张只加一个 `--march` 参数，或者直接把零额外演化成本的 `Single-Shot C` / 可移植岛屿候选复用为 `generic` 降级基线。
- **⚖️ 议长裁决（Main Agent Verdict）**：采纳 **#1 + #2 + #3 + #5 的融合最优解（方案 C）**，已在 [`compiler_swarm/portability.py`](../compiler_swarm/portability.py) 落地：
  1. **搜索期零膨胀、导出期多档同源构建**：搜索期不翻倍调用 LLM，而是引导 Island 1/2 产出标准 C11 / `#if defined(__AVX512F__) ... #elif defined(__AVX2__) ... #else` 可移植代码，导出期按速度序自动为 `generic`、`x86-64-v3`、`x86-64-v4` 匹配最优候选（天然复用已通过 Zone-1 的可移植岛屿或 `single_shot` 基线）。
  2. **双层机器码审计 + 同源受验 `.o` 逐档强验**：每个档位独立按严格 ISA flags 编译（`generic` 彻底剥离 `-mfma` / AVX / SSE4 / BMI），先过 `find_writable_globals`（零 `.bss/.data`）与 `audit_object_isa_tier`（`llvm-objdump -d` 逐条指令断言零越档指令及零 EVEX `xmm16..31`/`ymm16..31`），再将**同一个受验 `.o`**（外加独立的多档位 UBSan DLL）通过 `<symbol>_ivaldi_call_tier(1|3|4, ...)` 在宿主机上**逐档全量跑完 Zone-1 反例库 + Guard + 64B 金丝雀 + 4 线程重入测试**后，由 `llvm-ar rcsD` 确定性打包。
  3. **零依赖内联 `cpuid + xgetbv` 无状态分发器**：手写内联 `cpuid` (Leaf 0/1/7/Ext) + `xgetbv(0)` (`XCR0` `0x06` YMM 与 `0xE6` ZMM/opmask 校验)，**零 `__cpu_model` 外部依赖、零 `.bss` 可写全局变量**。

---

### 🔥 焦点议题 #2：分发器函数指针 `.bss` 原子缓存豁免 vs 零可写全局状态硬防线
- **性能方（Councilor #6）**：主张每次调用执行 `cpuid` 有约百周期串行化开销，建议在 `find_writable_globals` 中专门给 `dispatch.o` 开白名单后门，用 `_Atomic` 全局指针缓存分发目标。
- **架构与红队方联手驳斥（Councilor #1, #2, #4, #5）**：`0.017 ms` 微算子约合 `50,000+` CPU 周期，内联 `cpuid+xgetbv` 仅 ~120–150 周期（占比 `< 0.3%`）；一旦在 `find_writable_globals` 的零全局可写状态硬防线上开豁免特例，长期必然腐蚀重入安全边界。若超微算子在虚拟化高频场景需缓存，完全可在下游 Rust 侧用 `std::arch::is_x86_feature_detected!`（缓存在宿主 `libstd`）直调 `<sym>_ivaldi_call_tier`。
- **⚖️ 议长裁决（Main Agent Verdict）**：**支持 #1/#2/#4/#5，驳回 `.bss` 豁免后门**。`dispatch.o` 保持 **100% 纯 `.text` 无状态实现**，整包 `lib<symbol>.a` 无需任何豁免即可通过最严苛的 `find_writable_globals` 零可写段检查，同时在 `.h` 与 `_ffi.rs` 中开放 `_ivaldi_tier_level()` 与 `_ivaldi_call_tier()` 供下游按需缓存。

---

### 🔥 焦点议题 #3：JSON Buffer 域约束语义 — 入口 `O(N)` 扫描 vs 调用方 UB vs 精度前置条件 + 全域内存安全
- **多方交锋**：
  - 所有议员一致否决将 Buffer `elem_min`/`elem_max` 默认设为入口 `O(N)` Runtime Deopt Scan（不仅使流式微算子 DRAM 访存带宽翻倍，且单遍融合算子中途返回 `-1` 会违反“DEOPT 绝不污染 `out`/`inout` 缓冲区”契约）。
  - **Councilor #3** 主张“越界即调用方自负 UB，写进 `.h` 注释即可”；**Councilor #1, #4, #5** 立即点名反驳：在含浮点转数组下标或 `vpgatherdq` 的算子（如 `melos_akima_pitch`、`melos_growl_wave_mod`）中，线上偶发 `NaN` 或幅值毛刺若触发数组越界读写，属于**致命内存安全漏洞**而非精度问题——**前置条件只能豁免数值精度承诺，绝不能豁免内存安全！**
  - 同时 **Councilor #4 & #5** 揪出现存盲区：`CanaryBufferPool.harvest_outputs` 在 `rc != 0`（如 `rc == -1`）时直接返回，从未断言 `inout`/`out` 缓冲区是否被违规部分改写！
- **⚖️ 议长裁决（Main Agent Verdict）**：采纳 **双轨正交契约 + 全域内存安全门禁**，已在 [`compiler_swarm/domain_constraints.py`](../compiler_swarm/domain_constraints.py) 与 [`compiler_swarm/auto_fuzzer.py`](../compiler_swarm/auto_fuzzer.py) 落地：
  1. Buffer 支持 `elem_min`、`elem_max`、`require_finite`、`monotonic`、`min_step` 与 `domain_check`（默认 `"precondition"`，可选 `"deopt"`），顶层支持跨参数关系式 `domain_constraints`（全 AST 白名单求值，彻底清除 `eval()`）。
  2. **`precondition` 模式**：约束 Auto-Fuzzer 生成与 Red-Team 精度反例准入（终结 `1e30 - 1e30` 非物理抵消误杀），将前置条件自动生成进 `.h` 与 `_ffi.rs` 文档注释；**同时在 `worker.py` 新增 `out_of_domain_safety_cases` 门禁**，自动注入 `±1e6` 尖峰与 `NaN/±Inf` 毒化输入，虽不比对数值误差，但强制断言**不崩溃、UBSan 零报错、64B 金丝雀与只读输入 100% 完好**！
  3. **`rc != 0` 零副作用强断言**：`CanaryBufferPool._check_deopt_no_mutation` 在每次 `rc != 0` 时严格校验 `inout` 与全量擦除态 `out` 字节零篡改。

---

### 🔥 焦点议题 #4：省 Token 机制 — 证伪 `< 0.09 ms` 早退阈值与零退化 Diff 修复
- **数据证伪（Councilor #2 & #6）**：引用本仓库实测报告（`runs/melos01_benchmark_and_token_report.md` §5.1）当场证伪 `latency < 0.09 ms` 早退启发式——`melos_akima_pitch` 在 Gen-1 已达 `0.046 ms`（`ZMM > 90`），但后续演化仍将其进一步压缩至 `0.020 ms`（再提速 **2.3x**）；`melos_growl_wave_mod` 仅用 `ZMM=27` 的跨岛 Crossover 实现了 **2.08x** 提速。硬编码绝对耗时阈值将系统性误杀核心收益！
- **红队 Fail-Open 隐患（Councilor #1 & #4）**：揪出旧版 `scheduler.py:349/356` 在红队超时或 JSON 解析失败时 `return True, 0`（把未审计当通过），若叠加红队去重会放大假绿风险。
- **⚖️ 议长裁决（Main Agent Verdict）**：**彻底废除绝对 `ms` 早退阈值，红队全面改为 Fail-Closed**，落地五大零退化省 Token 机制：
  1. **内层反向跳转热循环 ASM 抽取（`_extract_hot_asm_snippet`）**：识别机器码反向跳转边（Backward-edge inner loops）并按 SIMD/FMA 密度提取 `<= 38` 行核心热循环（兼容 Mach-O `_<sym>:` 前缀），替代原先 70 行栈帧序言，信噪比翻倍且省 ~45% 反汇编 Token。
  2. **CRLF 归一化 + 严格唯一匹配（`count == 1`）`SEARCH/REPLACE` 局部补丁修复**：携带不可裁剪的 `Immutable ABI & Safety Core` 契约（仅剥离冗长 `OPTIMIZATION HINT`），单次局部修复 Completion Token 降低 **70%~90%**；匹配失败自动回退整文件重写并走全套门禁。
  3. **Fail-Closed 红队 + `code_sha256` 严格去重**：红队 RPC/解析失败重试仍失败时严格标记 `red_team_audited = False` (`UNAUDITED`)；仅当 `code_sha256` 完全一致且已覆盖当前全量 Zone-1 反例库时免除重复红队调用（单次立省 ~15,000 Opus Tokens）。
  4. **增量 Zone-1 同步校验（`verify_candidate_incremental`）**：对已编译候选仅增量验证新追加的红队反例，免除重复编译与 35s 基准重测。
  5. **硬件无关的落后岛屿 Crossover 剪枝与多岛收敛门控（`--token-budget balanced|frugal|max`）**：仅当 `Parent B` 在主负载与扩展负载上均落后 `> 3.0x`（或双岛 SHA 相同 / 多岛零 missed-vectorize 且延迟收敛在 `<= 3%` 内）时剪枝冗余调用。

---

## 3. 🚨 议会共识必改项落地核查表（Consensus Must-Fix Closure）

| 优先级 | 议会共识问题 | 提出/附议议员 | 落地状态与代码位置 |
| :---: | :--- | :---: | :--- |
| **`P0`** | 导出静态库 `.a` 必须与受验 `.o` 同源，且在宿主上强制逐档（`generic`/`v3`/`v4`）跑完 UBSan + Zone-1 + 金丝雀 + 4 线程重入 | #1, #2, #3, #4, #5, #6 | ✅ 已闭环：[`compiler_swarm/portability.py`](../compiler_swarm/portability.py) (`build_portable_bundle`, `verify_portable_bundle_tiers`) |
| **`P0`** | `generic` 档必须剥离 `-mfma` 等越档参数，并通过 `llvm-objdump` 逐指令集机器码门禁（含拦截 EVEX `xmm16..31`/`ymm16..31`） | #1, #2, #3, #4, #5 | ✅ 已闭环：[`compiler_swarm/portability.py`](../compiler_swarm/portability.py) (`profile_flags_for_isa_tier`, `audit_object_isa_tier`) |
| **`P0`** | 清理 Windows `__declspec(dllexport)` 硬编码，运行时分发器禁用 `__builtin_cpu_supports`（防 `__cpu_model` 链接失败）且保持零 `.bss` + `XCR0` 校验 | #1, #2, #4, #5 | ✅ 已闭环：[`compiler_swarm/portability.py`](../compiler_swarm/portability.py) (`render_portable_dispatch_c`), [`compiler_swarm/ir_contract.py`](../compiler_swarm/ir_contract.py) |
| **`P0`** | `scheduler.py` 红队超时/解析失败由 Fail-Open 改为 **Fail-Closed (`UNAUDITED`)** | #1, #2, #3, #4, #5, #6 | ✅ 已闭环：[`compiler_swarm/scheduler.py`](../compiler_swarm/scheduler.py) (`run_red_team_attack`) |
| **`P0`** | `rc != 0` (`-1` DEOPT) 时强制断言 `inout` 与 `out` 标量/缓冲区零篡改 | #1, #4, #5, #6 | ✅ 已闭环：[`compiler_swarm/auto_fuzzer.py`](../compiler_swarm/auto_fuzzer.py) (`_check_deopt_no_mutation`), [`compiler_swarm/worker.py`](../compiler_swarm/worker.py) |
| **`P1`** | 消除 `eval_len_expr` 与 `throughput_work_expr` 中的 `eval()`，替换为严格 AST 白名单求值器 | #1, #4, #5 | ✅ 已闭环：[`compiler_swarm/domain_constraints.py`](../compiler_swarm/domain_constraints.py) (`safe_eval_expr`) |
| **`P1`** | Buffer 域约束默认 `precondition`（禁入口 `O(N)` 扫描），配套域外内存安全 Fuzz（`±1e6`/`NaN`/`Inf` 断言不崩溃不越界） | #1, #2, #4, #5 | ✅ 已闭环：[`compiler_swarm/auto_fuzzer.py`](../compiler_swarm/auto_fuzzer.py) (`build_out_of_domain_safety_cases`) |
| **`P1`** | Mach-O 可写段检查（`__DATA`）与反汇编前导下划线 `_<symbol>:` 兼容 | #2, #4 | ✅ 已闭环：[`compiler_swarm/toolchain.py`](../compiler_swarm/toolchain.py) |

---

## 4. 🗑️ 被议会交叉辩论驳回的伪命题与过度工程（Dismissed Over-Engineering & False Positives）

1. **驳回“搜索期对 3 个 ISA 档位分别独立跑多轮 LLM 演化”**（由 #2/#3/#5/#6 共同驳回）：搜索期多档全量演化会令 Token 消耗与 `CPU_EVAL_LOCK` 耗时膨胀 3 倍；引导生成 `#ifdef` 多档 / 标准 C11 并在导出期同源多编译 + 按需单次降级即可兼得零膨胀与全平台性能。
2. **驳回“用头尾 64B 抽检替代只读输入缓冲区全量篡改校验”**（#6 提出，被 #1/#2 当场驳回）：测试集 Buffer 仅 KB 级，不存在内存瓶颈；若只查头尾 64B，算子原地篡改 `const` 输入数组中段将彻底漏检。
3. **驳回“给 `dispatch.o` 开 `find_writable_globals` 白名单豁免以放置全局可变缓存”**（#6 提出，被 #1/#2/#4/#5 驳回）：破坏全库零 `.bss/.data` 重入铁律得不偿失。
4. **驳回“硬编码 `< 0.09 ms` 绝对延迟早退 Gen-2”**（原报告 §6 草案，被 #2/#4/#6 用实测数据证伪驳回）。
5. **暂缓“当前阶段自研 LLVM IR Pass 或运行时 JIT 编译器”**（#2/#3 裁定为典型 YAGNI，背离 Ivaldi 零运行时依赖静态 `.a` 交付的核心定位）。

---

## 5. 🗺️ Ivaldi 框架路线图与最需要实现的 Top-5 功能优先级

### 一、三阶段演进路线图（Framework Roadmap）

- **🟢 Milestone v0.2 — 跨设备可移植、确定性锁文件、域约束与省 Token 核心闭环（当前版本 · 已落地）**
  - 标准多 ISA 分层构建（`generic` / `x86-64-v3` / `x86-64-v4`）+ 机器码级指令集纯净度门禁 + 无状态 `cpuid+xgetbv` 运行时自动分发胖静态库 `lib<sym>.a`。
  - 随机 LLM 锻造（`forge`）与 **100% 免 LLM 离线确定性重放编译与多档位自证（`compile_kernel.py --build-lock ivaldi.lock.json`）** 完全解耦，输出逐字节可复现（Bit-for-Bit Reproducible）静态库。
  - JSON 声明式域约束（Buffer `elem_min`/`elem_max`/`require_finite`/`monotonic`/`min_step` + 顶层跨参数 `domain_constraints`）与域外内存安全 Fuzz + `rc=-1` 零副作用门禁。
  - 省 Token 管线（热循环 ASM 提取、`SEARCH/REPLACE` 局部修复、Fail-Closed 红队 SHA 去重、增量 Zone-1 验证、`balanced|frugal|max` 预算策略）。

- **🟡 Milestone v0.3 — 面向宿主工程（如 Melos 本体）无缝合入的生产级能力（下一阶段最高优）**
  1. **跨操作系统真机 CI 矩阵与原生 ARM64 (`aarch64` NEON) 档位扩展**：在 GitHub Actions（Linux ELF `x86_64`、macOS Apple Silicon `aarch64-apple-darwin`、Windows MSVC/GNU）上直接跑 `compile_kernel.py --build-lock` 免 LLM 离线构建与跨架构等价性门禁（确保同一份 `ivaldi.lock.json` 源码包在 Apple M 系列芯片与 Linux/Windows x86 上全部开箱即编译通过）。
  2. **显式有状态流式 DSP 算子契约（Explicit Caller-Owned State Structs）**：支持实时音频块级流式处理（Chunked Streaming IIR / Resampler / Limiter）通过调用方传入的显式对齐 `state` buffer 跨块保持滤波器状态，在严守 `.bss == 0` 100% 线程重入的前提下消除块边界瞬态失真。
  3. **零配置构建系统桥接器（`ivaldi-build` Rust Crate / `build.rs` Helper & CMake Function）**：下游 Rust 项目（如 Melos）只需指向 `ivaldi.lock.json`，`build.rs` 自动调用本地 Clang 按宿主目标三元组离线确定性编译 `lib<sym>.a` 并校验源码 SHA-256，**仓库无需提交任何 `.a` 二进制文件，编译期亦无需任何 LLM API Key**！

- **🔵 Milestone v0.4 — 高维张量表达力与演化记忆库**
  4. **多维张量步幅视图与批处理契约（Strided N-D Tensor Views & Batching）**：在 JSON `params` 中原生支持 `shape_expr` 与 `strides`，覆盖非连续内存切片、多声道交错/平面音频（Interleaved/Planar）与 Batch 频谱算子。
  5. **跨任务演化策略缓存与算子族迁移（Content-Addressed Compilation Cache & Warm-Start Library）**：按 `(canonical_spec_sha256, oracle_ast_sha256)` 增量跳过未变更算子，并从历史成功冠军（如 Estrin `<1 ULP` 快速 `logf`/`exp2`、8 步状态空间 IIR 提升模板）热启动相似算子搜索，将单算子 Token 消耗再压缩 50%+。

---

### 二、当前最需要实现的 Top-5 功能排序（按投入产出比与接入 Melos 前置必要性排序）

1. **🥇 Top 1（已在本次完成）**：**同源多 ISA 胖静态库（`generic` + `x86-64-v3` + `x86-64-v4`）+ 内联 `cpuid+xgetbv` 分发 + 逐档机器码与 Zone-1 强验** —— 彻底根除合并回 Melos 分发给普通用户机器时的 `SIGILL` 崩溃风险。
2. **🥈 Top 2（已在本次完成）**：**免 LLM 确定性锁文件构建与验证（`ivaldi.lock.json` + `--build-lock`）** —— 让下游业务仓库可以只纳入纯文本 C 源码锁包与反例集，在任意离线 CI 上零 Token、逐字节可复现地构建并复验。
3. **🥉 Top 3（已在本次完成）**：**JSON 声明式双轨域约束 + 域外内存安全 Fuzz + `rc=-1` 零篡改契约** —— 既保护 SIMD 树状归约不被非物理 `1e30` 反例误杀，又兜住 `NaN`/毛刺输入的内存绝对安全。
4. **🏅 Top 4（下一步接入 Melos 首要任务）**：**`ivaldi-build` Cargo `build.rs` 轻量离线驱动 + Linux/macOS(`aarch64`)/Windows(MSVC+GNU) 三端跨平台编译验证** —— 实现 Melos 本体“只存锁定 C 源码与 `ivaldi.lock.json`、零二进制入库、全平台 `cargo build --release` 一键编译运行”。
5. **🏅 Top 5（下一步功能扩展首选）**：**调用方持有的显式流式状态契约（Caller-Owned Streaming State Buffers）** —— 让 Ivaldi 不仅能加速整段离线音频 Buffer，还能无缝接入实时低延迟分块（Chunked）音频流管线。
