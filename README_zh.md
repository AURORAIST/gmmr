# 面向有状态 LLM 会话的记忆管理器

**固定显存预算下，长会话服务的容量弹性。**

本仓库包含我们构建在 SGLang 服务引擎与存储之间的**会话记忆管理层**：它决定会话状态放在哪里、何时写回、如何恢复，以及无法恢复时对客户端承诺什么。它把显存从“上下文长度的约束”变成“常驻会话数的约束”。

记忆表示本身（有界的潜在会话状态，外加可选的 native KV）继承自 MemT-1.0。本项目不重新定义、也不重新训练记忆模型，而是让这份状态变得**可调度、可持久、可安全共享**。见[归属](#归属)。

## 要解决的问题

服务系统管理的是请求，应用管理的是对话，中间这层是空的，于是出现三个错配：

- **单位错配**：前缀缓存和 KV 缓存假设状态不可变、可丢弃、按 token 寻址；会话状态可变、有归属，丢失它是正确性失败，不是慢路径。
- **成本错配**：native KV 随上下文线性增长，换出、迁移与恢复的成本恰好在容量压力最大时最高。
- **层次空缺**：应用侧记忆框架没有容量、SLO、持久性契约；服务引擎又没有“会话”这个资源概念，交接无人负责。

## 本项目的贡献

1. **放置抽象**：为所有状态表示提供统一决策面——常驻、精确恢复、外置、重算。存储后端、模型族、状态种类都位于其下，换实现不换策略。
2. **带负结果的保留策略**：为被换出的会话保留 KV 并不总是划算。把写回成本、恢复成本与返回概率一起计价后，长上下文会话在容量压力下应只保留有界记忆态；翻转点由实测成本导出，而不是固定 token 阈值。
3. **恢复协议**：状态决策只发生在已提交边界；续写携带前缀一致性摘要校验，恢复后的会话只收到它错过的 token；状态无法兑现时显式告知客户端，降级绝不静默，且跨进程重启仍然有效。
4. **O(1) 写回底座**：小的记忆态一次拷贝、异步落盘，O(上下文) 的 KV 写不进入应答路径；读路径本地优先、共享副本回退并回填，保留数量有界。
5. **生命周期与准入**：请求自带会话身份，注册、完成判定与换出候选选择不需要额外控制往返；容量压力转化为准入与放置决策，而不是延迟悬崖。

## 设计一览

| 模块 | 回答的问题 | 契约 |
| --- | --- | --- |
| 放置 | 这个会话的状态此刻应以什么形态存在？ | 四条路径，一个成本接口 |
| 保留 | 被换出的会话值不值得保留 KV？ | 代价感知、按会话、边界安全 |
| 恢复 | 换出或重启后，如何保证语义等价？ | 提交边界、摘要校验的增量、显式降级 |
| 写回 | 持久化如何不进入关键路径？ | O(1) 快照、异步写、本地优先读 |
| 生命周期 | 会话何时存在、结束、可被换出？ | 身份在请求里、惰性注册、代价感知的候选 |

两个控制面模块（放置、保留）共享同一策略面；两个数据面模块（恢复、写回）保证移动状态既不改变答案、也不阻塞答案。完整设计说明见 [inference/docs/DESIGN_zh.md](inference/docs/DESIGN_zh.md)。

## 仓库结构

```
inference/memt_sglang/        管理器、启动器、客户端、模型适配
inference/patches/            三个 SGLang 源码补丁及施加工具
inference/tools/experiments/  E1-E8、容量压力实验、契约验证器
inference/tests/              单元与协议测试
inference/docs/               设计、定位、约束、运行手册、基线
gmmr/                         可选的本地镜像快照后端
```

管理层在 SGLang 之外。只有三项能力需要改框架内部（Flash 记忆解码图、stable top-k、严格数值），因此以独立补丁的形式、针对固定的 SGLang 0.5.16 基线施加；导入时不做任何 monkey-patch。

## 快速开始

环境要求：Linux、NVIDIA CUDA、Python 3.11 及以上；需要补丁能力时准备一份 SGLang 源码；一张能装下所选 checkpoint 的 GPU。0.5B 适配壳在单张 24GB 卡上即可运行。

```bash
git clone -b memt-main https://github.com/AURORAIST/gmmr.git
cd gmmr
python -m venv .venv && . .venv/bin/activate
pip install -e 'inference[server]'

# 可选：检查或施加三个 SGLang 补丁
python inference/tools/apply_sglang_patch.py /path/to/sglang
python inference/tools/apply_sglang_patch.py /path/to/sglang --apply

export MEMT_MODEL_ROOT=/models
python -m memt_sglang.launch \
  --model-path "$MEMT_MODEL_ROOT/MemT-Qwen2-0.5B-Initial" \
  --port 30000
```

HTTP 协议、客户端用法与完整参数见 [inference/README_zh.md](inference/README_zh.md)。一条命令验证快照、增量续写、重启恢复与显式降级：

```bash
cd inference
python -m tools.experiments.verify --model "$MEMT_MODEL_ROOT/MemT-Qwen2-0.5B-Initial"
```

模型权重不随仓库分发。checkpoint 格式与适配壳组装方式见 [inference/docs/ADAPTED_CHECKPOINTS.md](inference/docs/ADAPTED_CHECKPOINTS.md)。

## 单张 32GB 显卡上的证据

以下数据来自一张与其他任务共享的消费级显卡，应作为同一测量窗口内的相对比较，而不是绝对性能。

**真实 trace 服务，16 会话 x 6 轮，每轮强制换出，32K 窗口**（SGLang 0.5.16；LMCache 0.4.7）：

| 臂 | p50 | p95 | 最大 | 缓存命中 token |
| --- | --- | --- | --- | --- |
| memory-only（本工作） | 38.2 ms | 135.8 ms | 192.6 ms | 0 |
| memory + KV | 60.4 ms | 178.5 ms | 6308.2 ms | 894,125 |
| HiCache | 55.5 ms | 259.9 ms | 296.9 ms | 894,205 |
| LMCache | 58.4 ms | 200.4 ms | 283.1 ms | 894,205 |

memory-only 只发送新增 token，因此没有可命中的缓存；基线每轮重放历史，所以有命中量。优势在尾延迟和每会话状态大小，而不在中位数。

**容量压力，24K 上下文，16 会话，2 个常驻槽位**：稳态 p50 85-90 ms，p95 115-149 ms，3.7-4.1 turns/s，被换出的会话全部从有界状态恢复。

**已知边界**：把 32 个并发会话钉在 2 个常驻槽位时，无状态批量预填充基线的 goodput 可以更高（24K 约为我们的 1.5 倍，8K 约 1.9 倍）。因此主张被精确限定为：固定显存下的容量弹性延迟与 SLO，而不是任意超订下的吞吐。

**本机无法测量的部分**：记忆质量。随仓库提供的适配壳使用未训练的记忆块，其 memory-only 臂在四选一回忆探测上退化为随机（0.25，KV 与全量重放为 1.00），这是失败模式检查，不是质量结论。官方最小模型为 36B BF16（约 72GB），32GB 无法装载。质量分层与 7B 规模的容量扫描属于服务器阶段工作。

## 状态与边界

- 协议与机制已在本地通过：96 项单元测试，外加覆盖重启恢复、显式降级、非惰性 prepare 回退的端到端验证器。
- 不包含权重；不重新训练记忆模型；不支持量化，且量化被视为硬约束而非配置项。
- 待完成：官方权重质量评测、7B 及以上的容量扫描、多卡 TP、多 seed 复测、规模化 Mooncake/LMCache 基线。
- 目标是系统类会议。不声称改进记忆模型、不替代前缀缓存，也不声称在原始吞吐上击败无状态批处理。

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [设计概览](inference/docs/DESIGN_zh.md) | 模块、动机、契约、不变量 |
| [定位](inference/docs/POSITIONING.md) | 主张、证伪条件、投稿匹配 |
| [论文叙事](inference/docs/PAPER_STORY.md) | 故事线与证据计划 |
| [成本模型](inference/docs/COST_MODEL.md) | 保留策略测量与预测什么 |
| [集成约束](inference/docs/INTEGRATION_CONSTRAINTS.md) | 支持的部署与硬限制 |
| [运行手册](inference/docs/RUNBOOK.md) | 硬件选择、权重预算、操作流程 |
| [基线](inference/docs/BASELINES.md) | 真实 trace、HiCache、LMCache、Mooncake |
| [记忆保留](inference/MEMORY_RETENTION.md) | 保留策略与完整实验矩阵 |
| [推理包](inference/README_zh.md) | HTTP 契约、客户端、参数、checkpoint 格式 |

## 归属

有界记忆表示、MemT-1.0 模型族与全部训练权重均来自 MemTensor，见 *MemT-1.0: Towards Memory-Native Evolution*（[arXiv:2610.26825](https://arxiv.org/abs/2610.26825)）。记忆质量方面的结论属于原工作。本仓库的贡献是服务侧的管理层：放置、保留、恢复契约、写回与生命周期，以及评估它们的实验体系。

E8 基线使用公开的 coding-agent trace（TraceLab，CC BY 4.0），运行时下载，不在仓库中再分发。LMCache 与 Mooncake 遵循各自许可证。

## 许可证

仓库软件采用 [PolyForm Noncommercial License 1.0.0](LICENSE)；论文材料采用 [CC BY-NC-SA 4.0](LICENSE-PAPER)。随附第三方组件保留各自许可证，见 [inference/README_zh.md](inference/README_zh.md) 的组件表。模型权重、数据集与基准资产不在上述许可证覆盖范围内，遵循各自的条款。

## 引用

使用记忆模型或其权重时，请引用原工作：

```bibtex
@article{memt2026,
  title   = {MemT-1.0: Towards Memory-Native Evolution},
  author  = {MemTensor},
  journal = {arXiv preprint arXiv:2610.26825},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.26825}
}
```

引用管理层时，请引用本仓库；技术报告在准备中。
