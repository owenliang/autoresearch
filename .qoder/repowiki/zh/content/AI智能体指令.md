# AI智能体指令

<cite>
**本文引用的文件**
- [program.md](file://program.md)
- [README.md](file://README.md)
- [prepare.py](file://prepare.py)
- [train.py](file://train.py)
- [pyproject.toml](file://pyproject.toml)
- [arch.md](file://arch.md)
- [analysis.ipynb](file://analysis.ipynb)
</cite>

## 目录
1. [简介](#简介)
2. [项目结构](#项目结构)
3. [核心组件](#核心组件)
4. [架构总览](#架构总览)
5. [详细组件分析](#详细组件分析)
6. [依赖关系分析](#依赖关系分析)
7. [性能考量](#性能考量)
8. [故障排查指南](#故障排查指南)
9. [结论](#结论)
10. [附录](#附录)

## 简介
本项目是一个“AI智能体指令系统”，旨在通过一套明确的规则与约束，引导AI智能体在固定时间内进行自动化实验，以寻找最优的模型配置与训练策略。核心思想是：
- 人类编写“工作手册”（program.md），定义实验规则、目标与约束；
- AI智能体读取该手册，仅修改train.py中的训练脚本，执行5分钟固定预算的训练；
- 使用统一的评估指标（val_bpb）衡量结果，自动保留有效改进，回退无效尝试；
- 通过持续的实验循环，实现“人机协作”的自主研究。

本文件将围绕program.md的作用与编写规范展开，详细说明如何为AI智能体提供指导与约束；解释实验规则、实验循环流程与结果判断标准；给出不同类型实验的指令模板、最佳实践与常见陷阱；并讨论如何在自由探索与约束限制之间取得平衡，如何设计有效的实验目标与评估标准，以及人机协作的有效模式与沟通技巧。

## 项目结构
该项目采用极简结构，聚焦于三个核心文件：
- program.md：人类编写的“工作手册”，定义实验规则、目标与约束；
- train.py：AI智能体唯一可修改的训练脚本；
- prepare.py：基础设施脚本，负责数据准备、分词器训练与评估（固定不变）。

```mermaid
graph TB
Human["人类<br/>编写 program.md"] --> Agent["AI智能体<br/>读取 program.md"]
Agent --> TrainPy["train.py<br/>修改与运行"]
TrainPy --> PreparePy["prepare.py<br/>数据/分词器/评估"]
PreparePy --> Metrics["val_bpb<br/>评估指标"]
TrainPy --> Metrics
Metrics --> Results["results.tsv<br/>记录结果"]
Results --> Agent
```

图表来源
- [program.md:1-115](file://program.md#L1-L115)
- [train.py:1-631](file://train.py#L1-L631)
- [prepare.py:1-390](file://prepare.py#L1-L390)

章节来源
- [README.md:11-18](file://README.md#L11-L18)
- [program.md:7-17](file://program.md#L7-L17)

## 核心组件
- program.md（工作手册）
  - 定义实验的启动步骤、可做与不可做的边界、目标（最小化val_bpb）、输出格式与记录方式、实验循环流程、超时与崩溃处理策略。
  - 关键约束：只能修改train.py；不可安装新依赖；不可更改评估逻辑；固定5分钟训练预算；VRAM软约束；简洁性准则。
- train.py（训练脚本）
  - 包含完整的GPT模型、优化器（Muon + AdamW）、训练循环与日志输出；AI智能体在此文件中进行所有改动。
- prepare.py（基础设施）
  - 固定常量（如MAX_SEQ_LEN、TIME_BUDGET、EVAL_TOKENS）、数据下载与分词器训练、数据加载器与评估函数（evaluate_bpb）。
- pyproject.toml（依赖管理）
  - 指定项目依赖与索引源，确保AI智能体在受限环境中使用现有工具链。
- analysis.ipynb（实验分析）
  - 提供results.tsv的可视化与统计分析，帮助人类观察实验进展与改进轨迹。

章节来源
- [program.md:25-37](file://program.md#L25-L37)
- [train.py:429-452](file://train.py#L429-L452)
- [prepare.py:27-46](file://prepare.py#L27-L46)
- [pyproject.toml:1-28](file://pyproject.toml#L1-L28)
- [analysis.ipynb:24-32](file://analysis.ipynb#L24-L32)

## 架构总览
AI智能体指令系统遵循“人类设定规则 + AI执行实验 + 统一评估反馈”的闭环。人类通过program.md定义约束与目标，AI在train.py中进行探索，prepare.py提供稳定的评估基准，最终以val_bpb作为统一指标驱动决策。

```mermaid
sequenceDiagram
participant Human as "人类"
participant Program as "program.md"
participant Agent as "AI智能体"
participant Train as "train.py"
participant Prep as "prepare.py"
participant Eval as "evaluate_bpb"
participant TSV as "results.tsv"
Human->>Program : 编写/更新工作手册
Agent->>Program : 读取规则与约束
Agent->>Train : 修改训练脚本
Agent->>Train : 运行训练固定5分钟
Train->>Prep : 获取数据/分词器/评估
Train->>Eval : 计算val_bpb
Eval-->>Train : 返回评估结果
Train-->>Agent : 打印摘要val_bpb等
Agent->>TSV : 记录结果commit/val_bpb/memory/status/description
Agent->>Program : 判断是否保留/回退/跳过
Agent-->>Agent : 继续下一轮实验
```

图表来源
- [program.md:90-115](file://program.md#L90-L115)
- [train.py:535-631](file://train.py#L535-L631)
- [prepare.py:343-366](file://prepare.py#L343-L366)

## 详细组件分析

### program.md 的作用与编写规范
- 作用
  - 为AI智能体提供“工作手册”，明确实验目标、约束边界、操作流程与结果记录方式。
  - 作为人类与AI之间的契约：规定AI可做与不可做的范围，避免越界修改。
- 编写规范
  - 明确启动步骤：分支命名、数据准备、初始化记录表、确认环境。
  - 清晰界定权限：只能修改train.py；不可安装新依赖；不可更改评估逻辑。
  - 设定目标与约束：最小化val_bpb；固定5分钟训练预算；VRAM软约束；简洁性准则。
  - 规范输出与记录：输出格式、results.tsv列定义、状态分类（keep/discard/crash）。
  - 描述实验循环：Git状态检查、提交、运行、读取结果、记录、比较val_bpb、前进或回退。
  - 超时与崩溃处理：超时（>10分钟）按失败处理；崩溃时定位堆栈并判断修复难度。
  - 自主性原则：一旦开始，不询问人类是否继续，直至手动停止。

章节来源
- [program.md:7-17](file://program.md#L7-L17)
- [program.md:25-37](file://program.md#L25-L37)
- [program.md:41-89](file://program.md#L41-L89)
- [program.md:90-115](file://program.md#L90-L115)

### 实验规则与实验循环
- 实验规则
  - 单GPU、固定5分钟预算（墙钟时间，不含启动/编译）。
  - 评估指标：val_bpb（越低越好，与词表大小无关）。
  - 可修改范围：仅train.py；不可安装新依赖；不可更改评估逻辑。
  - VRAM软约束：在有意义提升的前提下允许适度增加，但不应大幅膨胀。
  - 简洁性准则：同等收益下，优先选择更简单的方案；删除复杂度高的改进优于引入新的复杂度。
- 实验循环
  - 步骤：检查Git状态 → 在train.py中提出实验想法并直接修改 → 提交 → 运行训练并重定向输出 → 读取val_bpb与峰值显存 → 若为空则判定崩溃并查看堆栈 → 记录到TSV → 比较val_bpb决定前进或回退 → 超时（>10分钟）按失败处理 → 崩溃（OOM/错误）按状态记录并跳过。
  - 自主性：一旦开始，不询问人类，持续运行直到手动停止。

章节来源
- [program.md:21-40](file://program.md#L21-L40)
- [program.md:90-115](file://program.md#L90-L115)

### 结果判断标准与记录格式
- 输出格式：训练结束后打印摘要，包含val_bpb、训练耗时、总耗时、峰值显存、MFU、总token数、步数、参数量、深度等。
- 记录格式：results.tsv（制表符分隔）包含五列：commit、val_bpb、memory_gb、status、description。
- 判定标准：
  - val_bpb降低：保留（keep）；
  - val_bpb持平或升高：丢弃（discard），并回退到上一次保留的提交；
  - 崩溃：记录（crash），并根据堆栈判断是否值得修复。

章节来源
- [program.md:41-89](file://program.md#L41-L89)
- [train.py:615-631](file://train.py#L615-L631)

### 指令模板与最佳实践
- 指令模板
  - 启动模板：Agree on a run tag → Create the branch → Read in-scope files → Verify data exists → Initialize results.tsv → Confirm and go。
  - 实验模板：Look at git state → Tune train.py with an experimental idea → Commit → Run the experiment → Read results → If empty, grep for val_bpb and peak_vram_mb → If crash, tail run.log and attempt fix → Record results → Compare val_bpb → Advance or reset → Repeat。
- 最佳实践
  - 保持简洁性：优先简单改动；删除复杂度高的改进优于引入新的复杂度。
  - 固定预算思维：在5分钟内最大化收益，避免过度调参导致不稳定。
  - VRAM控制：在有意义提升的前提下适度增加显存占用，避免大幅膨胀。
  - 记录与追踪：每次实验都记录描述，便于后续分析与复现。
  - 自主运行：一旦开始，不频繁打断，充分利用夜间或无人值守时段进行大量实验。

章节来源
- [program.md:7-17](file://program.md#L7-L17)
- [program.md:90-115](file://program.md#L90-L115)
- [arch.md:162-172](file://arch.md#L162-L172)

### 常见陷阱
- 忽视VRAM软约束：盲目增大模型或batch size导致OOM，反而得不偿失。
- 过度复杂化：引入过多新模块或修改评估逻辑，违反“不可更改评估”的约束。
- 不记录或记录不规范：未按TSV格式记录，导致后续分析困难。
- 超时与崩溃处理不当：超过10分钟未终止或崩溃后不分析堆栈，浪费实验机会。
- 依赖管理：试图安装新包，破坏环境一致性。

章节来源
- [program.md:28-37](file://program.md#L28-L37)
- [program.md:108-111](file://program.md#L108-L111)

### 平衡自由探索与约束限制
- 自由探索
  - 在train.py中尝试不同的模型规模、学习率、batch size、注意力窗口模式、优化器参数等。
  - 小步快跑：每次只改一个变量，便于快速验证与回退。
- 约束限制
  - 严格遵守“只能改train.py、不可安装新依赖、不可更改评估逻辑”的边界。
  - 固定5分钟预算，避免陷入长时间调试。
  - VRAM软约束与简洁性准则，防止过度工程化。
- 平衡策略
  - 以val_bpb为单一目标，统一比较不同改动的优劣。
  - 通过results.tsv与analysis.ipynb可视化追踪改进轨迹，及时调整方向。

章节来源
- [program.md:25-37](file://program.md#L25-L37)
- [train.py:429-452](file://train.py#L429-L452)
- [analysis.ipynb:75-145](file://analysis.ipynb#L75-L145)

### 实验目标与评估标准设计
- 目标：最小化val_bpb，越低越好。
- 评估：使用prepare.py中的evaluate_bpb，确保跨配置公平比较。
- 指标解读：val_bpb越低，表示模型对文本的预测越准确，压缩效率越高。
- 辅助指标：MFU、峰值显存、总token数、步数、参数量等，用于分析资源利用与收敛行为。

章节来源
- [prepare.py:343-366](file://prepare.py#L343-L366)
- [train.py:615-631](file://train.py#L615-L631)

### 人机协作的有效模式与沟通技巧
- 沟通模式
  - 人类提供清晰、可执行的“工作手册”（program.md），明确边界与目标；
  - AI智能体在受控范围内自主探索，定期汇报结果；
  - 人类通过analysis.ipynb观察趋势，必要时调整规则或提供新思路。
- 沟通技巧
  - 使用简洁、明确的语言描述实验目标与约束；
  - 为AI提供可操作的模板与示例，减少歧义；
  - 在AI自主运行期间尽量减少干预，避免打断其节奏；
  - 通过可视化图表与统计数据，帮助人类快速理解实验进展。

章节来源
- [program.md:44-48](file://program.md#L44-L48)
- [analysis.ipynb:75-145](file://analysis.ipynb#L75-L145)

## 依赖关系分析
- 依赖来源
  - pyproject.toml声明了项目依赖与索引源，确保AI智能体在受限环境中使用现有工具链（如torch、rustbpe、tiktoken等）。
- 组件耦合
  - train.py依赖prepare.py提供的常量、数据加载器与评估函数；
  - program.md为AI智能体提供规则与约束，间接影响train.py的修改方向；
  - analysis.ipynb依赖results.tsv进行可视化与统计分析。

```mermaid
graph TB
PyProj["pyproject.toml"] --> Torch["torch"]
PyProj --> RustBPE["rustbpe"]
PyProj --> TikToken["tiktoken"]
PyProj --> Others["其他依赖"]
TrainPy["train.py"] --> PreparePy["prepare.py"]
TrainPy --> Torch
PreparePy --> Torch
PreparePy --> RustBPE
PreparePy --> TikToken
Analysis["analysis.ipynb"] --> Results["results.tsv"]
```

图表来源
- [pyproject.toml:1-28](file://pyproject.toml#L1-L28)
- [train.py:26](file://train.py#L26)
- [prepare.py:24-26](file://prepare.py#L24-L26)

章节来源
- [pyproject.toml:1-28](file://pyproject.toml#L1-L28)
- [train.py:26](file://train.py#L26)
- [prepare.py:24-26](file://prepare.py#L24-L26)

## 性能考量
- 固定时间预算（5分钟）确保实验可比性，同时限制了模型规模与batch size的上限。
- VRAM软约束避免过度消耗显存，需在有意义提升的前提下适度放宽。
- MFU与峰值显存可用于评估资源利用效率，辅助判断是否需要调整模型或batch配置。
- 通过analysis.ipynb的可视化，观察val_bpb随实验次数的变化趋势，识别改进前沿。

章节来源
- [program.md:35-37](file://program.md#L35-L37)
- [train.py:615-631](file://train.py#L615-L631)
- [analysis.ipynb:75-145](file://analysis.ipynb#L75-L145)

## 故障排查指南
- 崩溃（OOM/报错）
  - 使用grep提取val_bpb与峰值显存，若为空则判定崩溃；
  - 查看run.log末尾的堆栈信息，判断是OOM还是代码错误；
  - 若为易修复问题（拼写错误、缺失导入等），修复后重试；若想法本身有问题，记录crash并跳过。
- 超时
  - 若单次实验超过10分钟，视为失败（discard并回退）。
- 记录异常
  - 确保results.tsv使用制表符分隔，避免逗号导致解析错误；
  - 记录status字段为keep/discard/crash之一，description简洁明了。

章节来源
- [program.md:108-111](file://program.md#L108-L111)
- [program.md:64-89](file://program.md#L64-L89)

## 结论
program.md是AI智能体指令系统的核心“工作手册”，它将人类的意图转化为可执行的规则与约束，使AI能够在固定时间内进行高效、可控的实验探索。通过统一的评估指标（val_bpb）、严格的边界控制与持续的实验循环，系统实现了“人机协作”的自主研究模式。遵循简洁性准则、VRAM软约束与固定预算思维，结合可视化分析与记录追踪，可以最大化实验收益并降低风险。

## 附录
- 术语
  - val_bpb：验证集上的每字节比特数，越低越好；
  - MFU：模型浮点运算利用率；
  - TSV：制表符分隔的表格文件，用于记录实验结果。
- 参考文件
  - program.md：实验规则与流程；
  - train.py：AI可修改的训练脚本；
  - prepare.py：基础设施与评估；
  - pyproject.toml：依赖管理；
  - analysis.ipynb：实验分析与可视化。