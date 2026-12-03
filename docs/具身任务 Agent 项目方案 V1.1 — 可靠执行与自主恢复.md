# 具身任务 Agent 项目方案 V1.1 — 可靠执行与自主恢复

Dec 2, 2026 · @Celia

> 版本说明：文中“V1.0 发布”指软件的首个发布版本；方案文档本身的版本写作“方案 V1.0 / V1.1”。

## 一、项目定位与核心问题

本项目研究长时序机器人任务中 Agent 的可靠执行、失败检测与自主恢复，并用可复现的对比实验验证效果。仿真是实验环境，MCP 是接入方式，VLA 是后续扩展，三者都不是核心。

用户用一句自然语言下达多步骤任务，例如“把红色方块放到左边区域，再把蓝色方块放到右边区域”。Agent 负责拆解任务、调用技能、根据画面判断结果；失败时，按故障类型选择重试、重新观察、重新规划或终止。

### 1.1 四个核心问题

1. **视觉检查能否有效降低虚报完成率？**
2. **大模型重规划能否优于传统的规则重试？** 不预设结论，如果规则更好，也照实报告。
3. **Agent 如何在观测不完整的情况下维护任务状态？**
4. **成功率、模型成本和执行耗时之间如何权衡？**

这四个问题也是 README 的开篇，项目的每个模块和实验都要能回答其中至少一个。

### 1.2 为什么适合作为转型作品集

| 标准 | 本项目的情况 |
| --- | --- |
| 大模型单靠自己做不了 | 需要环境感知、动作执行和结果验证 |
| 能干净地开源 | 仿真平台、场景、任务都是开源的 |
| 能自动评测 | 评测器读取仿真真实状态，由程序判定成功与否 |
| 用上个人背景 | 前后端工程能力，加上做过 VLA 微调 |
| 体现工程能力 | 接口契约、状态管理、预算控制、可复现评测 |

## 二、目标、范围与验收标准

V1.0 发布时，交付一个可复现的开源仓库：核心闭环跑在物理仿真中，附带完整的对比实验报告。预计工期 10～12 周。

### 2.1 首版范围

- **任务**：多个物体在不同目标区域之间搬运的长任务。
- **技能**：Observe、Move、Pick、Place 必须实现；Open / Close Drawer 在核心闭环完成后再做；Stack 可选。
- **Fake Environment**：用于 Agent 层的开发和单元测试，结果不计入物理仿真的评测成绩。
- **瞬移技能（Teleport Skills）**：在物理仿真中直接设置物体位姿，产生真实画面但不经过抓取控制；用于开发 Verifier、生成带标注的检查数据，结果不计入主实验。
- **接入**：CLI 和 MCP Server。

### 2.2 不做什么

- 不从零训练 VLA；VLA 不阻塞 V1.0 发布。
- 不做实体机器人、仿真到现实的迁移和 ROS2 接入。
- 不加入 RAG、强化学习等与核心问题无关的模块。
- 不做 Web 界面。
- 首版不支持任务中途的断点续跑：程序异常退出时重置该回合，并标记为无效。

### 2.3 V1.0 验收标准

- [ ] 一条命令运行完整评测，输出第七节定义的全部指标及置信区间。
- [ ] E000～E005 全部完成，每组都有数据和结论，包括不利于大模型的结论。
- [ ] 报告明确披露：脚本技能使用了仿真特权信息。
- [ ] MCP 演示：在 Claude Desktop 中通过 `execute_task` 调用自研 Agent 完成长任务。
- [ ] README：核心问题、架构、安装、实验结果、已知局限。
- [ ] 2～3 篇技术文章。

### 2.4 可复现级别

| 级别 | 要求 | V1.0 承诺 |
| --- | --- | --- |
| L1 | 能运行项目和基础示例 | 承诺 |
| L2 | 能复现主要实验流程 | 承诺 |
| L3 | 在统计误差内复现主要结论 | 目标，不承诺 |

发布内容：依赖锁定文件、最低硬件配置、任务初始状态、随机种子、模型与提示词版本、原始实验记录、评测脚本。不同硬件或模型版本下，不要求数值完全一致。

## 三、系统架构

保留方案 V1.0 的分层设计，在 Agent 内部增加 Observer、Belief State、Action Guard 和 Recovery，并把 Evaluator 从 Agent 的反馈链路中完全隔开。

```mermaid
flowchart LR
    User["用户指令<br/>CLI / MCP execute_task"] --> Planner

    subgraph Agent["Agent（LangGraph）"]
        Observer --> Belief["Belief State"]
        Belief --> Planner
        Planner --> Guard["Action Guard"]
        Guard --> Executor
        Verifier --> Belief
        Verifier -- "FAILURE / UNKNOWN" --> Recovery
        Recovery --> Planner
    end

    Executor -- "Skill Contract<br/>符号化参数" --> Skills["技能层<br/>Fake / 瞬移 / Oracle 脚本"]
    Skills --> Env["仿真环境"]
    Env -- "相机画面 + 机器人自身状态" --> Observer
    Env -- "操作前后画面" --> Verifier
    Env -. "物体真实位姿（仅 Oracle 脚本技能）" .-> Skills
    Env -. "仿真真实状态" .-> Evaluator["Evaluator<br/>独立评测器"]
    Evaluator -. "故障注入" .-> Env
```

Agent 收到的反馈只包含画面和机器人自身状态（实线）；仿真真实状态只流向 Oracle 脚本技能和 Evaluator（虚线），永远不回到 Agent。Tracing 贯穿全部模块，图中未画出。

### 3.1 模块职责

| 模块 | 职责 |
| --- | --- |
| Observer | 读取画面和机器人自身状态，更新 Belief State |
| Belief State | 记录任务目标、计划、已完成步骤、物体状态和预算 |
| Planner | 根据 Belief State 生成或修正计划 |
| Action Guard | 执行前检查前置条件和剩余预算，不满足则拒绝执行 |
| Executor | 按 Skill Contract 调用技能，记录执行 ID |
| Verifier | 对比操作前后画面，给出三态结论 |
| Recovery | 按故障类型选择重试、重规划或终止 |
| Evaluator | 唯一读取真实状态的模块，负责故障注入和成绩判定 |

## 四、关键设计

五项设计共同保证可靠性：状态有记录、接口有契约、检查可以说“不确定”、恢复有规则、成本有上限。

### 4.1 Belief State（任务状态）

Agent 对世界的认知集中保存在这里，避免重规划时重复已完成的动作，或使用过期信息。首版只保留必要字段。

| 字段 | 含义 | 首版 |
| --- | --- | --- |
| task\_goal | 用户任务目标 | 必须 |
| current\_plan | 当前计划与正在执行的步骤 | 必须 |
| completed\_steps | 已经确认完成的步骤 | 必须 |
| object\_state | 物体状态，每条标注 confirmed / inferred / unknown | 必须 |
| failure\_history | 失败记录：哪一步、什么类型、怎么处理的 | 必须 |
| budget | 剩余的重试、重规划、调用次数和 token | 必须 |
| observation\_history | 历史观测，只保存引用 ID | 需要时再加 |

模型的推测只能标注为 inferred，不得直接当作事实。每个回合、每次技能调用、每次观测都分配唯一 ID（episode\_id、skill\_execution\_id、observation\_id），用于追溯和发现重复调用。

### 4.2 Skill Contract（技能契约）

每个技能都要声明：输入参数、前置条件、预期效果、超时时间、终止条件、可能的错误类型、是否允许重试。

**参数必须是符号化的**：物体名、区域名，如 `pick("red_cube")`、`place("left_zone")`。Agent 不传入坐标，技能也不返回坐标。

```python
@dataclass
class SkillResult:
    skill_execution_id: str
    execution_status: str      # completed / failed / timeout / rejected
    error_code: str | None     # 按故障分类，见 4.4
    observation_id: str        # 执行后的观测
    execution_time: float
    action_count: int
```

三种“成功”严格区分，不共用一个 `success` 字段：

| 状态 | 由谁判定 | 含义 |
| --- | --- | --- |
| Execution Success | 技能程序 | 程序正常执行完毕 |
| Verification Success | Agent 的 Verifier | Agent 认为目标已经达成 |
| Ground Truth Success | Evaluator | 仿真真实状态确认目标已达成 |

**虚报完成率（False Completion Rate）**：

```
虚报完成率 = Agent 报告任务完成、但 Ground Truth 失败的回合数 / 全部有效回合数
```

- 分母用全部有效回合（不含 2.2 中标记为无效的回合），这样每个回合都是一个二元结果，可以直接用 McNemar 做配对比较。
- 另外报告“条件虚报率”：上式分子 / Agent 报告完成的回合数，用于说明 Agent 的“完成”声明有多可信。
- 必须和 Task Success Rate 一起报告：Agent 从不声明完成也能让虚报完成率为 0。
- “报告任务完成”的判定：有 Verifier 的配置（E002 起）以 Verifier 对最后一步给出 SUCCESS、Agent 输出完成为准；没有 Verifier 的配置（E000、E001）以计划中所有技能都 Execution Success、Agent 输出完成为准。

**三种技能实现**：都实现同一个 Skill Contract，切换时上层代码不变。

| 实现 | 接物理仿真 | 真实画面 | 用途 | 计入主实验 |
| --- | --- | --- | --- | --- |
| Fake Skills | 否 | 否 | 测试 Agent 流程、恢复分支、预算上限 | 否 |
| 瞬移技能 | 是 | 是 | 开发 Verifier、生成标注数据、观察技能理想情况下的 Agent 上限 | 否 |
| Oracle 脚本技能 | 是 | 是 | 正式实验 | 是 |

瞬移技能设置位姿后，先让仿真空跑若干步等物理稳定，再检查物体位置是否合理，避免物体穿插或悬空。

### 4.3 三态视觉检查

| 结果 | 含义 | 后续行为 |
| --- | --- | --- |
| SUCCESS | 证据足以确认预期效果 | 执行下一步 |
| FAILURE | 观测与预期效果不一致 | 进入恢复流程 |
| UNKNOWN | 证据不足，如遮挡或视角受限 | 重新观察；仍不确定则停止并报告 |

输入：仿真自带的两个相机（固定视角和腕部相机）、操作前后的图像对比、夹爪开合等机器人自身状态。首版不额外搭建相机。

Verifier 单独评测：Precision、Recall、误报率、漏检率、UNKNOWN 比例、重新观察成本。

评测数据来源：用瞬移技能程序化生成各种状态（放对、放偏、掉落、被遮挡），由仿真器给出每张图的标准答案，自动建立 Verifier 评测集。瞬移时画面中缺少机械臂遮挡，准确率会偏高，可把机械臂摆到物体附近模拟遮挡；最终指标仍以 Oracle 脚本技能真实执行时的画面为准。

### 4.4 故障分类与恢复策略

先按规则分类，再决定是否交给大模型，避免无效重试和无限循环。

| 故障类型 | 恢复方式 |
| --- | --- |
| 临时执行失败 | 有限次数重试 |
| 物体滑落 | 重新观察后再次抓取 |
| 目标位置变化 | 更新状态后重新规划 |
| 前置条件不满足 | 修正计划 |
| 视觉判断不确定 | 换视角或再次观察 |
| 目标不存在 | 报告无法完成 |
| 目标不可达 | 尝试替代方案，否则终止 |
| 仿真器异常 | 停止，记录错误，回合标记为无效 |

初始预算（根据预研和实验调整）：单技能最多重试 2 次，单任务最多重规划 3 次；同时设置最大技能调用次数、运行时间和 token 上限。

### 4.5 模型接入与成本预算

- 统一的 Model Provider 接口，云端和本地模型可以切换。
- **开发阶段（Phase 1～3）只用本地开源模型**，不产生 API 费用，版本固定、不限速。
- **Phase 3 用 Verifier 评测集测完本地视觉-语言模型后，再决定正式实验是否使用云端 API**：本地模型指标可接受就继续用本地；不可接受再选定云端 API，先小批量测出每回合 token 用量，再设费用上限。
- 本地模型受显存限制（24GB），选型时按此估算模型规模和量化方式。
- 本地模型作为独立进程或服务运行，Agent 通过 Model Provider 接口调用，不与仿真共用 Python 环境（LIBERO 环境只装了 CPU 版 torch）。这一方式在 Phase 2 确认。
- 规划和视觉检查的成本分开记录。
- 设置单任务和单次完整评测的费用上限，超出即停止。
- ChatGPT Plus、Claude Pro 等订阅不包含 API 额度，API 需要单独计费。

### 4.6 MCP 与自研 Agent 的分工

MCP Server 对外提供两类工具：

- **`execute_task`**（正式演示用）：把整个任务交给自研 LangGraph Agent，由它负责规划、检查和恢复。
- **原子技能工具**（调试用）：直接调用 Pick、Place、Observe 等，用于开发和排查问题。

Claude Desktop 只是任务入口，规划、检查和恢复的核心是自研 Agent。

## 五、数据权限与信息隔离

Agent 只能看到真实机器人也能得到的信息；仿真的真实状态只给脚本技能和评测器。否则评测结果会虚高。

| 数据 | Agent | 脚本技能 | VLA 技能 | Evaluator |
| --- | --- | --- | --- | --- |
| 摄像头图像 | 是 | 是 | 是 | 是 |
| 机器人自身状态 | 是 | 是 | 是 | 是 |
| 物体真实位姿 | 否 | 是 | 否 | 是 |
| 真实任务成功状态 | 否 | 否 | 否 | 是 |
| 故障注入计划 | 否 | 否 | 否 | 是 |

### 5.1 防泄漏措施

- 技能参数只用符号名称，返回值里不带坐标。
- 错误信息只用预定义的 error\_code，不把仿真内部信息拼进文字里。
- Agent 读到的日志和评测器日志分开存放。
- 写一个单元测试：扫描发给大模型的所有内容，发现坐标格式或特权字段就报错。

### 5.2 披露要求

脚本技能标记为 **Oracle-assisted Scripted Skills**（使用仿真特权信息的脚本技能）。README 和实验报告必须写明这一点，不得把系统描述为完全基于视觉。

## 六、技术选型、平台预研与开发环境

仿真平台在 Phase 0 通过预研确定。**预研结论：选定 LIBERO**，robosuite 和 LIBERO 都通过了全部必须项。详见 `phase0/REPORT.md`。

平台分工：

- **LIBERO 是标准平台**：正式的任务、场景、初始状态和成功判定都用 LIBERO，开发集、最终测试集和 E000～E006 的实验结果都只在 LIBERO 上产生。
- **技能、状态读取和故障注入在 LIBERO 的底层 robosuite/MuJoCo 接口上实现**：LIBERO 本身不提供这些能力。
- **自定义 robosuite 方块场景（`SortCubes`）只做辅助**：用于单元测试、故障机制调试和回归测试，结果不计入正式实验。
  - 它必须与 LIBERO 跑在同一环境（`libero`，robosuite 1.4.0），共用同一套 Environment Adapter、技能和故障注入代码。Phase 0 的版本基于 robosuite 1.5.2，Phase 1 中迁移。

### 6.1 技术选型

| 模块 | 选型 | 说明 |
| --- | --- | --- |
| 仿真平台 | LIBERO（hf-libero 0.1.5，底层 robosuite 1.4.0） | Phase 0 选定，见 6.2；方块场景只用于测试，见本节开头 |
| Agent 编排 | LangGraph | 状态机、Belief State、恢复流程 |
| 规划大模型 | 开发期用本地开源模型；正式实验是否用云端 API 在 Phase 3 决定 | 经 Model Provider 接口切换，见 4.5 |
| 视觉检查 | 视觉-语言模型，开发期用本地；云端与否在 Phase 3 决定 | 三态输出，结构化结果 |
| 技能层 | Oracle-assisted 脚本技能 + Fake Skills | VLA 为可选扩展 |
| 接入 | CLI + MCP Server | `execute_task` + 调试工具 |
| 可观测性 | Langfuse 或同类 tracing 工具 | 每一步可回放 |
| 统计 | Python（scipy / statsmodels） | Wilson 区间、McNemar 检验 |
| 依赖管理 | conda，锁定版本 | 保证可复现；环境见 6.6 |

### 6.2 平台预研验证项

候选：[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)、其底层 robosuite、[ManiSkill3](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html)。逐项验证：

| 验证项 | 要求 |
| --- | --- |
| 末端执行器控制 | 必须 |
| 摄像头图像获取（至少两个视角） | 必须 |
| 物体真实位姿读取 | 必须 |
| 自定义任务目标 | 必须 |
| 连续执行多个技能 | 必须 |
| 运行时故障注入 | 必须 |
| 固定初始状态、可重复实验 | 必须 |
| RTX 5090 环境兼容 | 必须验证 |
| 已有 VLA 模型接入 | 优先考虑 |

另加一项必须验证：能否在运行时直接设置物体位姿，这是瞬移技能和部分故障注入的前提。

**预研结果（2026-12-03）**：

- robosuite 和 LIBERO 都通过了全部必须项，包括另加的这一项。
- 已有 VLA 模型接入推迟到 Phase 5。
- 前两个候选已满足要求，ManiSkill3 未测。

### 6.3 开发环境

- **系统**：Windows / Linux 双系统，Linux 装在三星 SSD 上，本项目只在原生 Linux 中开发。[LIBERO 只支持 Linux](https://huggingface.co/docs/lerobot/en/libero)。
- **GPU**：RTX 5090 D v2（Blackwell 架构，sm\_120，24GB 显存）。

### 6.4 RTX 5090 注意事项

- **驱动必须用 open 内核模块**，如 Ubuntu 上的 `nvidia-driver-570-open` 或更新版本；装成闭源模块会出现“No devices were found”。（[NVIDIA 论坛](https://forums.developer.nvidia.com/t/nvidia-rtx-5090-not-detected-by-nvidia-smi-on-ubuntu-server-24-04/327409?page=3)）
- **PyTorch 必须是 2.7 及以上的 cu128 版本**，旧版本会报 “sm\_120 is not compatible” 或 “no kernel image is available”。
- **LIBERO 原版环境不能照搬**：原仓库指定 Python 3.8 和 torch 1.11 + CUDA 11.3。实际采用 Hugging Face 维护的 hf-libero，装在 Python 3.10 的独立环境中，见 6.6。
- **脚本技能和仿真不依赖 CUDA**：遇到兼容问题时，可先用 CPU 渲染（`MUJOCO_GL=osmesa`）推进。

### 6.5 环境检查命令

```bash
lsb_release -a
nvidia-smi
free -h
df -h ~
python3 --version
```

### 6.6 已确认的开发环境（2026-12-02）

| 项目 | 版本 / 设置 |
| --- | --- |
| 系统 | Ubuntu 22.04.5 LTS |
| 驱动 | NVIDIA 570.211.01，open 内核模块；CUDA 12.8 |
| GPU | RTX 5090 D v2，24GB，compute capability 12.0 |
| Python 环境 | conda 环境 `embodied_agent`，Python 3.10 |
| PyTorch | torch 2.7.1+cu128，torchvision 0.22.1+cu128（未装 torchaudio，项目不涉及音频） |
| 验证结果 | `torch.cuda.get_arch_list()` 含 sm\_120；GPU 矩阵乘法和 cuDNN 卷积正常 |
| 环境隔离 | conda 环境变量 `PYTHONNOUSERSITE=1`，避免 `~/.local` 中的包混入 |
| 仿真（主环境） | robosuite 1.5.2 + mujoco 3.3.7（mujoco 3.17 与 robosuite 1.5.2 不兼容）；`MUJOCO_GL=egl`。仅保留给 Phase 0 的 robosuite 脚本，后续仿真代码不在此环境运行 |
| 仿真（LIBERO） | conda 环境 `libero`，Python 3.10：hf-libero 0.1.5（`--no-deps` 安装）+ robosuite 1.4.0 + mujoco 3.3.7 + torch 2.7.1+cpu；场景资源在 `~/.cache/libero/assets` |

安装经验：pip 使用清华 PyPI 镜像，PyTorch cu128 wheel 来自阿里云镜像；国内镜像直连下载，不经过本机代理，否则速度会慢很多。

## 七、评测体系与对比实验

每个 Agent 能力都用独立实验验证，并和传统规则基线对照；不预设大模型优于传统方法。

### 7.1 任务集与故障注入

- **任务**：多物体搬运长任务，覆盖不同的物体组合、目标区域和指令表达；另设无法完成的任务（物体不存在、目标不可达），检验 Agent 会不会如实报告。
- **故障注入**：抓取后物体滑落、执行中目标物体被挪动、技能调用直接失败、视角被遮挡。注入计划只有 Evaluator 知道。
- **数据集划分**：开发集用于调试和调参，最终测试集只在发布前运行。

### 7.2 对比实验

| 编号 | 配置 | 验证目标 |
| --- | --- | --- |
| E000 | 固定任务脚本，不使用大模型 | 传统执行基线 |
| E001 | 大模型规划 + 执行 | 自然语言任务规划 |
| E002 | E001 + 三态视觉检查 | 失败检测能力，虚报完成率变化 |
| E003 | E002 + 规则恢复 | 传统恢复机制的效果 |
| E004 | E002 + 大模型重规划 | 大模型恢复机制的效果 |
| E005 | 云端模型 vs 本地模型 | 性能与成本权衡（是否引入云端在 Phase 3 决定，见 4.5） |
| E006 | VLA 执行器（可选） | 学习型技能扩展 |

E003 与 E004 使用相同的观测条件、技能实现和执行预算。如果 E004 不如 E003，如实报告并分析原因。

### 7.3 评测指标

| 指标 | 作用 |
| --- | --- |
| Task Success Rate | 以 Ground Truth 计的任务成功率 |
| Fault Recovery Rate | 注入故障后仍完成任务的比例 |
| False Completion Rate | Agent 报告完成但 Ground Truth 失败的回合 / 全部有效回合；另报条件虚报率，定义见 4.2 |
| Verification Precision / Recall | Verifier 判断的准确程度与覆盖程度 |
| UNKNOWN Rate | Verifier 无法判断的比例 |
| Invalid Action Rate | 不满足前置条件的技能调用比例 |
| Unnecessary Retry Rate | 没有必要的重试比例 |
| Average Skill Calls | 执行效率 |
| P50 / P95 Latency | 耗时分布 |
| Cost per Successful Task | 单个成功任务的模型成本 |

### 7.4 规模与统计方法

- 每种核心配置初步跑不少于 100 个**配对回合**：不同配置使用相同的任务、初始状态和故障触发条件。预实验后再调整样本量。
- 成功率报告 Wilson 95% 置信区间。
- 两组配置的比较用 McNemar 检验或配对 Bootstrap，不凭置信区间是否重叠下结论。
- 每次实验记录模型版本、提示词版本、代码 commit 和随机种子。

## 八、开发路线图

先用最多两周做技术预研，约第 11 周发布 V1.0。每个阶段通过关卡才进入下一阶段，并把成果推到 GitHub。

> 下表根据正文内容重建（原路线图图片未随文档保存），时间与关卡待核对。

| 阶段 | 时间 | 主要内容 | 关卡（通过才进入下一阶段） |
| --- | --- | --- | --- |
| Phase 0 技术预研 | 第 1～2 周 | 环境搭建；候选平台安装；6.2 验证项逐条测试；单物体脚本抓放；一种故障注入；预研报告 | 6.2 必须项全部通过，选定平台；否则触发退出机制 |
| Phase 1 技能层与评测基础 | 第 3～4 周 | Skill Contract 与 SkillResult；Fake / 瞬移 / Oracle 脚本技能（Observe、Move、Pick、Place）；Environment Adapter；Evaluator 读取真实状态并判定任务；故障注入模块 | 在选定的开发任务上，每个脚本技能成功率不低于 95%；E000 在开发集上跑通 |
| Phase 2 Agent 核心闭环 | 第 5～6 周 | LangGraph 状态机；Belief State、Planner、Action Guard、Executor；Model Provider 接入本地模型；信息泄漏检查单元测试 | Fake Environment 下各流程分支和预算上限测试通过；E001 在开发集上跑通 |
| Phase 3 检查与恢复 | 第 7～8 周 | 三态 Verifier；用瞬移技能生成 Verifier 评测集并独立评测；规则恢复与大模型重规划；决定正式实验是否使用云端 API | Verifier 指标达到可用水平；E002～E004 在开发集上跑通 |
| Phase 4 评测与发布 | 第 9～11 周 | 一条命令运行完整评测；在最终测试集上运行 E000～E005；统计分析；MCP Server 与 Claude Desktop 演示；README 与技术文章 | 2.3 验收标准全部满足，发布 V1.0 |
| Phase 5 VLA 扩展（可选） | V1.0 之后 | 按 8.2 分三步接入 VLA；E006 | 不阻塞 V1.0 |

第 12 周为缓冲。Open / Close Drawer 和 Stack 在核心闭环完成后视进度加入，不阻塞发布。

Phase 0 的退出机制最重要：如果平台无法以合理成本实现稳定的基础技能，就换平台或简化场景，不在与核心问题无关的地方持续消耗时间。时间是参考，不为赶进度牺牲质量。

### 8.1 Phase 0 具体任务

- [x] 运行 6.5 的命令，确认 5090 驱动和 PyTorch cu128 可用（结果见 6.6）。
- [x] 安装候选平台，用随机动作跑通一个场景并保存视频（robosuite、LIBERO）。
- [x] 按 6.2 的验证项逐条测试，记录结果（`phase0/REPORT.md`）。
- [x] 用脚本完成一次单物体抓放，统计成功率（robosuite 100/100）。
- [x] 实现一种运行时故障注入，如抓取后让物体滑落（滑落、目标被挪动）。
- [x] 写预研报告：选定 LIBERO（`phase0/REPORT.md` 开头的“结论”）。

### 8.2 VLA 分阶段接入

VLA 不阻塞 V1.0。按三步走：先复现已有模型的完整任务推理，再验证它能否执行原子技能并正确终止，最后才接入 Agent。如果第二步不通过，再决定是否收集数据、微调。

## 九、风险与应对

最大的风险是卡在和核心问题无关的地方，比如环境配置和运动控制。应对的关键是预研加退出条件。

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| 平台不支持自定义任务或故障注入 | 评测体系无法落地 | Phase 0 逐项验证；不满足就换 robosuite 或 ManiSkill3 |
| 5090 版本兼容 | 第一周卡在环境上 | 仿真先用 CPU 渲染，绕开 CUDA |
| 脚本抓放不稳定 | Agent 实验被技能失败污染 | 先单独测技能成功率；用 Fake Environment 并行开发 Agent |
| 视觉检查误判 | 虚报完成或无效重试 | 三态输出；用 Ground Truth 独立评测 Verifier |
| 特权信息泄漏 | 结果虚高，失去可信度 | 数据权限表 + 自动化泄漏检查 |
| 重试循环、成本失控 | 费用超支 | 重试、重规划、token、费用全部设上限 |
| 异常退出导致重复动作 | 仿真状态与流程状态不一致 | 首版不续跑，重置回合并标记无效 |
| 范围不断扩大 | 迟迟不能发布 | 严格按“不做什么”执行；新想法记入待办 |

## 十、目录结构与开发原则

目录按架构分层，评测器单独存放，从代码上隔开 Agent 和真实状态。

### 10.1 目录结构

```
embodied_agent/
├── agent/              # LangGraph 状态机
│   ├── belief_state.py
│   ├── planner.py
│   ├── action_guard.py   # 前置条件与预算检查
│   ├── verifier.py       # 三态检查
│   ├── recovery.py       # 故障分类与恢复
│   └── graph.py
├── skills/
│   ├── contract.py       # Skill Contract 与 SkillResult
│   ├── scripted/         # Oracle-assisted 脚本技能
│   ├── fake/             # Fake Skills
│   └── vla/              # 可选
├── env/                # Environment Adapter
├── models/             # Model Provider 接口
├── mcp_server/         # execute_task + 调试工具
├── evaluator/          # 独立评测器，唯一读取真实状态的模块
│   ├── tasks/
│   ├── faults/
│   ├── stats.py          # Wilson 区间、McNemar
│   └── reports/
├── tests/              # 含信息泄漏检查
└── README.md
```

### 10.2 开发原则

1. 以 Agent 可靠性为核心，不追求技术栈丰富。
2. 先实现最小可运行闭环，再扩展机器人技能。
3. 每个 Agent 能力都通过独立实验验证。
4. 不预设大模型优于传统算法。
5. VLA 作为独立阶段，不阻塞核心交付。
6. Agent 不允许虚报完成，拿不准就报告 UNKNOWN 或失败。
7. 每个阶段结束就公开发布。

### 10.3 按需学习

| 学习主题 | 学习时机 |
| --- | --- |
| MuJoCo / robosuite 基础：场景、控制器、观测 | Phase 0 |
| 机械臂基础：末端位姿、逆运动学、夹爪控制 | Phase 0～1 |
| LangGraph 状态机、循环与中断控制 | Phase 2 |
| 视觉-语言模型的结构化输出 | Phase 3 |
| 二元结果的统计检验：Wilson 区间、McNemar | Phase 4 |
| MCP Server 开发 | Phase 4 |
| VLA 推理与微调（已有基础） | Phase 5 |

## 十一、方案 V1.0 → V1.1 变更记录

16 条评审意见全部处理：12 条完整采纳，4 条采纳但首版做轻（R04、R06、R13、R16），没有拒绝的。

| 编号 | 评审问题 | 优先级 | 处理 | 位置 |
| --- | --- | --- | --- | --- |
| R01 | 核心研究目标不够聚焦 | P0 | 采纳；四个核心问题，仍按工程作品推进 | 一 |
| R02 | LIBERO 平台适用性未验证 | P0 | 采纳 | 6.2 |
| R03 | 脚本技能难度被低估 | P0 | 采纳；首版只做搬运，加 Fake Environment | 2.1 |
| R04 | 缺少 Belief State | P0 | 采纳，做轻：首版 6 个字段 | 4.1 |
| R05 | 技能接口不完整 | P0 | 采纳；另加符号化参数要求 | 4.2 |
| R06 | 视觉检查不可靠 | P0 | 采纳，做轻：只用自带的两个相机 | 4.3 |
| R07 | 故障恢复机制不明确 | P0 | 采纳 | 4.4 |
| R08 | 真实状态信息泄漏 | P0 | 采纳；另加自动化泄漏检查 | 五 |
| R09 | 缺少传统规则基线 | P0 | 采纳 | 7.2 |
| R10 | 评测规模与统计方法 | P1 | 采纳 | 7.3、7.4 |
| R11 | VLA 可替换性未验证 | P2 | 采纳；分三步，不阻塞 V1.0 | 八 |
| R12 | MCP 与 LangGraph 边界 | P1 | 采纳 | 4.6 |
| R13 | Checkpointer 与仿真状态一致性 | P1 | 采纳，做轻：首版不续跑，异常即重置 | 2.2、4.1 |
| R14 | 缺少成本与执行预算 | P1 | 采纳 | 4.4、4.5 |
| R15 | 缺少预研与退出机制 | P0 | 采纳；Phase 0 限时 1～2 周 | 八 |
| R16 | 可复现性不够具体 | P1 | 采纳，做轻：承诺 L1、L2，L3 为目标 | 2.4 |

工期相应从约 8 周调整为 10～12 周。

评审之外的新增：技能层加入瞬移技能这一中间层，用于提前开发 Verifier 和生成标注数据，见 2.1、4.2、4.3。

### 11.1 启动后修订（2026-12-02）

- GPU 参数更正为 RTX 5090 D v2、24GB 显存；新增 6.6 记录已确认的开发环境。
- 补回丢失的架构图（改为 Mermaid）和路线图（改为表格，待核对）。
- 明确虚报完成率的分母，以及无 Verifier 配置下“报告完成”的判定，见 4.2、7.3。
- 模型策略：开发期只用本地模型，Phase 3 评测 Verifier 后再决定是否使用云端 API，见 4.5、6.1、十二。
- 依赖管理定为 conda；区分“方案版本”和“软件发布版本”；目录名与仓库一致。

### 11.2 Phase 0 结论（2026-12-03）

- 仿真平台选定 LIBERO，见 6.1、6.2，以及 `phase0/REPORT.md` 开头的“结论”。
- 已有 VLA 接入推迟到 Phase 5。
- 4.4 的单技能重试 2 次在故障测试中已足够，暂不调整；单任务最多重规划 3 次，在 Phase 3 验证后再定。
- 6.6 补充仿真环境记录。
- Phase 1 关卡定为：在选定的开发任务上，每个脚本技能成功率不低于 95%，见第八节。
- 本地模型作为独立进程或服务运行，通过 Model Provider 接口调用，Phase 2 确认，见 4.5。

## 十二、启动前待确认事项

- [x] 运行 6.5 的命令，确认 5090 驱动为 open 版本且工作正常。
- [x] 模型策略：开发期使用本地模型，不需要先选定云端 API。
- [ ] Phase 3 评测 Verifier 后，决定正式实验是否使用云端 API；如使用，选定 API 并设定单任务和单次评测的费用上限。
- [ ] 确定项目名称和 GitHub 仓库。
- [ ] 确认 Local RAG Knowledge Base 的处理方式：暂停，或作为次要项目。
- [x] Phase 0 结束时，根据预研结果确定平台，并复核 4.4 的初始预算数值：选定 LIBERO；单技能重试上限维持 2 次，重规划上限在 Phase 3 再定。
