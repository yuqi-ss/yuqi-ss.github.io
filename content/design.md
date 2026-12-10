## 01 · 方案概览

GoalWAM-RL 从联合生成动作和视频的 GoalWAM SFT 权重出发，用 RoboTwin 在线交互训练策略。正文以 **36k SFT EMA 多任务 PPO** 实验为准。训练时，模型对每个动作块做十步联合去噪，随机选其中一步加噪。Learner 用该步的条件概率做逐动作 PPO，用回合的成功奖励和块级 Critic 给动作分配优势。

<h3 id="ppo-dec-2026">36k 多任务 PPO 配置</h3>

| 设置 | 实验采用的值 |
| --- | --- |
| 权重与动作 | 36k SFT EMA 起步，joint qpos 控制。每次生成 48 个动作，环境最多执行前 32 个 |
| 数据 | 每波 256 回合，Medium 和 Hard 各 128 回合。每个回合最多执行 768 个动作 |
| 探索与目标 | 每块随机选一步做 SDE。逐动作 PPO clip 为 0.2，更新后的条件 KL 用于观测 |
| 价值估计 | Critic 从零值预测起步，前两波只训练 Critic，从第 3 波开始联合更新 |
| 优化 | 每波一次 `full_rollout` 优化。配置 microbatch 为 32，Actor 概率逐条回放 |

## 02 · 一条完整的训练链路

<!-- ARCHITECTURE -->

1. **生成动作。** 模型接收任务文字、当前 RGB、目标图像和实测状态。Generator 联合预测动作和视频速度。动作流在十个积分步里随机挑一步做 SDE，视频全程走 Euler ODE。
2. **在环境里执行。** 去噪完成后走原生解码、反归一化和关节命令转换。环境最多执行前 32 个动作，再用新观测生成下一块。每个块保存一条随机转移。
3. **分配任务奖励。** 成功回合的最后一块得到 +1。Learner 用更新前的 Critic 对每个块估值，用 GAE 将回合反馈分配给各块。
4. **回放并更新。** 固定记录里的去噪输入和采样值，重算旧策略和当前策略的条件概率。同一块的 32 个计划动作共用一个 GAE 优势，各自计算 ratio、clip，再在块内取平均。前两波先在线拟合 Critic，第 3 波起用整波做一次联合更新。
5. **发布权重。** 记录更新后条件 KL，通过 regular 和 EMA 权重重载检查后发布。下一波训练用已发布的 regular 权重采集。

SFT 阶段以视频与动作的联合速度回归训练，两项 flow matching 系数各为 10。这次 PPO 保留视频 token 和联合生成，视频 flow matching、视频特征 KL 与 latent 奖励系数均为 0。

## 03 · 单步 SDE 采样与逐动作 PPO

### 一个动作块只抽一次 SDE

| 设置 | 36k 多任务 PPO |
| --- | --- |
| 联合去噪 | 10 步，shift 2，guidance 1 |
| 随机位置 | 每个动作块从零基索引 `[1, 2, 3, 4]` 均匀抽一个，回放使用当时抽中的位置 |
| 随机范围 | 计划执行前缀的 32 个动作，每个动作 14 个有效 qpos 坐标 |
| 转移噪声 | 系数 0.5，实际标准差为 `0.5 × sqrt(t / (1 − t)) × sqrt(abs(Δt))` |
| 其余积分 | 另外九步与视频流走 Euler ODE。最终动作走原生解码 |

<!-- EXPLORER -->

同一个块的 SDE 与后续 ODE 串联。抽中的去噪步产生训练所用的高斯样本，后续积分将它传到最终关节命令。共享 Generator 的梯度来自所记录的 SDE，更新共享权重也可能改变整条去噪链的速度场。这里计算的是给定记录输入的条件概率。最终执行命令由完整去噪和解码决定，其边缘概率没有单独计算。 [Flow-GRPO 的 SDE 构造](https://arxiv.org/html/2505.05470#S4)

### 每个动作一个 ratio，clip 后再聚合

在同一条记录上，两份策略对同一个高斯样本打分。每个动作在 14 个关节坐标上求和，所以一个块有 32 个 ratio。旧策略在整波更新中固定。实现还用旧策略重算分数相对采集分数的比率 `w` 做一次重要性校正。

```text
log p[j]  = Σ关节 log Normal(x′[j], μ[j], σ)
r[j]      = exp(clamp(log p_current[j] − log p_old[j], −20, 20))
w[j]      = exp(log p_old[j] − log p_rollout[j])
loss[j]   = −w[j] × min(r[j] × A, clip(r[j], 0.8, 1.2) × A)
块的 PPO loss = mean_j(loss[j])
```

同一块的优势 `A` 供所有动作使用。正优势时，ratio 超过 1.2 后裁剪分支生效。负优势时，ratio 低于 0.8 后裁剪分支生效。每波只做一次 optimizer step，反传时 current 和 old 从同一份权重起步。该实验的 Actor 更新中，反传前的 `clip_fraction` 均为 0，更新幅度由优化器设置和梯度范数裁剪影响，更新后另行观测条件 KL。 [PPO](https://arxiv.org/abs/1707.06347)

<!-- REWARD -->

### 条件 KL 与采集一致性检查

更新后的 KL 在固定的回放输入上测量，记录按动作块求和的条件 KL 和归一到单坐标的条件 KL。此次 36k 实验的 `action_kl_coef` 为 0，KL 发布门槛和降学习率重试关闭。

行为一致性检查在优化前单独执行。Learner 用采集策略重算有效坐标的 log-prob，整波最大绝对误差需不超过 `1e−3`。同时记录块平均误差和逐动作误差。该检查回答采集和回放是否使用了同一概率过程。

## 04 · 稀疏任务奖励与 GAE

成功回合仅在最后一个动作块得到 +1。失败回合的块奖励均为 0。成功退出和达到动作上限都按回合终止处理，末块之后的 bootstrap 值为 0。基础设施超时的样本从训练清单排除。

```text
δₜ = rₜ + γ × V_old(sₜ₊₁) − V_old(sₜ)
Aₜ = δₜ + γλδₜ₊₁ + (γλ)²δₜ₊₂ + …
Critic 目标 Rₜ = Aₜ + V_old(sₜ)
γ = 0.99，λ = 0.95
```

这里的 `t` 是环境动作块索引。Critic 学习未标准化的 GAE 回报，Actor 使用全波标准化后的块优势。起步时旧值为 0，成功回合的较早块仍能通过 GAE 获得衰减后的正反馈。随着 Critic 在线学习，GAE 会衡量结果相对于原先预期的变化。 [GAE](https://arxiv.org/abs/1506.02438)

## 05 · Actor、Critic 与更新预算

| 模块 | 更新规则 |
| --- | --- |
| 共享 Generator 与时间嵌入 | 第 3 波起接收动作 PPO 梯度 |
| 动作桥 | 第 3 波起更新 `action2llm`、`llm2action` 和动作模态嵌入 |
| Reasoner、Wan VAE 和视频投影 | 参数冻结，继续提供条件与参与联合生成 |
| Critic 价值头 | 前两波在线 warmup，第 3 波起与 Actor 同一批次优化 |

**Critic 每块输出一个值。** 输入为抽中去噪步的 Generator 隐状态、归一化的 49 维实测状态、49 维有效性掩码、去噪时刻和动作块索引，共 4,196 维。隐状态在输入 Critic 前停止梯度。两层 256 单元 Tanh MLP 和按动作块索引选择的状态线性项相加。MLP 输出层与位置表均从零初始化，因此第一波预测为零。两部分都用在线数据学习。

| 配置 | 实验采用的值 |
| --- | --- |
| 全局 optimizer batch | `full_rollout`。每波遍历一次，整波跨卡累积后执行一次 optimizer step |
| microbatch | 配置 `32`。动作概率回放固定逐条处理，以对齐采集的单请求数值路径 |
| Actor AdamW | LR `2.8e−6`，betas `(0.9, 0.95)`，ε `1e−8`，weight decay `0.01` 施加于矩阵参数 |
| Critic 参数组 | LR `1.1e−4`，weight decay `0`，价值损失为 `0.5 × (V − R)²`，系数 `1.0` |
| 其他 | FP32 master 参数，梯度范数上限 `1.0`，策略 EMA decay `0.99` |

## 06 · 系统契约、监控与验证

| 角色 | 职责与校验 |
| --- | --- |
| Coordinator | 生成采样计划，组织采集和学习，发布下一波可用的权重 |
| 推理服务 | 生成并解码动作，返回一条带旧策略概率的 SDE 记录 |
| 模拟器 | 执行关节命令，记录实际步数、成功、任务上限和异常退出 |
| Learner | 重算采集概率，用封存数据计算 GAE、PPO loss 和价值损失，验证权重重载 |
| SwanLab | 用 `training/global_step` 对齐波次，记录 `env/success_once`、`train/actor/*` 和 `train/critic/*`。System 显示训练和推理主节点的逐卡指标 |

每个动作块的记录包含固定的联合输入 latent、采样后的动作 latent、有效坐标掩码、时间、旧均值和旧概率。回合清单绑定场景、动作块及实际执行结果。这个绑定让 learner 在同一输入和同一样本上复算概率。

36k 实验首波的有效坐标最大重算误差为 0，逐动作最大误差为 `1.91e−6`。首个 checkpoint 验证了 Critic 更新一次、Actor 更新零次，以及 regular／EMA 均可重载。SwanLab 云端验证了主节点 4 张卡共 12 条原生 System 曲线。

## 07 · 数据、权重与恢复

多任务实验按 Pass@2 分层。同一 36k 策略做两次场景试跑。两次失败为 Hard，一次成功为 Medium，两次均成功为 Easy。该次 PPO 每波选 128 个 Medium 和 128 个 Hard 回合，纳入干净和随机化场景。

| 阶段 | 协议 |
| --- | --- |
| 初始采集 | 36k SFT EMA。在采样契约一致时复用首波归档，重算其行为概率 |
| 后续采集 | 使用已发布 checkpoint 的 regular 权重。动作上限为 768，同时遵循更短的任务原生上限 |
| 保存里程碑 | 每 10 步保留长期 checkpoint。权重发布时保存模型、EMA、Critic、优化器与随机状态 |
| 恢复 | 校验配置指纹、权重版本、采样器契约和数据游标，从最近通过重载验证的 checkpoint 恢复 |

VeOmni 的 RoboTwin 多任务和 Hanging Mug 两份仓库默认配置均用 `micro_batch_size: 32` 和零值 Critic。本文表格记录的是上述 **36k 多任务实验** 的运行配置，包括 `full_rollout`、两波 warmup 与关闭 KL 发布门槛。

## 08 · 挂杯历史实测

<h3 id="hanging-mug-results">历史在线表现</h3>

在 **HANGING_MUG** 任务中，左臂先抓起杯子、调整朝向，再放到桌面中间。右臂重新抓起杯子，把杯把对准挂架挂上去，然后松开夹爪。\
C2C 为干净场景，C2R 为随机化场景。

<div class="result-grid">
  <div class="result-card">
    <span class="result-method">初始成功率 <span>初始 SFT</span></span>
    <strong class="result-rate">48%</strong>
    <span class="result-count" title="Average counts across the first GRPO and PPO rollouts">87 / 180 · C2C 33 / 89 · C2R 54 / 91</span>
  </div>
  <div class="result-card">
    <span class="result-method">GRPO <span>4.83 GPU hours · 10.79 rollout hours</span></span>
    <strong class="result-rate">80% <span class="result-gain">(+32 pp)</span></strong>
    <span class="result-count">144 / 180 · C2C 81 / 92 · C2R 63 / 88</span>
  </div>
  <div class="result-card">
    <span class="result-method">PPO <span>7.91 GPU hours · 5.51 rollout hours</span></span>
    <strong class="result-rate">74% <span class="result-gain">(+26 pp)</span></strong>
    <span class="result-count">133 / 180 · C2C 71 / 90 · C2R 62 / 90</span>
  </div>
</div>

`env/success_once` 计数为每波达到任务目标的回合占比。GPU hours 为累计策略更新时间乘以训练 GPU 数。Rollout hours 统计到展示成绩的那一波，按 RoboTwin 仿真实际执行的动作数以 30 Hz 折算。

| 项目 | 挂杯 GRPO | 挂杯 PPO |
| --- | --- | --- |
| 初始 Actor | 40k SFT EMA | 40k SFT EMA |
| 每波采样 | 45 个场景，每场景 4 个策略种子，共 180 回合 | 180 个场景，各采集一次 |
| 随机转移 | 每块从 `[1, 2, 3, 4]` 选一步做 SDE | 同样采用单步 SDE，噪声系数 0.5 |
| Actor 目标 | 同场景成功奖励组内标准化，逐动作 ratio 和 clip | 成功回合末块 +1，块级 GAE，逐动作 ratio 和 clip |
| Critic | 无价值头 | 当时用预拟合 Critic，与 Actor 联合更新 |

## 09 · 历史实验与当前取舍

- **单步探索。** 保留原生动作解码，把随机性注入去噪过程。曾测试末端加噪与多步 SDE，当前实验采用每块一步的采样契约。
- **条件 KL。** 早期方案对更新后的条件 KL 设置发布阈值，也试过方向性 KL 掩码。当前实验使用 PPO clip，条件 KL 作为观测指标。
- **Critic。** 历史挂杯 PPO 用过离线拟合价值头。36k 多任务 PPO 前两波用真实在线轨迹建立零值 Critic 的估值，第 3 波起开始联合更新。

## 10 · 方法对比与参考文献

| 维度 | GoalWAM 36k PPO | 机器人 DPPO | Flow-DPPO |
| --- | --- | --- | --- |
| 训练信号 | 环境成功奖励、块级 Critic 与 GAE | 环境奖励、观测 Critic 与 GAE | 公开图像配方用图像评分与组优势 |
| 去噪探索 | 十步链中每块随机一步 Flow-SDE | 对配置指定的多步扩散转移评分 | 在 Flow-SDE 等转移上计算条件概率 |
| 策略目标 | 每个动作的关节 log-prob 求和，使用 PPO clip | 去噪步级 surrogate，clip 可按去噪位置变化 | 使用平均坐标 KL 与优势方向筛选 loss |

- **PPO 与 GAE** 给出 ratio clip 和环境优势估计。 [PPO](https://arxiv.org/abs/1707.06347) · [GAE](https://arxiv.org/abs/1506.02438)
- **生成链上的策略优化** 提供从环境回合奖励更新随机去噪转移的对照。 [机器人 DPPO](https://arxiv.org/html/2409.00588v3#S4) · [Flow-GRPO](https://arxiv.org/html/2505.05470#S4) · [Flow-DPPO](https://arxiv.org/html/2606.11025v2#S3.SS3)
