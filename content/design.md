## 01 · 方案概览

GoalWAM-RL 对联合生成未来视频和机器人动作的 GoalWAM 模型做在线强化学习。本页记录 RoboTwin 的 PPO 默认配置、最近一次多任务实验的实现核验，以及挂杯任务的历史结果和双步去噪研究方案。

<h3 id="ppo-dec-2026">PPO 配置与验证 · 2026 年 12 月 7 日</h3>

- **默认配置。** RoboTwin 多任务和 Hanging Mug 配置均设 `actor.micro_batch_size: 32`。新实验的 Critic 从零值输出开始，用在线轨迹学习。挂杯的 action-level PPO 逐条回放策略转移，与采集端的单请求数值路径一致。
- **36k 多任务 PPO 实验。** 从 36k SFT EMA 起步，每波采集 256 个回合，Medium 和 Hard 各 128 个，动作上限为 768。该次实验采用单步 SDE，每波一次 `full_rollout` 更新。前两波各更新一次 Critic，Actor 更新次数为零，第 3 波恢复联合更新。其配置 microbatch 为 32，策略回放每次处理一条转移。
- **发布与监控。** 该次 36k 实验关闭更新后条件 KL 的发布门槛，继续记录条件 KL，并保留行为回放、非有限值和 regular／EMA 重载检查。SwanLab System 只显示训练和推理主节点的逐卡指标，已核验 4 张 GPU 的 12 条曲线收到数据。

### 双步去噪研究方案

这一挂杯方案从 **40k SFT EMA** 起步，在同一条 10 步去噪链上对两次动作高斯转移做策略更新。机器人执行生成后的关节动作前缀，并根据下一次观测重新规划。机器人 DPPO 提供环境动作块上的 Critic 与 GAE 结构，Flow-DPPO 提供单次去噪转移的方向性 KL 掩码。 [机器人 DPPO](https://arxiv.org/html/2409.00588v3#S4) · [Flow-DPPO](https://arxiv.org/html/2606.11025v2#S3.SS3)

| 层级 | 一条样本是什么 | 如何使用 |
| --- | --- | --- |
| 环境回合 | 一个场景从初始化到成功或结束 | 成功回合末块获得 +1 |
| 环境动作块 | 一次观测后生成 48 步、最多执行前 32 步 | Critic 输出一个值，Actor minibatch 按块计数 |
| 内层去噪转移 | 同一个动作块上索引 2、4 的两次随机转移 | 分别计算 ratio 和 KL 掩码 |
| 有效坐标 | 每次内层转移的 32 步 × 14 个 qpos 坐标 | 在 448 个坐标上平均 log-prob 差和解析 KL |

## 02 · 一条完整的训练链路

<!-- ARCHITECTURE -->

1. **构造条件**。模型接收任务文字、当前 RGB、目标图像和机器人状态。Cosmos3-Nano 中的 Reasoner 与 Generator 处理条件，Wan VAE 编码视觉 latent。
2. **联合去噪**。Generator 在同一计算中预测动作和视频速度。10 步中有两步在有效 qpos 前缀上注入随机探索。其余坐标和步骤按 Euler ODE 更新。
3. **执行并封存**。将最终动作反归一化并转换为原生关节命令。环境最多执行前 32 步，记录实际步数和成功结果。一块保存两条可回放的去噪转移。
4. **计算环境优势**。Critic 在动作执行前的外层观测上给出价值。用本波旧值和任务奖励计算 GAE，将块优势传给该块的两次去噪转移。
5. **学习与发布**。同一波的采集策略数据担任固定锚点。Actor 用方向性 KL 掩码更新动作投影，Critic 用折扣真实回报独立拟合。通过 regular、EMA 权重重载后，检查点才用于下一波采集。

预训练仍以联合视频和动作 velocity flow matching 为目标，两项系数各为 10，Reasoner 与 Wan VAE 冻结。联合去噪保留视频和动作间的条件依赖。强化学习阶段，视频继续参与生成，视频 flow matching、视频 feature KL 和视频重构奖励系数均为 0。

## 03 · 双 SDE 采样、概率与 KL 掩码

### 在去噪中段探索

| 设置 | 本版 |
| --- | --- |
| 积分器 | 10 步 Euler，shift 2，guidance 1 |
| SDE 零基索引 | 2、4，时刻约为 0.875141 → 0.800240 和 0.714653 → 0.615917 |
| 噪声系数与实际标准差 | 系数 0.419，两次转移的实际标准差约 0.303588、0.208359 |
| 随机支持 | 计划执行前缀的 32 × 14 个 qpos 坐标 |
| 其余位置 | 使用冻结的输出投影完成 ODE，包括最后一次积分 |

<!-- EXPLORER -->

0.419 来自旧单步 SDE 的平均注入 latent 方差预算。改变插入位置会改变噪声经过后续去噪的传播，最终物理动作方差以实测为准。初始 latent 和两个 SDE 创新使用独立派生的随机流。末端输出沿用原生动作解码，后续去噪可以把较早的探索传递给实际执行的动作。

在索引 2、4，实时 `llm2action` 输出只覆盖有效 qpos 前缀，其他坐标仍取冻结的初始 EMA 投影。其余积分步全部使用冻结投影。共享 Generator 保持冻结。在给定相同输入 latent 时，只有两个计分高斯的均值能随 Actor 更新变化。实际采样 latent 可能不同，后续的视频与动作仍能随它共同演化。

### 一次去噪转移的分数

设 `z = (x′ − μ_old) / σ` 为实际采样值的标准化残差，`u = (μ_new − μ_old) / σ` 为标准化均值位移。两边使用相同的实际转移标准差 `σ`，其计算包含积分步长开方。

```text
Δlogp = z × u − u² / 2                    逐坐标
log ratio = mean(Δlogp)                   448 个有效坐标
D = mean(u²) / 2                          每坐标解析 KL
loss = 0                                 D ≥ δ 且 A 与 log ratio 同号
loss = −A × exp(log ratio)               其余情况
```

取均值再指数化相当于对联合密度比取 448 次方根。实际训练使用这个逐步 surrogate，并单独记录联合 KL。阈值 `δ = 0.02 / 448 ≈ 4.4643e−5` nats／坐标，是对应单步联合 KL 0.02 nats 的尺度换算。所有纳入该 minibatch 的转移都计入 loss 分母，包括被置零的项。 [Flow-DPPO 目标与掩码](https://arxiv.org/html/2606.11025v2#S3.SS3) · [UniRL 掩码实现](https://github.com/Tencent-Hunyuan/UniRL/blob/main/unirl/algorithms/flowdppo.py#L39-L85)

**三个边界。** 用于 KL 掩码的是本波实际采集的旧策略，整波保持固定。冻结的初始 EMA 投影负责生成中的固定路径，对它的额外 KL penalty 系数为 0。本版的 KL 掩码在 loss 内生效，配置关闭了 PPO ratio clip 与更新后 KL 回退。对当前样本置零一项梯度后，其他样本仍可能通过共享权重改变这条转移的分布。 [Flow-DPPO 附录 E](https://arxiv.org/html/2606.11025v2#A5)

按条件分解，旧策略到新策略的去噪路径 KL 等于沿旧路径对两项联合条件 KL 之和取期望。经固定解码后，最终动作分布的 KL 受路径 KL 上界约束。这里重算的是记录状态上的内层条件概率，最终关节命令的边缘概率并未求出。

## 04 · 稀疏任务奖励与优势估计

成功回合只有最后一个环境动作块得到 +1，之前的块为 0。任务失败的回合各块为 0。环境规定的动作上限属于任务终止口径，基础设施超时在训练前排除。

<!-- REWARD -->

```text
δₜ = rₜ + γ × V_old(sₜ₊₁) − V_old(sₜ)
Aₜ = δₜ + γλδₜ₊₁ + (γλ)²δₜ₊₂ + …
γ = 0.99，λ = 0.95
```

`t` 以环境动作块计数，成功或达到任务时域后停止 bootstrap。Actor 使用整波更新前的 `V_old` 构建优势，在环境动作块上标准化。两个去噪转移共用这块的优势，较早的索引 2 再乘 0.99，索引 4 权重为 1。环境折扣与去噪折扣分别控制奖励在两个时间尺度上的传递。 [GAE](https://arxiv.org/abs/1506.02438) · [DPPO 外层优势与去噪折扣](https://arxiv.org/html/2409.00588v3#S4)

Critic 用观察到的折扣 Monte Carlo 回报拟合 `V(sₜ)`，每波独立拟合四遍。这一双步方案沿用早期 PPO 的冻结位置价值先验，以执行前归一化实测状态和动作块索引给出初始估值。在线 MLP 学习对该估值的残差，末层仍为零初始化。一次环境动作块产生一个价值样本。

## 05 · Actor、Critic 与更新预算

### 哪些参数会改变

| 模块 | 在线更新 |
| --- | --- |
| `llm2action` | Actor 唯一在线更新的模型模块，仅索引 2、4 的 qpos 前缀进入策略目标 |
| 共享 Generator、时间嵌入、输入投影、视频输出头 | 冻结，参与联合生成 |
| Reasoner、Wan VAE、初始 EMA 动作投影 | 冻结 |
| Critic MLP | 用独立优化器更新 |

Critic 的可训练 MLP 输入共 **5,648 维**。当前视图和目标的 48 通道 VAE latent 各池化到 4×4，共 1,536 维。再拼接平均后的 4,096 维冻结文本 embedding、实测的 14 维 qpos 和两个动作预算时钟。两层 256 单元 Tanh MLP 输出一个标量，与冻结先验估值相加。输入来自执行前观测和回合进度。

### 全局批次与实际 optimizer step

| 配置 | 本版 |
| --- | --- |
| Actor 波次访问 | 有效块遍历一遍，每个块的两条转移进入同一批 |
| 全局 Actor minibatch | `full_rollout`，梯度跨卡累积后每波执行一次 Adam 更新 |
| 单卡 replay microbatch | 1 个环境动作块 |
| Actor AdamW | LR 1.4e−6，betas (0.9, 0.999)，ε 1e−8，weight decay 0，FP32 master |
| Critic 优化器 | LR 1.1e−4，betas (0.9, 0.95)，weight decay 0，每波拟合四遍 |
| Actor 梯度与 EMA | 梯度范数上限 1.0，EMA decay 0.99，只在实际 Adam step 后更新 |

整波一次更新时，反传开始前的新旧策略权重一致，方向性 KL 掩码一般很少触发。更新幅度依靠学习率、梯度范数上限和受限的可训练范围控制，更新后的条件 KL 单独记录。跨卡没有有效 Actor 梯度时跳过 Adam 和 EMA。

## 06 · 系统架构与模块契约

| 角色 | 责任 | 校验 |
| --- | --- | --- |
| Coordinator | 分层选取场景，组织采集与学习，维护全局更新游标 | 等待发布收据后推进下一波 |
| 推理服务 | 产生联合 latent 和最终 qpos，返回动作及两条去噪记录 | 验证采集权重、时钟、随机流和有效支持 |
| 模拟器 | 执行动作前缀，保存实际步数、物理 qpos 与任务结果 | 区分任务失败、动作上限与基础设施超时 |
| Learner | 同状态重算行为概率，分批更新 Actor，独立拟合 Critic | 检查 FP32 转移、跨卡归约、梯度和权重重载 |
| Tracker | 维护一个实验的全局步数和指标语义 | 记录环境成功率、采集和优化各阶段指标 |

每个训练动作块记录两条顺序固定的去噪转移。每条保存完整的 FP32 联合输入 latent、448 个实际采样值、旧均值、旧逐坐标 log-prob 和实际时钟。两个转移共用环境条件、动作掩码和回合身份。保留完整输入 latent 可以在重算时复现视频和动作之间的条件耦合。

采集策略版本在同一波保持固定。Learner 从同一版本起步，在第一次优化前按有效坐标重算 log-prob。**整波最大绝对误差超过 1e−3 时拒收数据**，同时记录块平均误差。这项检查验证数据与执行路径的一致性。 [verl](https://github.com/verl-project/verl) · [RLinf](https://github.com/RLinf/RLinf)

## 07 · 数据、配置与断点续跑

### 挂杯与多任务场景

双步挂杯方案使用同一个单任务场景池，每波采集 **180** 个回合，干净与随机化场景各 90 个。任务表现按每波的 `env/success_once` 统计。

RoboTwin 多任务配方还使用 Pass@2 难度分层。下表记录该配方的采集预算。

同一 36k 策略对候选场景运行两次。两次均失败为 hard，一次成功为 medium，两次均成功单列。用于训练分层的有标签场景共 **8,065** 个，其中 hard 328 个、medium 657 个、两次均成功 7,080 个。

| 每波采集 | Clean | Randomized | 合计 |
| --- | --- | --- | --- |
| Medium | 64 | 64 | 128 |
| Hard | 64 | 64 | 128 |
| 合计 | 128 | 128 | 256 |

训练采样随机流按波次固定。回合最多执行 **768 个物理动作**，并遵守更短的任务原生上限。

### 保存与恢复

| 阶段 | 协议 |
| --- | --- |
| 在线采集 | 挂杯第一波用 40k EMA，之后按已验证 checkpoint 的 regular 权重采集 |
| 保存里程碑 | 按全局更新步数每十步保存 |
| 原子发布 | 保存模型、EMA、Critic、各 rank 优化器与 RNG，重载两套策略权重，并写发布收据 |
| 断点恢复 | 验证配置、策略版本、采样与记录 schema、随机状态和数据游标，避免为同一封存波次重复发布改动 |

历史单步或末端加噪记录可提供相同真实观测作为诊断输入。双 SDE 的训练转移由新采样器生成并封存，恢复时按对应的 sampler contract 与 schema 验证。

## 08 · 挂杯实测与数值验证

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
    <span class="result-method">GRPO <span>4.83 GPU hours · 12 steps</span></span>
    <strong class="result-rate">80% <span class="result-gain">(+32 pp)</span></strong>
    <span class="result-count">144 / 180 · C2C 81 / 92 · C2R 63 / 88</span>
  </div>
  <div class="result-card">
    <span class="result-method">PPO <span>7.91 GPU hours · 6 steps</span></span>
    <strong class="result-rate">74% <span class="result-gain">(+26 pp)</span></strong>
    <span class="result-count">133 / 180 · C2C 71 / 90 · C2R 62 / 90</span>
  </div>
</div>

上方成绩来自早期单步去噪实验。双步去噪方案的早期数值验证见本节末尾。

### 早期 GRPO、PPO 与双步去噪方案

三套做法都用关节位置控制，生成 48 步动作并最多执行前 32 步。每个动作块沿 10 步去噪链生成，未选作 SDE 的位置走 Euler ODE。表中去噪索引从 0 开始。

| 项目 | 当时的 GRPO | 当时的 PPO | 双步去噪方案 |
| --- | --- | --- | --- |
| Actor 初始权重 | 40k SFT EMA | 40k SFT EMA | 40k SFT EMA |
| 每波采样 | 同一场景池中取 45 个场景，各用 4 个不同的 policy seed，共 180 回合 | 同一场景池的 180 个场景，各执行 1 次 | 180 个场景各执行 1 次 |
| **随机转移** | 每个动作块在索引 1、2、3、4 中随机抽 1 步做 SDE，噪声系数 0.5 | 每个动作块同样随机抽 1 步做 SDE，噪声系数 0.5 | 每个动作块固定在索引 2、4 做 2 次 SDE，噪声系数 0.419 |
| **Ratio** | Token-level。每个动作时刻先对 14 个 qpos 坐标的 log-prob 差求和，再取指数。一个动作块有 32 个 ratio | Action-level。和 GRPO 一样，14 个坐标求和，每个动作时刻一个 ratio | 每个 SDE 步先对该步的 32×14 个有效坐标取平均，再取指数。一个动作块有 2 个 ratio |
| **Clip 与 KL** | 每个 token 的裁剪区间为 `[0.8, 1.2]`。更新后整波条件 KL 均值与单块最大值分别受 0.02 和 0.2 限制，超限时降学习率重试 | 每个动作的裁剪区间为 `[0.8, 1.2]`。更新后使用同样的 KL 阈值，超限时拒绝发布 | 关闭 ratio clip。每个 SDE 步的平均坐标 KL 达到 `0.02 / 448` 且优势与 log ratio 同号时，屏蔽该步的 loss。更新后 KL 用于观测 |
| 奖励与优势 | 同场景 4 条回合的 0/1 成功奖励组内标准化，全成或全败时优势为零 | 成功回合末块得 +1，按动作块计算 GAE，`γ=.99, λ=.95` | 同样按块算 GAE。两个 SDE 步共用块优势，索引 2 的权重为 0.99，索引 4 为 1 |
| Actor 更新范围 | 共享 Generator、时间分支和动作桥。视频 FM 关闭 | 共享 Generator、时间分支和动作桥。视频 FM 关闭 | 只更新 `llm2action`。实时投影只用于两次 SDE 的执行前缀，其他转移与坐标沿用冻结投影。视频 FM 关闭 |
| Critic | 无 Critic | 预拟合 Critic 与 Actor 在同一波联合更新 | 冻结位置价值先验加在线残差。Critic 用折扣回报独立拟合 4 遍 |
| 每波 Actor 优化 | 整波累积后 1 次 Adam，学习率 `2.8e−6` | 整波累积后 1 次 Adam，学习率 `2.8e−6` | 整波累积后 1 次 Adam，学习率 `1.4e−6` |

旧方案的 surrogate 取 `r × A` 和 `clip(r, 0.8, 1.2) × A` 中较小的一项。这里的 clip 和优化器的梯度范数裁剪是两项独立设置。 [GRPO](https://arxiv.org/abs/2402.03300) · [PPO](https://arxiv.org/abs/1707.06347) · [Flow-DPPO](https://arxiv.org/html/2606.11025v2#S3.SS3)

### 双步去噪的设计取舍

- **更新后拒绝会中断整波训练。** 另一个全局 minibatch 为 512 的 GRPO 试验在第 12 波降学习率重试后，单块最大条件 KL 仍约为 0.203，高于 0.2 的发布阈值。该步未发布。后续 chunk-level GRPO 关闭了硬拒绝，前四波在线 C2R 从 62/92 到 32/88，采样的场景子集随波次变化。
- **单步评分覆盖不了共享权重带来的所有变化。** 旧 Actor 更新共享 Generator，可以同时改变没有记录概率的确定性去噪步。双步方案仅训练 `llm2action`，只在去噪索引 2、4 的关节动作执行前缀使用实时投影并评分。其余转移沿用冻结投影，保留视频与动作的联合生成。
- **把策略约束放在更新目标里。** 旧方案整波只做一次 Adam 时，第一次反传前新旧权重一致，ratio clip 很少触发。双步方案每波仍更新一次，收窄可训练范围并降低学习率。方向性 KL 掩码在目标内按转移计算，更新后保留条件 KL 日志。
- **改进价值估计从哪里起步。** 方案拟用冻结的早期 PPO 位置价值先验提供初始估值，由独立 MLP 学习残差。

### 在线训练指标

| 问题 | 指标 |
| --- | --- |
| 采得是否正确 | 两步转移记录齐全，逐坐标重算最大绝对误差、块平均误差、实际执行长度 |
| 优化是否生效 | Learner 记录 ratio、每坐标与联合 KL、Actor 梯度及实际 Adam 次数。跟踪器的 `train/actor/flow_dppo_*` 包括掩码比例、阈值与 minibatch 计数。Critic 查看回报拟合误差及 explained variance |
| 任务表现如何 | `env/success_once`，即该波实际达到任务目标的回合占比。可按 clean、randomized 和任务分组查看 |

`training/global_step` 表示完成的全局更新。每条 `env/success_once` 与训练日志中该步的采样波对应。

### 早期实现的数值验证（2026 年 11 月 30 日）

| 检查 | 观察结果 |
| --- | --- |
| CPU 回归 | 62 项针对性检查通过，包含双进程 Gloo；一项旧配置 fixture 在两个版本中均失败，已从该组重跑排除 |
| Learner 回放 | 逐坐标 log-prob 重算最大绝对误差 `4.76837e−7` |
| Actor 反传 | 梯度范数 `0.181693`，仅 `llm2action` 收到梯度 |
| Critic 输入 | 捕获 5,646 维观测特征，换去噪种子后逐元素一致；learner 再加两个动作预算时钟 |

## 09 · 从初版到双 SDE

| 阶段 | 做法 | 促成的设计变化 |
| --- | --- | --- |
| 初版联合优化 | 共享 Generator 接受动作 PPO 与成功视频 FM，曾设计隐藏特征 KL 和有界视频 latent 奖励 | 这些目标适合单独消融。新版先固定生成主体，保留任务成功奖励以对齐归因 |
| 单步混合采样 | 每块从前半段随机选一处 SDE，旧 `chunk_level` 将 448 坐标 log-prob 求和，Actor 可更新共享 Generator | 只记录一个条件高斯时，共享权重仍可改变其它积分步。整波只做一次 Adam 更新时，clip 在该次反传前几乎不生效 |
| 末端加噪尝试 | 在最终动作前缀上独立加噪以直接评分 | 同一批场景训练前成功数从旧版本的 119/256 到 56/256。采样器和随机流同时改变，这组观察用于排查基线行为，未单独估计加噪的因果效应 |
| 双 SDE | 在两个中段位置采样，限制可学习输出支持，用冻结末段继续去噪 | 逐步评分可以覆盖全部可学习随机转移，保留模型自身的联合生成和原生动作执行链 |

旧版视频重构奖励曾在任务奖励上叠加有界 latent 误差，成功视频分支也曾尝试用 FM 和配对隐藏特征约束。机器人 DPPO 在 Can 和 Square 上比较过末端加噪和逐步探索，采用逐步探索的策略收敛更快。 [DPPO 多步探索消融](https://arxiv.org/html/2409.00588v3#A3.SS7) · [WAM-RL](https://arxiv.org/abs/2606.17906)

## 10 · 方法对比与参考文献

### 比较同一个训练单位

| 维度 | 机器人 DPPO | Flow-DPPO 公开 SD3.5 配方 | GoalWAM 双步方案 |
| --- | --- | --- | --- |
| 奖励与优势 | 机器人环境奖励、观测 Critic 与 GAE | 完成图像后评分，计算同 prompt 的 GRPO 组优势 | 回合成功末块 +1、块级 Critic 和 GAE |
| 随机转移 | Can／Square 状态版 DDPM 20 步，训练后 10 步 | 10 步中前半程随机 3 次 Flow-SDE | 同一 10 步混合链，固定 2、4 两步 |
| ratio 归约 | 先截断逐坐标 log-prob，再对执行前缀的时间和坐标取平均 | 先在 latent 坐标平均 log-prob，再算逐步 ratio | 每步在计划执行前缀的 448 个 qpos 坐标平均 log-prob 差 |
| 策略约束 | 随去噪位置变化的 PPO clip，Can／Square 从 0.001 到 0.01；公开配方用近似 KL 提前结束内循环 | 等方差高斯的逐坐标平均 KL 掩码，δ=1e−5；reference KL 可选，配方 β=0 | 方向性平均 KL 掩码，δ≈4.4643e−5；β=0 |
| Actor 学习率与范围 | Can／Square 1e−4，后段去噪网络 | 3e−4，SD3.5 LoRA rank 32、alpha 64 | 1.4e−6，仅两步 qpos 输出投影 |
| Critic 与折扣 | LR 1e−3，warmup 两轮；环境 γ=.999、λ=.95，去噪 γ=.99 | 图像配方没有 Critic 或 GAE | LR 1.1e−4，冻结位置价值先验加在线残差；环境 γ=.99、λ=.95，去噪 γ=.99 |
| 每波数据与优化 | 50 并行环境；Can／Square 每环境每波 300／400 块，minibatch 7,500／10,000 个内层转移，10 遍 | 48×16 图像，两个不重叠 optimizer minibatches，每波遍历一遍 | 挂杯 180 回合，整波累积梯度，Actor 每波更新一次 |

表中机器人 DPPO 以公开的 RoboMimic Can／Square 状态配方为准。采样与评分的标准差下限都是 0.1，逐坐标 log-prob 截到 `[-5, 2]`。Critic 拟合 GAE 加旧值。该配方设 `target_kl=1`，近似 KL 超限时结束剩余内循环，已执行的更新保留。论文对视觉输入和真机部署另有配置。 [ICLR 2025 论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/c0749c39aaff9e9e4c91f7118bf21b1e-Paper-Conference.pdf) · [Can 配方](https://github.com/irom-princeton/dppo/blob/main/cfg/robomimic/finetune/can/ft_ppo_diffusion_mlp.yaml) · [Square 配方](https://github.com/irom-princeton/dppo/blob/main/cfg/robomimic/finetune/square/ft_ppo_diffusion_mlp.yaml) · [公开 loss](https://github.com/irom-princeton/dppo/blob/main/model/diffusion/diffusion_ppo.py#L79-L161) · [采集与学习](https://github.com/irom-princeton/dppo/blob/main/agent/finetune/train_ppo_diffusion_agent.py#L237-L362)

Flow-DPPO 论文主实验用 64×16 张图像、噪声系数 .8，报告的掩码阈值为 Flow-SDE `1e−7`、CPS `1e−6`。CPS 的转移方差公式不同。公开 SD3.5 配方用 48×16 张图像、8 卡和 `eta=.7`，阈值见上表。参考模型 KL 与相对本波旧策略的 KL 掩码可以独立设置。阈值和学习率随各自模型及归约尺度解释。 [Flow-DPPO 论文与附录 F](https://arxiv.org/html/2606.11025v2#A6) · [NeurIPS 2026 会议目录](https://neurips.cc/Downloads/2026#:~:text=Flow%2DDPPO) · [UniRL SD3.5 配方](https://github.com/Tencent-Hunyuan/UniRL/blob/main/examples/diffusion/sd3/sd3_flowdppo.yaml) · [SDE 核与概率归约](https://github.com/Tencent-Hunyuan/UniRL/blob/main/unirl/sde/kernels.py#L136-L188)

### 方法依据

- **策略优化与优势估计。** PPO 提供基于重要性比率的 surrogate，GAE 用价值残差估计环境优势。 [PPO](https://arxiv.org/abs/1707.06347) · [GAE](https://arxiv.org/abs/1506.02438)
- **速度场生成与随机采样。** Flow Matching 和 Rectified Flow 给出速度回归和 ODE 生成形式，Flow-GRPO 及 π_RL 提供在生成链上安排随机转移并做策略优化的实例。 [Flow Matching](https://arxiv.org/abs/2210.02747) · [Rectified Flow](https://arxiv.org/abs/2209.03003) · [Flow-GRPO](https://arxiv.org/abs/2505.05470) · [π_RL](https://arxiv.org/abs/2510.25889)
- **视频与世界动作模型。** Wan 提供视觉 latent 建模背景，WAM-RL 提供世界动作模型中在线学习视频与动作的研究对照。GoalWAM 此版仍联合生成，优化目标集中于任务成功。 [Wan](https://arxiv.org/abs/2503.20314) · [WAM-RL](https://arxiv.org/abs/2606.17906)
