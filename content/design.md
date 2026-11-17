## 01 · 方案概览

GoalWAM-RL 在同一份 Generator 上交替进行动作策略优化与成功视频学习。输入包括任务指令、当前及可选历史 RGB、目标 RGB 和49维实测状态。冻结的 Reasoner 与 Wan VAE 提供条件表示；Generator 联合预测未来视频和48步动作，每次最多执行前32步后重新观测。

**每一轮都使用成功和失败轨迹进行 PPO；只有真实成功轨迹进入视频 flow matching 和隐藏特征 KL。** 失败轨迹仍能通过 PPO 改变共享 Generator，因此“失败不更新视频”仅指不执行该回合的视频辅助目标，不表示视频预测能力完全不受影响。

| 对照版本 | 动作 PPO 的环境奖励 | 成功视频辅助目标 |
| --- | --- | --- |
| A · 基础方案 | 终止任务成功奖励 | 视频 FM + 初始 SFT 隐藏特征 KL |
| B · 加入 latent reward | 终止任务成功奖励 − 有界 latent 重构惩罚 | 与 A 相同 |

当前训练配置对应 B。A 可通过将 latent episode budget 设为0构造；**这里列出的是消融定义，不代表 A/B 对照实验已经完成**。组合方案的有效性需要固定评估、多个随机种子和独立消融验证，不能由引用论文或数值测试直接推出。

## 02 · 一条完整的训练链路

保留“条件 → 采样 → 执行与记录 → PPO → 成功分支视频学习”的拓扑。选择上方按钮可突出对应路径；下方文字提供无需交互的完整说明。

<!-- ARCHITECTURE -->

1. **构造条件**：指令进入冻结 Reasoner；RGB 经冻结 Wan VAE 编码。目标角色添加 goal embedding，当前、历史和目标条件保持干净。
2. **联合生成**：当前 regular 权重产生动作／视频速度。采集视频走 Euler ODE；动作只在一个指定的内层步使用高斯 SDE，其余步走 ODE。
3. **执行与观测**：完成10步去噪后输出48步动作，仿真最多执行前32步。记录真实执行长度、未来 RGB、任务成功判定和本次 SDE 转移。
4. **动作更新**：按动作 chunk 构造奖励、critic 回报目标和 GAE，使用所有完整轨迹执行 PPO。采样旧策略在整轮内冻结，下一轮才使用发布后的新策略。
5. **成功视频更新**：每条有合法视频前缀的成功轨迹均匀抽取一个 chunk，优化同一 Generator 的视频 FM 与特征 KL；失败轨迹不参与该目标。
6. **发布与评估**：保存完整训练状态，独立加载 regular 和 EMA 两套权重验证，随后才推进下一轮。独立评估使用 EMA、10步原生 UniPC。

## 03 · 采样与概率：我们到底在优化什么

### 10步混合采样

当前采集契约为 `goalwam.hybrid_action_sde.early_half.v1`：10步、shift=2、guidance=1、noise level=0.5。按从噪声到数据的时钟，在零基索引 **1、2、3、4** 中均匀抽一个动作 SDE 步；索引0及5–9为 ODE。视频在所有步骤均为 ODE，但可能通过联合模型受动作随机性影响，不能声称混合采样下视频输出完全确定。

<!-- EXPLORER -->

随机转移保存步号、t、Δt、步前 latent、步后 latent、有效动作掩码、Gaussian mean 和 logprob。概率只在有效动作维度上计算；干净状态、padding 和视频不进入动作概率密度。模型使用 BF16；Gaussian 参数及 logprob 路径使用 FP32，部分统计归约使用 FP64。

**重要边界：PPO 使用的是一个内层高斯转移的条件概率，不是最终机器人命令的可计算边缘概率。** 这是一种明确的 conditional-transition surrogate。动作后处理、夹爪离散化和仅执行前缀后，不存在这里已证明的最终命令精确 likelihood。选择 SDE 步的分布固定时，其选择概率在新旧策略条件比值中抵消。

π_RL 的混合 ODE/SDE 思路与 Flow-GRPO 的随机转移构造提供方法依据；早期窗口属于本实现的具体策略契约。改变窗口会改变采样策略，不能声称保持旧策略整体分布不变，也不能用连续时间边缘分布论证代替离散实现验证。[π_RL](https://arxiv.org/abs/2510.25889)、[Flow-GRPO](https://arxiv.org/abs/2505.05470)、[TempFlow-GRPO](https://arxiv.org/abs/2508.04324)。

### 三种策略数值必须分开

| 对象 | 含义 | 用途 |
| --- | --- | --- |
| sampled behavior | 在线采集实际记录的旧策略概率 | 保存真实采样 provenance |
| canonical old | learner 数值路径下的冻结旧策略 | PPO 概率比的分母 |
| current actor | 正在优化的当前策略 | PPO 概率比的分子 |

```text
ρ = exp(log p_current − log p_canonical_old)
w = exp(log p_canonical_old − log p_behavior)   # detached
L_policy = − E[ w · min(ρ Â, clip(ρ, 1−ε, 1+ε) Â) ]
```

不能把采集 logprob 改写成重算值来制造 ratio=1。采样／重算 Gaussian KL、有效样本比例和重要性权重分别受数值验收控制。必要时同步拆小 microbatch，保留全部数据并维持跨卡全局样本均值；单样本仍不满足契约时明确失败。

## 04 · 两层奖励与成功视频目标

### 有界的 latent reward

一条回合有 T 个实际动作 chunk，S 是仿真成功判定。当前奖励为：

```text
r_t = S · 1[t 是最后一个 chunk]
      − (β / T) · observed_t · clip(latent_MSE_t / scale, 0, 1)

β = 0.05，scale = 1.0；基础方案 A 使用 β = 0。
```

latent MSE 比较模型想象的未来视频 latent 与冻结 Wan VAE 编码的实际未来，排除干净的第一帧。**整条回合的惩罚最多0.05**：成功回报在[0.95, 1]，失败回报在[−0.05, 0]。这是未折扣总奖励的界；GAE 使用 γ=0.99、λ=0.95，并不使它成为无偏的最终成功率估计。

该设计借鉴 WAM-RL 的重构信号，但**“任务奖励 + 小权重 Wan latent 惩罚”是 GoalWAM 的组合选择**。它不是 WAM-RL 已验证的像素 MSE 结论，也不是 potential-based shaping；即使奖励幅度有界，也不能证明最优策略不变。[WAM-RL](https://arxiv.org/abs/2606.17906)。

<!-- REWARD -->

### 只监督真实有效的未来

每执行4个动作捕获一帧，最多保存8个未来帧。视频编码使用满足 Wan 时序结构的真实前缀：4–7张未来观测使用“当前帧 + 前4张”，8张使用“当前帧 + 8张”。实际执行少于16步的尾段不进入视频重构；其余未构成完整组的尾帧保留时间戳，但不污染有效目标。

缺失本应存在的观测是数据错误，不能当成零误差。仿真在成功终止时若跳过常规观测，只允许补读**当前真实终止步**上本来就该捕获的图像；不执行额外动作，不复制旧帧，不补造历史。

### 成功视频 FM + 隐藏特征 KL

```text
L_aux = 10 · L_video_FM + 0.01 · L_feature_KL
L_feature_KL = KL( N(z_current, Σ_current) || N(z_SFT, Σ_SFT) )
```

z 是原生 Generator 的 noisy-video token 隐藏状态，不是输出速度均值。当前与参考网络共享噪声、时间步和条件；参考网络固定为初始 SFT。参考协方差在第一次有成功视频的波次对全局选中样本校准后冻结；当前统计用 EMA，variance floor=1e−4。协方差是 detached 估计，梯度通过当前配对特征均值传播。上述统计方案是本实现选择，需单独消融评估。

视频训练的未来动作通道全部无效并置零，避免把模型自己预测的动作当作实测监督；当前干净状态仍然保留。全局没有成功有效视频时，跳过整个视频优化步骤。局部空成功 rank 仅为 FSDP 对齐执行零权重 dummy，不贡献损失或协方差。

## 05 · 参数、critic 与优化边界

| 模块 | PPO 阶段 | 成功视频阶段 |
| --- | --- | --- |
| Reasoner、Wan VAE | 冻结 | 冻结 |
| Generator `moe_gen`、`time_embedder` | 更新 | 更新同一份参数 |
| `action2llm`、`llm2action`、`action_modality_embed` | 更新 | 无梯度，不更新 |
| `vae2llm`、`llm2vae`、`goal_vision_embed` | 无梯度，不更新 | 更新 |
| critic value head | 更新，输入特征 detach | 不更新 |
| 初始 SFT reference | 冻结 | 冻结 |

critic 读取样本级 pooled hidden features、49维状态、49维有效掩码和时间信息，经两层256维 tanh MLP 输出标量。GAE 以动作 chunk 为外层宏步。价值头估计后续回报，**不负责生成任务成功奖励**。

PPO clip ε=0.2 改变 surrogate 目标的激励，**不是把所有概率比硬截在[0.8, 1.2]，也不是更新幅度的数学保证**。额外使用 target KL=0.02：候选 minibatch 超阈值时丢弃该候选梯度并提前结束。梯度裁剪阈值为1，采用 FP32 master AdamW；不添加未实现的 entropy bonus 或 value clipping。

模型权重 EMA decay=0.99，在每次实际 PPO／视频 optimizer step 后更新；它与特征协方差 EMA 是不同状态。采集用 regular，固定评估用 EMA，所以训练采集成功率不能直接当作相同条件下的评估成功率。[PPO](https://arxiv.org/abs/1707.06347)、[GAE](https://arxiv.org/abs/1506.02438)。

## 06 · 系统架构与模块契约

| 角色 | 责任 | 对外契约 |
| --- | --- | --- |
| coordinator | 选取场景、组织 rollout／learn／eval、检查发布状态 | 单写者锁；只有 verified checkpoint 才推进消费游标 |
| node worker | 监督节点上的子任务，输出真实日志、心跳和收据 | 任务绑定 worker session、配置指纹和 task ID；完成任务不重复执行 |
| rollout service | 条件处理、混合采样、保存转移、接收真实未来 | policy version 和 sampler contract 固定；不同 session 的未来不能串线 |
| simulator | 执行动作前缀、按动作时钟捕图、判定成功 | 场景／seed／指令绑定；明确实际执行长度和基础设施错误 |
| learner | PPO、critic、成功视频辅助目标、EMA、保存 | 分别归一化全部动作 transition 与真实成功 episode；数据版本隔离 |
| evaluator | 独立固定场景评估，聚合奖励分解 | 不进入训练 manifest；不得复制训练 reward 作为 eval |
| tracker | 由 coordinator 独占 SwanLab run | learner 只提交文件；指标在检查点重载验证后上传 |

职责划分参考 [verl](https://github.com/verl-project/verl) 的 actor／rollout／reference 与单一 Tracking，以及 [RLinf](https://github.com/RLinf/RLinf) 的具身环境／推理／训练边界；不宣称直接移植了它们的运行时。

默认同时申请训练与仿真资源，仿真准备与策略加载重叠。当前部署规模为2个训练／推理节点和2个仿真节点，每节点8张卡，仿真每卡4个 worker。训练与推理复用节点，阶段之间存在加载、清理和通信开销，不能只用 PPO kernel 时间估计完整 step。

## 07 · 数据、配置与断点续跑

### 在线场景协议

当前使用10,000个固定仿真场景：50个任务 × clean／randomized 两种配置 × 每组100个 seed。每组保留最小 seed 的1个场景作为测试，共100个；其余9,900个进入训练。训练按 `seed + epoch` 打乱，跨遍历边界的一波内避免重复 case。

**这不是离线 SFT `train_path`／`eval_path` 的数据划分。** 在线 PPO 数据和成功视频都来自当前策略实际交互。固定测试集覆盖每个任务与配置，但每组只有一个 seed，不能证明组内随机性已充分覆盖；测试过程中不自动扩充训练数据。

### 当前配置快照

| 配置 | 值与单位 |
| --- | --- |
| `actor.global_batch_size` | 256条完整 episode／rollout wave |
| `actor.ppo_mini_batch_size` | 256条动作 transition／optimizer minibatch |
| `actor.micro_batch_size` | 每张卡单次计算最多16条 transition |
| `actor.ppo_epochs` | 2，可被 KL 条件提前结束 |
| Generator／视频模块 LR | 1e−6 |
| 动作模块 LR | 5e−6 |
| critic LR | 1e−4 |
| γ／GAE λ | 0.99／0.95 |
| rollout／eval | regular + hybrid Euler／EMA + UniPC，均为10步 |
| 评估频率 | 每10个完成更新；初始策略先评估 |
| 检查点 | 每轮保存完整状态；每10步为保留里程碑 |

16是 microbatch 上限。尾批、不同 rank 的数据量和数值回退可使实际大小变化；梯度仍按全局 minibatch 样本数归一化，不因此改变256条 episode 的采集预算。

### 恢复的原子边界

每轮保存模型、真实 EMA、critic、各 rank 优化器／master state、特征统计、Python／NumPy／Torch／CUDA RNG、配置指纹和数据 manifest。只有 bundle 完整且 regular、EMA 两套权重都通过独立重载，才写入发布收据。恢复时验证 world size、采样契约和配置；不通过重写日志游标假装更新已完成。

已封存但尚未消费的 rollout 可在相同 behavior checkpoint 下继续学习；已发布的更新不重复消费。未完成尝试保留诊断记录，不能伪装成完成。保留策略的“评估里程碑”和恢复所需的最新 checkpoint 是不同约束；清理训练资产需要独立审查，不由指标页面触发。

## 08 · 指标与验证状态

| 模块 | 日常必要指标 | 解释 |
| --- | --- | --- |
| eval | success rate、episode return、latent penalty | 固定测试效果优先，reward 分解用于检查 shaping |
| rollout | 采集进度、训练成功率、transition 数 | 不同波次场景不同，曲线波动不能单独证明退化或提升 |
| train/actor | policy loss、平均 K1 KL、clipped ratio、clip fraction、gradient norm、LR | 主 KL 是 mean(logp_old−logp_current)；提前停止 K3 最大值单列为隐藏诊断 |
| train/critic | value loss、explained variance、values／returns mean、LR | 价值拟合质量；reward 并不是 critic 打分；未启用 value clipping 时不造假零值 |
| train/video | video FM、feature KL、真实监督量 | 成功视频辅助目标；latent MSE 与环境扣分另外记录 |
| correctness | 数值 KL、有效样本比例、有效监督覆盖与缺失 | 采样重算一致性及真实未来完整性 |
| env / eval | success_once、return、真实 episode length、latent penalty | 成功率、完整回报与实际执行步数；不以 chunk 数乘32冒充长度 |
| time | 完整 step／rollout／学习／保存／重载／评估耗时 | 明确每阶段计时边界，不把 learner 时间叫作完整 step |
| perf | episode 吞吐、模型 token 吞吐、显存、实际节点 GPU | 单位和节点身份明确；MFU 未标定时不上传伪造值 |

新的上传契约使用 RLinf 风格分组。`train/actor/clipped_ratio` 是裁剪后概率比的均值，不是裁剪比例；平均 K1 KL 允许有限样本负值，原先 K3 最大值不改名冒充平均值。`train/loss` 仅表示 PPO 阶段实际加权目标，不与视频阶段任意相加。旧实验缺少的指标不回填伪造历史。

数值门槛：采样重算 Gaussian KL≤0.01，有效样本比例≥0.90，canonical-old／behavior 权重≤4。有效 latent 监督覆盖率应为1、应有但缺失的记录应为0；正常短尾不计作监督缺失。`count_1–16` 是小批次大小的直方图，只保留本地排障记录。

**追踪修复状态：源码已实现并验证，下次启动生效。** 协调器在策略就绪前打开同一 run；learner 不初始化 SDK，避免子进程正常结束时把整次实验标为完成。GPU 从实际角色／节点每30秒采样；过期、缺失、旧 session 数据明确标为不可用。当前正在运行的不可变快照不会自动获得这些改动。

MFU 尚未启用。仓库有 OmniMoT FLOPs 公式基础，但还需完成该 RL 多路径的分阶段记账并核实实际 GPU 的 BF16 理论峰值。GPU utilization 不能当作 MFU，未知值也不能写成0。[verl FLOPs 估算器](https://github.com/verl-project/verl/blob/main/verl/utils/flops_counter.py)。

### 验证层级

| 层级 | 已有依据 | 尚不能据此声称 |
| --- | --- | --- |
| P0 · 训练正确性 | 全局样本归一化、有效未来掩码、版本隔离的合成与回归检查 | 实际任务成功率提高 |
| P1 · 策略契约 | 实际模型重算、数值门槛、真实保存重载与连续更新记录 | 内层 surrogate 等于最终命令的精确 likelihood |
| P2 · 辅助目标 | 成功视频选择、隐藏特征和协方差恢复、无成功路径检查 | FM／KL 的独立收益或最佳系数 |
| P3 · 生命周期 | 单入口、EMA、任务收据和原子恢复；追踪修复相关回归已通过 | 新追踪逻辑已部署到仍在运行的旧快照 |

这些是工程验证，不是完整学术实验。仍需完成多轮更新后独立评估、跨 seed 稳定性、A/B 消融，以及模型适配的 MFU 标定。本页不发布未经整理的实时训练数字，也不承诺指标单调上升。

### 工程性能与生命周期

性能实现参考 [RLinf 的常驻 worker 与环境预取流程](https://github.com/RLinf/RLinf/blob/main/rlinf/runners/embodied_runner.py)，继续保持同步策略版本边界。

| 模块 | 当前实现 | 验收边界 |
| --- | --- | --- |
| 检查点 | 各 rank 在写入完成后并行计算自身状态的 SHA256，再集中发布完整收据 | 保留完整校验覆盖与原子发布，不把合成摘要加速当作生产吞吐 |
| 仿真 | 复用严格绑定的真实 warmup 凭据；原生 worker 跨轮常驻 | session、GPU、驱动、镜像、源码和观测契约必须一致；初始 RGB／状态校验保持严格 |
| 环境准备 | 可与 learner 更新重叠，按已封存训练轨迹的实测耗时调度 | 第一条策略 RPC 等待新权重确认；不改变场景、seed、任务步数上限，也不使用测试集拟合调度成本 |
| Learner | 保留模型、critic、优化器、EMA、统计和已保存 RNG | 两进程分片验证中，与保存后重载的第二轮模型及训练状态逐位一致；组合显存峰值仍需生产验收 |
| 推理 | 常驻服务执行 regular／EMA 权重切换，默认单请求加精确单帧 VAE／token 缓存 | 真实观测的冷／热路径与权重切换对照均逐位一致，切换后清空缓存 |

批处理与编译分别进行数值准入。已测的单请求缓存和编译路径动作、logprob 与 KL 差异均为0；batch=2 的归一化动作差异约0.0081，超过0.002门槛，因而保持关闭，没有放宽门槛。编译路径还受具体请求形状、权重和运行时凭据约束，当前不能与融合参数下的原地权重重载混用。

**默认入口的源码已经更新；仍在运行的旧快照不会自动切换。** 跨轮原生 GPU 复用、训练与推理同时驻留的显存峰值及完整 step 提速，还需要在新快照实际运行后验收。这些工程优化没有改变 PPO、成功视频 FM、特征 KL 或 latent reward 的定义。

## 09 · 从初版设计到当前实现

| 初版表述 | 当前维护后的精确定义 |
| --- | --- |
| “clip 限制更新幅度” | clip 修改 surrogate；再配合 KL 监控和提前停止，不作硬保证 |
| “视频10步保持 UniPC” | 采集视频为 Euler ODE；独立 EMA 评估为原生 UniPC |
| “10步里随机一步 SDE” | 当前固定版本仅从零基1–4抽一步，0和5–9为 ODE |
| “失败不更新视频” | 失败不执行视频辅助目标；共享 Generator 仍被 PPO 更新 |
| “latent 误差就是论文的奖励” | Wan latent + 小预算任务 shaping 是本实现适配，需独立验证 |
| “视频 KL” | 是配对隐藏特征的 Gaussian KL，不是生成速度的 L2 或输出动作 KL |
| “train／eval 数据” | 当前10,000在线场景的9,900／100划分，不沿用离线 SFT 划分 |
| “同一 run id” | 还必须只有一个生命周期 owner，不能让每个 learner 各自 finish |

### 更新规则

维护 `content/design.md` 作为正文源；图结构与交互分别位于 `_includes/` 和 `assets/site.js`。修改后构建、检查链接与产物，再提交至 main。本文的参数以审阅日期的配置快照为准，不声称自动同步每个在跑作业。

审阅时应对照实现中的 `configs/rl_robotwin.yaml`、`rl/ALGORITHM.md`、`rl/ppo_math.py`、`docs/rl-video.md`、`rl/learner_v2.py` 与 `rl/coordinator_v2.py`。这里只公开经过整理的设计，不包含集群地址、账号凭据、训练数据、模型权重或内部绝对路径。

## 10 · 方法依据与参考文献

以下工作提供不同组件的方法依据，**没有一篇论文完整验证这里的所有组合和超参数**。

| 参考 | 本页采用的依据 | 不能直接外推的部分 |
| --- | --- | --- |
| [PPO · Schulman et al., 2017](https://arxiv.org/abs/1707.06347) | clipped policy surrogate、多 epoch minibatch 优化 | 不是硬概率比约束或单调改进保证 |
| [GAE · Schulman et al., 2016](https://arxiv.org/abs/1506.02438) | 基于价值函数的优势估计 | 不证明本任务的 critic 已充分拟合 |
| [Flow Matching · Lipman et al., 2023](https://arxiv.org/abs/2210.02747) | 条件速度场回归 | 不规定 GoalWAM 的49维状态或目标 embedding |
| [Rectified Flow · Liu et al.](https://arxiv.org/abs/2209.03003) | 速度场驱动的 ODE 生成 | 不保证本混合离散采样器与另一求解器等价 |
| [Score SDE · Song et al., 2021](https://arxiv.org/abs/2011.13456) | 概率流 ODE／SDE 理论背景 | 不直接证明有限步机器人策略分布不变 |
| [Latent Diffusion · Rombach et al., 2022](https://arxiv.org/abs/2112.10752) | 在自编码器潜空间训练生成模型 | 不是 latent reward 有效性的实验依据 |
| [Wan · Wan Team, 2025](https://arxiv.org/abs/2503.20314) / [Wan2.2](https://github.com/Wan-Video/Wan2.2) | 潜变量视频建模与 VAE 实现背景 | GoalWAM 结构和在线训练契约由本实现定义 |
| [Flow-GRPO · Liu et al., 2025](https://arxiv.org/abs/2505.05470) | flow 的随机转移与 RL 优化机制 | 图像实验不能替代机器人实验 |
| [MixGRPO · Li et al., 2025](https://arxiv.org/abs/2507.21802) | 窗口内 SDE／窗口外 ODE 的混合思路 | 不把窗口采样等同于我们的随机单步策略 |
| [TempFlow-GRPO · He et al., 2025](https://arxiv.org/abs/2508.04324) | 随机分支步的位置与时间结构 | 不证明当前早期窗口的任务最优性 |
| [π_RL · Chen et al.](https://arxiv.org/abs/2510.25889) | Flow-SDE、混合采样、PPO 与具身交互 | 本页的共享视频 Generator、latent shaping 并非直接复现 |
| [WAM-RL · Qian et al., 2026](https://arxiv.org/abs/2606.17906) | 在线成功视频学习、特征正则与重构信号 | 不是本文小权重 Wan latent reward 组合的直接验证 |
| [verl](https://github.com/verl-project/verl) / [verl-omni](https://github.com/verl-project/verl-omni) / [RLinf](https://github.com/RLinf/RLinf) | 模块职责、PPO 工程契约与指标组织 | 参考架构不等于复用全部运行时或获得性能保证 |
