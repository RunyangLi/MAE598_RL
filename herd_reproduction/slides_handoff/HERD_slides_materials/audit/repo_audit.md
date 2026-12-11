# HERD 官方代码审计与现代 EvoGym 适配

审计日期：2026-10-26（America/Phoenix）。官方仓库：<https://github.com/drdh/HERD>。按最新任务范围，主 smoke 和等预算 pilot 使用 **ObstacleTraverser-v0（Appendix B.1.8）**；Walker/BridgeWalker 只保留兼容接口。

已真实克隆到 `herd_reproduction/vendor/HERD`，固定提交：

```text
9fbdf8c7c369fe36b685d93fa64dcc2901f21612
2024-08-03T01:55:31+08:00  first commit
```

未安装仓库旧依赖，未编译或初始化 C++ submodule，原仓库工作树未改动。三个未初始化 submodule 为 GLEW、GLFW、pybind11。仓库的 `README.md` 标题对应 **ICLR 2024** 论文《Leveraging Hyperbolic Embeddings for Coarse-to-Fine Robot Design》。本笔记只审计已发布代码与当前适配边界；论文参数另见同目录 `paper_specification.json`。

## 模块与实际算法

| 文件 | 作用及关键位置 |
| --- | --- |
| `examples/run_codesign.py` | 联合形态/控制入口；当前默认环境实际上是 `ObstacleTraverser-v0`，`wh=5`。CLI 包含 seed、threads、train_iters、device_num，但没有 ablation 选择。 |
| `examples/hyperbolic/model.py` | `HyperbolicModel`、`NaiveCEMModel`、KMeans 层级聚类、设计树 BFS、有效性与相似性判定。 |
| `examples/hyperbolic/sarkar.py` | 无训练的 Sarkar 递归嵌入；`scaling=tanh(tau/2)`，二维 embedding。 |
| `examples/hyperbolic/math.py` | Poincaré `expmap0`、`logmap0`、Möbius 运算与 geodesic distance。 |
| `examples/hyperbolic/optimizer.py` | CEM 的 ask/tell、线性标准差衰减、elite 重放与变异。 |
| `examples/transformer_ppo_codesign/transformer/transformerPPOagent.py` | 共享 Transformer actor/critic、component 共享动作、形态解码及 CEM 反馈。 |
| `examples/transformer_ppo_codesign/transformer/{transformer.py,transformermodel.py}` | 先 component 内注意力，再 component 聚合后的跨 component 注意力。 |
| `examples/modular_envs/wrappers/modular_wrapper_codesign.py` | 每 episode 的 design stage、body 替换、固定 25-voxel observation、component cluster 矩阵。 |
| `examples/transformer_ppo_codesign/{ppo.py,envs.py}` | 自定义 PPO、GAE、共享 policy rollout、观测/回报归一化及评估。 |
| `evogym/envs/base.py` | 作者 fork 对 EvoGym 的修改，包括网络动作 **+1**，及不 flatten 的相对质点位置接口。 |

### HyperbolicModel 与树

`model.py:82–126,232–358,369–451`：

- `data_shape=(5,5,5,1)`，设计由每 cell 五种材料的 argmax 得到；latent dimension 为 2。
- 发布代码实际 `all_n_clusters=[1,2,4]`。先把原始 grid 点聚为 4 组，再聚为 2、1 组；逆向解码时由粗到细。
- BFS 从全零 dummy root 开始；root 不参与最近邻解码。节点包含材料网格和 component labels，先验证非空材料连通且至少一个 actuator。
- 实际调用 `tree_generation(...,n_data_points=5_000_000,numberOfChildren=8)`；每 child 最多尝试 `TRIAL_NUM=10`。`HyperbolicModel` 构造函数的 `numberOfChildren=2` 没有传入这里。
- `set_value()` 的材料概率为 `[.25,0,.25,.25,.25]`，即 empty、soft、horizontal actuator、vertical actuator；rigid 的采样概率为零。
- `is_similar()` 实现“父 component 主导材料重叠”的近似约束；不能把它简单描述为严格的每 child 仅改变一个 component。
- 缓存固定写 `data/train.p`、`data/cluster.p`，没有用 grid/seed/层级参数区分，直接复用可能读取不匹配缓存。
- `Z=sarkar(tree,root=0,tau=1.2)`；`Manifold(c=1.2)` 负责 expmap 与最近邻距离。`sarkar()` 还调用全局 `np.random.seed(1234)`。
- `cur_level=1`；解码只允许 `levels<=cur_level` 的 prefix。当评估 CEM mean 对应设计达到当前层级时 `cur_level+=1`。这是代码中显式的粗细层级门控。

几何公式以实际实现为准：`expmap0(u)=tanh(sqrt(c)*||u||)u/(sqrt(c)*||u||)`；`sigma` 在采样时直接乘标准正态，因此 operational 含义是**标准差**。

### CEM

`optimizer.py:3–48` 与 `model.py:178–229`：population=10，标准差初值 .2、终值 .01，在 3000 个训练 iteration 上线性衰减。默认 mean 为零向量。tell 按 fitness 排序，保留最高的一半（5 个）并以其切空间向量均值更新 mean。

发布代码的下一批 ask 不是全部独立的 `N(mean,sigma²I)`：先原样重放 5 个 elites，再对这 5 个 elites 各加一次 Gaussian 噪声；队列耗尽后才直接由 mean 采样。这与论文 Algorithm 1/4 逐批 Gaussian 的文字描述有差别，适配时应明确选择及记录。

### Algorithm 4：HERD w/o C2F

论文 `paper_specification.json` 的 Algorithm 4 是 25×5=125 维 Gaussian scores，逐 cell argmax；**不是**在 HERD 最细叶节点上搜索。

发布代码已经有正确的实现基础：`model.py:21–71` 中 `NaiveCEMModel`，latent dimension=125，`reshape(batch,channel,n_particle).argmax(1)`，components=`arange(25)`，沿用同一个 CEM。`Agent` 中有 `use_naive_cem` 分支，但 `transformerPPOagent.py:292–295` 把它硬编码为 False，把 hyperbolic mode 硬编码为 True；没有直接可用的 ablation CLI。

因此可将 `NaiveCEMModel` 作为 Algorithm 4 的源码依据，给新驱动加显式 `method=herd|without_c2f`。两者应共享同一 controller、PPO、训练步数、episode horizon、初始种子和评估预算，差别限于设计搜索表示与 component grouping。

## Component 共享控制：必须保留

`modular_wrapper_codesign.py:126–150` 定义 `C[k,j]=1/n_k`，当 voxel j 属于 component k；其他值为零。矩阵以 25×25 固定尺寸存放，未使用的 rows 为零。

`transformerPPOagent.py:184–234,598–618`：

1. 共享网络处理所有 voxel 的局部观测，结合 component cluster。
2. 控制均值在 component 层聚合，再广播回 voxel；经过 tanh。
3. 先由 Gaussian 采样，再从每 component 选取**一个**样本，广播给该 component 的全部 voxels。实现不是每 voxel 独立采样。
4. 只有材料 3/4 的 actuator 动作交给模拟器。
5. PPO 的 log-prob 先屏蔽非 actuator，再经 `C @ logp` 平均，最后对 component 求和；不可把广播后的所有 voxel log-prob 直接相加。

Transformer 控制网络虽然配置 `attention_layers=1`，actor/critic 构造时实际传入 `nlayers=attention_layers*2`，故为两层：第一层仅 component 内注意力，第二层做 component 聚合后的跨 component 注意力。Actor/critic 是独立网络，但同一套参数跨所有设计共享；不能为每 body 单独训固定 PPO 来替代。

局部观测为每 voxel 的四个 corner 相对坐标（8 维）+ 五维材料 one-hot + row/col one-hot（5+5），合计 23 维。Walker 的 other 观测为 COM velocity 两维；BridgeWalker 再加 orientation；ObstacleTraverser 加 orientation 和11个 floor readings，合计14维。归一化只作用于 `modular`、`other`，不归一化 masks、cluster、design。

## 与现代 EvoGym 2 的兼容边界

当前项目已安装 Python3.10、PyTorch2.5.1、EvoGym2.0.0、Gymnasium1.0.0。旧仓库要求 Python3.7、gym0.19、numpy1.21.5、torch1.11 等，不应覆盖当前环境，也不应从 vendor 目录启动导致它的 `evogym/` 遮蔽 pip 模拟器。

| 旧 fork 行为 | 最小可靠适配 |
| --- | --- |
| `reset()->obs`、`step()->obs,r,done,info`、`.seed()` | Gymnasium 的 reset seed、5 元 step，分别处理 terminated/truncated。 |
| `BenchmarkBase.step` 在 `base.py:383–390` 对动作 **+1** 再由基类 clip [.6,1.6] | 新 wrapper 显式 `physical_action=clip(component_action+1,.6,1.6)`。现代 pip 任务没有自动 +1。 |
| `get_relative_pos_obs_nof()` | 用现代 `get_relative_pos_obs('robot').reshape(2,-1)`，或直接 object point positions 减 COM。 |
| `.env.world`、`.env.get_*` 透传 | 明确使用 `.unwrapped`，避免新版 wrapper 属性透传限制。 |
| design 后重新构造 env，并又建立一份 BenchmarkBase simulator | 新 wrapper 只保留一个官方 gym.make 环境；换 body 时 close 旧环境，再重建。 |
| `np.float` | 改为 `np.float64` 或 `float`。 |
| `render(mode)` | 在 gym.make 指定 render_mode，然后调用无参数 render()。 |
| old Torch 自定义 MHA/完整对象 pickle | 保留公开网络逻辑，保存 state_dict 与独立 JSON 配置；避免依赖旧整体对象反序列化。 |

官方 Walker/BridgeWalker 的主要奖励、出生位置、goal threshold 与现代版本一致：原始奖励为 COM x 增量，目标分别为 x>9.9m、x>6.0m，加1；不稳定减3；500-step TimeLimit。物理模拟器版本已有变化，不能因此声称完全重现原论文数值。

## 必须记录的源码差异及 bugfix

1. **论文与发布默认值不一致。** 论文 Table1 为 c=1.0、约20k tree nodes，Algorithm1 的 hierarchy 包含 [1,2,4,8,16]；release 是 c=1.2、[1,2,4]。若采用论文设置，应标注 paper-based reimplementation；若缩小树做短 pilot，也应保存实际节点数和层级。
2. **发布几何参数不一致。** Sarkar 返回单位盘坐标，而 c=1.2 的 Poincaré 模型有效半径为 `1/sqrt(1.2)`，部分深层节点可能越界。新实现用 c=1、统一单位盘最清晰；不要悄悄复制不一致值。
3. **CEM 反馈绑定隐患。** `ppo.py:157–158` 在首个 control step 使用 critic value 调用 `update_species(use_predicted_value=True)`；Hyperbolic 分支没有区分这个 flag，且 `count>=0` 始终触发 tell 并切换 latent。episode 结束后 return 可能绑定到了新 latent。可靠适配应把完整候选 episode 的原始 return 绑定其实际 sampled latent，仅 tell 一次，并记录这是明确修复。
4. **seed 设置过晚/全局重置。** 树生成在 PPO 初始化播种之前，Sarkar 又重置 NumPy RNG。新驱动应独立记录 tree_seed、CEM seed、policy seed，并隔离生成树的 RNG。
5. **预算以 transitions 为准。** 旧代码 `num_env_steps=10e6`，外层 loop 为 `num_updates*4`，另有 train_iters 终止条件；不能只拿 train_iters 当 timesteps。新驱动应精确记录真实 env steps，额外评估步数单列。

## 源码超参数及建议 pilot 边界

`examples/transformer_ppo_codesign/transformer/config.py`：

```text
PPO: lr=2.5e-4, linear_lr_decay=True, gamma=.99, gae_lambda=.95,
clip=.1, value_coef=.5, entropy_coef=.01, epochs=8,
rollout_steps=2048, num_minibatches=8, Adam eps=1e-5,
max_grad_norm=.5, clipped_value_function=True,
fixed Gaussian action std=.2,
observation/reward normalize=True, clip=[-10,10].
Transformer: 2 effective control layers, 1 head, embedding=64,
feedforward=128, dropout=0, learned position embedding,
conditioned decoder [input+other+local]->64->output.
Threads=4. Evaluate every10 PPO updates, num_evals=1.
CEM: latent2 (HERD) /125 (w/oC2F), population10, elite5,
sigma/std .2->.01 over3000 update iterations.
```

短 pilot 的可靠范围：先 ObstacleTraverser-v0 smoke 验证实际切换至少两个有效 morphology、动作 component 共享、PPO 更新、CEM mean 更新；测得 transitions/s 后选择两种方法**相同**的总 transitions、完整 episode 数/长度与评估预算，单 seed 跑完。逐 iteration 保存 raw return、discounted return（若用于 fitness）、累计 train/eval steps、wall-clock、CEM mean norm、expmap(mean) norm、实际 component 数、body hash/node/depth、成功/失败候选数。固定 tree 与 policy 初始化有助于归因；不得因一个方法更快而给它更多环境步。

这种短单种子 pilot 能验证代码路径和早期趋势，不能重现论文 Figure23 的约25M步、4种子、95%区间。BridgeWalker 可保留为额外环境，但不应混入 Figure23 的15任务主结果。

## 已落地的环境适配与真实物理验证

`herd/envs.py` 的 `MorphologyEnv` 已在现有 Python3.10 / EvoGym2.0.0 环境执行验证。它返回固定 `cells[25,23]`、`groups[25]`、occupied/actuator masks 及 component averaging matrix；`global_dim` 对Obstacle为14、Walker/Bridge为3，Walker 的第三个 global 槽明确补零。`set_design` 关闭旧官方环境、创建新 body 后 reset，不共享或遗留旧 simulator。原始奖励未经缩放，只有 episode 完成时 info 才包含累计 `raw_return`，同时记录长度、真实米制前移与 TimeLimit。

验证命令：`./run.sh herd_reproduction/tests/test_envs.py -v`。初始两任务5项真实物理测试通过；加入主任务后，2026-10-26 实际结果为 **7 tests, 3.683s, OK**，其中6项使用真实物理，第7项明确使用受控信号验证任务奖励分支：

1. 三任务 reset/step 输出形状、dtype、空 component 行与切换 morphology；Obstacle global14维。
2. 拦截实际传给官方 raw task 的 actuator 数组，验证同 component 共享同一指令以及 +1/clip 行为；仍真实执行物理 step。
3. Walker、Bridge、Obstacle 各连续20步，对比官方直接调用 physical actions 的 reward、done/truncated 和全部点质量位置，误差阈值 1e-13；Obstacle全部14维global与官方API一致。
4. 不规则有孔网格及空外边网格的 corner 数量、索引、初始真实相对坐标与 cells 前8维；覆盖 upper-right-neighbor 特例。
5. 真实500步 TimeLimit、terminal raw_return 累计、禁止完成后继续 step，以及 reset 后计数归零。
6. Obstacle官方场景JSON与vendor语义一致、地形对象ground、sight_dist5，以及真实1000步TimeLimit/raw_return。
7. Obstacle的goal +2、不稳定 -3、翻转 -3分支受控测试；验证adapter保留terminal reward。此项不表示已训练出走到终点的策略。

## 主任务 ObstacleTraverser-v0 的正式观测、奖励与时限

依据官方pip任务 `evogym/envs/traverse.py:WalkingBumpy` 与vendor同名类（约162–220行）、两者 `envs/__init__.py` 的注册，以及vendor modular wrapper的 `get_other_obs()`：

- 场景为 `ObstacleTraverser-v0.json`，地形对象仅 `ground`。安装版本和vendor场景JSON已实际比较，解析内容完全相同。机器人出生位置为体素坐标 `(2,1)`。
- 原始任务 observation 为 COM velocity两维、orientation一维、所有point mass相对COM坐标（2n维）、11个floor readings，即 `14+2*n_point_masses`。共享policy适配为每cell23维局部观测，加 `global[14]=[vx,vy,orientation,floor[-5],...,floor[5]]`。
- floor调用严格为 `get_floor_obs('robot',['ground'],sight_dist=5)`，使用官方默认sight_range与单位转换；不额外改变数值、顺序或归一化。
- 每步 base reward 为真实质心x位移（米）。模拟器报告不稳定时减3并终止；质心 `x>79*0.1=7.9m` 加2并终止；orientation严格位于 `(pi/2,3*pi/2)` 时减3并终止。条件为独立if，若同时满足可叠加，不能把不稳定/翻转/goal写成互斥分支。
- **原版和现代官方注册时限均为1000步，而不是500步。** 500仅适用于Walker/BridgeWalker。适配保留1000；若pilot缩短episode，应在实验配置、budget与report明确写出主动的实验horizon，不能冒充原任务TimeLimit。
- 动作仍采用HERD fork约定：component command按group标签广播给actuator，然后+1并clip到[.6,1.6]；raw reward不在环境层做归一化。

## 可核对的官方永久链接

- [算法、树与NaiveCEMModel](https://github.com/drdh/HERD/blob/9fbdf8c7c369fe36b685d93fa64dcc2901f21612/examples/hyperbolic/model.py)
- [CEM实现](https://github.com/drdh/HERD/blob/9fbdf8c7c369fe36b685d93fa64dcc2901f21612/examples/hyperbolic/optimizer.py)
- [Sarkar嵌入](https://github.com/drdh/HERD/blob/9fbdf8c7c369fe36b685d93fa64dcc2901f21612/examples/hyperbolic/sarkar.py)
- [component共享动作及设计Agent](https://github.com/drdh/HERD/blob/9fbdf8c7c369fe36b685d93fa64dcc2901f21612/examples/transformer_ppo_codesign/transformer/transformerPPOagent.py)
- [component wrapper](https://github.com/drdh/HERD/blob/9fbdf8c7c369fe36b685d93fa64dcc2901f21612/examples/modular_envs/wrappers/modular_wrapper_codesign.py)
- [PPO配置](https://github.com/drdh/HERD/blob/9fbdf8c7c369fe36b685d93fa64dcc2901f21612/examples/transformer_ppo_codesign/transformer/config.py)
- [动作+1所在fork基类](https://github.com/drdh/HERD/blob/9fbdf8c7c369fe36b685d93fa64dcc2901f21612/evogym/envs/base.py#L383-L390)
