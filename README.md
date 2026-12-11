# EvoGym Walking 复现

三项攀爬任务`Climber-v0/v1/v2`已另开普通PPO后台队列：GPU1执行v0→v2，GPU0执行v1，参数与上一批一致，并保存完整交互数据、曲线和GIF/MP4。见[攀爬队列说明](queues/ppo_climbers_20261122/README.md)及[实时状态](queues/ppo_climbers_20261122/status.json)。

已安排在当前DeepSDF结束后运行普通PPO的`Jumper-v0`、`UpStepper-v0`、`Balancer-v0`三项任务；每项从头训练、seed42、100万环境步，保留原PPO参数。GPU1执行Jumper→Balancer，GPU0执行UpStepper。后台队列、训练交互H5、GIF/MP4和曲线保存位置见[后续PPO队列说明](queues/ppo_after_deepsdf_20261122/README.md)，当前实时状态见[status.json](queues/ppo_after_deepsdf_20261122/status.json)。

HERD 论文的 `ObstacleTraverser-v0` 复现、等预算对照和 ICRA 报告位于 [herd_reproduction](herd_reproduction/README.md)。

在官方 `evogym==2.0.0` 环境中训练固定机器人的 PPO 控制器，并保存模型、日志、评估和动画。现在可通过 `--env` 显式选择已安装的 32 个官方任务；不传参数或使用 `--env all` 仍只依次运行原来的 `Walker-v0` 和 `BridgeWalker-v0`，不会自动启动全部任务。任务物理、奖励及终止条件直接使用官方实现。

| 任务 | 场景 | 每回合上限 |
| --- | --- | --- |
| `Walker-v0` | 平地向右行走 | 500 步 |
| `BridgeWalker-v0` | 柔性绳桥上向右行走 | 500 步 |

默认机器人为官方 `speed_bot`，4×5 体素、10 个执行器。下方已有正式结果来自这两个任务的固定机器人控制；新增任务沿用相同控制训练方法，训练效果由本地评估结果衡量。网页演示和原论文的机器人结构、策略及协同优化实验有各自的实验设置。

## 可选的其他普通 PPO 任务

`walking_utils.TASKS` 从当前安装包的官方 `evogym.envs.*` 注册项读取，`DEFAULT_TASKS` 单独保留原来的两个 walking 任务。32 个任务按用途分为：

| 类别 | 官方环境 ID |
| --- | --- |
| 行走、地形、跳跃与平衡 | `Walker-v0`、`BridgeWalker-v0`、`CaveCrawler-v0`、`Jumper-v0`、`Flipper-v0`、`Balancer-v0`、`Balancer-v1`、`UpStepper-v0`、`DownStepper-v0`、`ObstacleTraverser-v0`、`ObstacleTraverser-v1`、`Hurdler-v0`、`GapJumper-v0`、`PlatformJumper-v0`、`Traverser-v0` |
| 搬运与物体操作 | `Lifter-v0`、`Carrier-v0`、`Carrier-v1`、`Pusher-v0`、`Pusher-v1`、`BeamToppler-v0`、`BeamSlider-v0`、`Thrower-v0`、`Catcher-v0` |
| 变形 | `AreaMaximizer-v0`、`AreaMinimizer-v0`、`WingspanMazimizer-v0`、`HeightMaximizer-v0` |
| 攀爬与多目标 | `Climber-v0`、`Climber-v1`、`Climber-v2`、`BidirectionalWalker-v0` |

`WingspanMazimizer-v0` 的拼写来自官方注册 ID。新增选择复用原固定 `speed_bot`、PPO 网络、超参数、seed 42 和每任务 100 万环境步预算，不运行 HERD，也不搜索形态。机器人能被环境加载不表示其适合每类任务，效果以实际训练回报和回放为准。

例如独立启动跳跃、上台阶或平衡任务；每条命令只训练指定的一个任务，结果新建到对应任务子目录：

```bash
./run.sh train.py --env Jumper-v0 --device cuda:1
./run.sh train.py --env UpStepper-v0 --device cuda:1
./run.sh train.py --env Balancer-v0 --device cuda:1
```

新任务队列可额外传 `--save-transitions`，逐条保存训练期间全部环境交互到该次运行的 `transitions.h5`（观测、动作、奖励、下一观测及终止信息，字段说明随文件保存）。这个开关不改变 PPO 参数，也不把随机基线或评估交互混入训练记录；默认关闭以保留旧命令行为。完整 rollout 会令实际步数略高于请求值，保存条数与实际训练步数核对，路径及数量记入 `config.json`。

每次完成后保存 `training_curve.png`（训练回报与确定性评估回报）和 `ppo_diagnostics.png`（策略梯度、价值、熵、KL、裁剪比例、解释方差等），数据直接来自 `progress.csv`。没有记录的量明确标为缺失，不补造曲线；不同任务的官方奖励尺度不同，不将回报直接当作同尺度排名。

CPU 小规模链路检查可写入临时目录，明确与正式实验区分：

```bash
CUDA_VISIBLE_DEVICES='' ./run.sh train.py --env Jumper-v0 --device cpu \
  --total-timesteps 512 --eval-episodes 1 --output-dir /tmp/evogym_ppo_check
```

## 本次已保存结果

两个正式运行均使用 **CUDA 1、seed 42**，每个实际训练 **1,000,448 步**（请求 100 万步，向完整 rollout 取整）。原始动作范围配置下的 5 回合确定性评估如下：

| 任务 | 随机动作平均回报 | 最佳策略平均回报 | 演示 |
| --- | ---: | ---: | --- |
| `Walker-v0` | 0.0218 | 3.2741 | [GIF](media/walker.gif) / [MP4](media/walker.mp4) |
| `BridgeWalker-v0` | 0.1009 | 2.6984 | [GIF](media/bridge_walker.gif) / [MP4](media/bridge_walker.mp4) |

另保留启用 `--rescale-actions` 的绳桥对照运行，实际 200,192 步，最佳回报 2.0128，演示见 [GIF](media/bridge_walker_rescaled.gif) / [MP4](media/bridge_walker_rescaled.mp4)。各次运行的完整参数、基线、分数、模型和训练曲线均在 `runs/` 中；`validation.json` 汇总了路径与验证结果。正式运行的单回合均达到 500 步上限，尚未到达场景终点；这些是本机单一种子下的基础控制复现结果。

## 安装与检查

```bash
cd /home/vivian/Desktop/runyangl/evogym
bash setup.sh
./run.sh check_env.py
```

`setup.sh` 使用 Conda 在本目录的 `.venv/` 创建 Python 3.10 环境，安装 CUDA 12.4 版 PyTorch 和固定版本依赖，然后检查两个真实环境。EvoGym 2.0.0 要求 Python `<3.11`、NumPy `<2`；另固定 `setuptools==75.8.0`，保留它依赖的 `pkg_resources`。

`requirements.txt` 固定项目的顶层依赖，供 `setup.sh` 安装；`requirements-lock.txt` 保存本机完整 Python 包版本快照，包含 `torch==2.5.1+cu124` 及 CUDA 12.4 wheel 索引，便于重建同一套依赖。

后续统一使用 `./run.sh`，它会切换到项目目录并以 `python -s`、`PYTHONNOUSERSITE=1` 运行，隔离已有的 Python 用户包。这里的 `.venv/` 是 Conda 环境前缀。所有命令中的相对路径均相对于本项目目录。

## 训练

先做短训练，检查训练、评估和模型保存链路：

```bash
./run.sh train.py --env all --total-timesteps 2048 \
  --eval-interval 1024 --eval-episodes 1 --checkpoint-interval 1024 \
  --log-interval 1 --output-dir smoke_runs
```

正式训练两个任务，默认每个任务 100 万个环境步、随机种子 42，依次运行：

```bash
./run.sh train.py
```

单独训练及指定设备：

```bash
./run.sh train.py --env Walker-v0 --total-timesteps 1000000 --device cuda:1
./run.sh train.py --env BridgeWalker-v0 --total-timesteps 1000000 --device cuda:1
```

默认 `--device auto` 优先使用 CUDA 1，其次 CUDA 0，最后 CPU。已有 `CUDA_VISIBLE_DEVICES` 时按可见设备映射：例如 `CUDA_VISIBLE_DEVICES=1 ./run.sh train.py` 使用物理 GPU 1，程序内显示 `cuda:0`。显式 `--device cuda:1` 指定当前可见设备中的逻辑索引 1，设备不可用时会报错。PPO 神经网络在所选设备计算；EvoGym 物理仿真运行在 CPU。

默认 PPO 参数：

| 参数 | 值 |
| --- | --- |
| Policy | `MlpPolicy`，SB3 默认网络 |
| 并行环境 / 每环境 rollout 步数 | `4 / 128` |
| Batch size / Epochs | `128 / 4` |
| Learning rate | `2.5e-4`，常数 |
| Gamma / GAE lambda | `0.99 / 0.95` |
| Entropy coefficient / Clip range | `0.01 / 0.1` |
| Value coefficient / Max gradient norm | `0.5 / 0.5` |
| 观测、奖励归一化 | 关闭 |
| 动作范围 | 官方原始范围 `[0.6, 1.6]` |
| 评估 / Checkpoint 间隔 | `50000 / 100000` 个总环境步 |

实现参考官方当前主分支 PPO 示例，使用 Gymnasium 和 Stable-Baselines3。为提高 CUDA 吞吐，这里设 `n_envs=4`、`batch_size=128`，每轮 rollout 分为 4 个 minibatch；官方当前示例的 `batch_size=4` 不同。原始 `1.0.0` 实现还有观测/奖励归一化与学习率衰减，实验配置应据此区分。这里未运行机器人结构搜索。

可选 `--rescale-actions` 将策略动作 `[-1, 1]` 线性映射到官方执行器范围 `[0.6, 1.6]`，作为训练改进实验。映射为 `实际动作 = 1.1 + 0.5 × 策略动作`，所以策略动作 `0` 对应伸缩比 `1.1`，原长 `1.0` 对应策略动作 `-0.2`。它保留官方物理和奖励，默认关闭；实际效果需用各次运行的评估比较。

```bash
./run.sh train.py --env BridgeWalker-v0 --total-timesteps 1000000 --rescale-actions
```

是否启用映射记录在 `config.json` 的 `rescale_actions` 中，回放会自动恢复对应设置；旧模型缺少该字段时按 `false` 处理。

环境步数按所有 worker 合计。PPO 按完整 rollout 更新，实际步数可能略高于请求值，见 `config.json` 的 `total_timesteps_actual`。增加预算可设置 `--total-timesteps 2000000`；CPU 环境并行方式可通过 `--vec-env dummy` 切换。全部选项见 `./run.sh train.py --help`。

## 保存内容

每次训练创建新目录，保留历史结果：

```text
runs/
├── Walker-v0/
│   ├── latest.json
│   └── 日期_时间_微秒_seed42/
│       ├── best_model.zip
│       ├── final_model.zip
│       ├── robot.npz
│       ├── config.json
│       ├── evaluation.json
│       ├── evaluations.npz
│       ├── progress.csv
│       ├── training_curve.png
│       ├── ppo_diagnostics.png
│       ├── transitions.h5       # 仅 --save-transitions 开启时
│       ├── monitor/
│       └── checkpoints/
└── BridgeWalker-v0/
```

`latest.json` 指向最近完成的该任务运行。`best_model.zip` 按确定性评估回报选出，`final_model.zip` 保存最后一次更新。`robot.npz` 包含机器人结构及连接关系；`config.json` 记录设备、种子、参数和包版本；`evaluation.json` 比较随机动作、未训练策略、最佳策略和最终策略。训练被 Ctrl+C 中断时另存 `interrupted_model.zip`。

## 评估、GIF 与视频

默认自动加载对应任务最近完成运行的最佳模型，评估 3 回合：

```bash
./run.sh replay.py --env Walker-v0
./run.sh replay.py --env BridgeWalker-v0
```

导出单回合 GIF 和 MP4：

```bash
./run.sh replay.py --env Walker-v0 --episodes 1 \
  --gif media/walker.gif --video media/walker.mp4
./run.sh replay.py --env BridgeWalker-v0 --episodes 1 \
  --gif media/bridge_walker.gif --video media/bridge_walker.mp4
```

有桌面 `DISPLAY` 时打开交互窗口：

```bash
./run.sh replay.py --env Walker-v0 --episodes 1 --render
```

使用 `--run-dir` 指定某次运行（包括 `smoke_runs/` 下的运行），`--model final` 切换最终模型。导出默认为 800×400，每 2 步采一帧，按仿真 50 步/秒播放。无桌面时自动启动系统或项目 `.tools/usr/bin/Xvfb`；`setup.sh` 会在 Ubuntu 上尝试下载并在项目内解包 Xvfb，无需 sudo。训练和纯评估无需显示服务。

回放指标默认写入该运行的 `replay_evaluation.json`，包含每回合回报、米制位移、步数、终止/截断原因及是否到达目标；可用 `--output` 改路径。默认使用该环境官方 `env.spec.max_episode_steps` 时限（依任务为 300–1000 步）；`--max-steps` 可设置不超过官方时限的较短上限，提前结束会记录为评估步数限制。`goal_reached` 和 `goal_rate` 仅对已核对终点条件的 Walker/BridgeWalker 给出布尔值和数值，其他任务记为 `null`，不从水平位移推断成功；官方回报与终止/截断状态照常保存。

奖励主要为质心 x 方向位移，另含到达目标奖励和仿真不稳定惩罚，因此回报与位移应分别读取。评估会累计终止步奖励。固定场景、固定机器人和确定性策略可能得到完全相同的多回合结果；短训练用于检查程序链路，任务表现需查看正式训练的评估及回放。

## 机器人与来源

`assets/speed_bot.json` 由官方 `WorldObject.from_json()` 加载，保留连接关系与坐标方向。体素编号：`0` 空、`1` 刚性、`2` 柔性、`3` 水平执行器、`4` 垂直执行器。可用 `--robot` 传入兼容的官方 JSON，或包含 `body`、`connections` 数组的 NPZ。

来源与许可证已保存在 `assets/SOURCE.json`、`assets/LICENSE.evogym`：

- [官方 Walking 任务说明](https://evolutiongym.github.io/all-tasks/walking.html)
- [官方 Walker / BridgeWalker 实现](https://github.com/EvolutionGym/evogym/blob/f63c649c688adda1accad5f86731aad96606388a/evogym/envs/walk.py)
- [官方 speed_bot](https://github.com/EvolutionGym/evogym/blob/f63c649c688adda1accad5f86731aad96606388a/examples/world_data/speed_bot.json)
- [官方当前 PPO 示例](https://github.com/EvolutionGym/evogym/blob/f63c649c688adda1accad5f86731aad96606388a/examples/ppo/run.py)

上述引用固定至提交 `f63c649c688adda1accad5f86731aad96606388a`；EvoGym 及随附机器人资源采用 MIT 许可证。
