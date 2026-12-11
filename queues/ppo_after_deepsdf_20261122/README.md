# DeepSDF完成后的普通PPO队列

队列已于 **2026-11-22 16:19（America/Phoenix）全部完成**。三项任务各完成 **1,000,448** 个环境步，训练交互H5、模型、曲线、GIF和MP4均已保存。历史监督进程453477已退出。没有启动HERD，也未改变DeepSDF进程或参数。

| 物理GPU | 执行顺序 |
| --- | --- |
| GPU 1 | Jumper-v0 → Balancer-v0 |
| GPU 0 | UpStepper-v0 |

每项从头初始化独立的SB3 PPO策略与优化器，使用原speed_bot、seed42和原Walker的全部PPO超参数。每项请求100万环境步，按512步rollout取整预计为1,000,448步。新任务的观测维数不同，不直接续训Walker模型。

`plan.json`保存完整命令、物理GPU UUID、参数、训练源文件校验值以及等待条件。只有DeepSDF的两组1000轮任务和已安排的CPU固定测试导出都成功完成、训练锁释放、对应GPU无其他计算进程时才会启动。

## 查看状态

```bash
cat /home/vivian/Desktop/runyangl/evogym/queues/ppo_after_deepsdf_20261122/status.json
tail -f /home/vivian/Desktop/runyangl/evogym/queues/ppo_after_deepsdf_20261122/Jumper-v0.log
```

训练尚未开始时，以`status.json`的`waiting_for_deepsdf`及等待详情为准；各任务日志在启动时创建。

## 保存内容

正式运行写入：`/home/vivian/Desktop/runyangl/evogym/runs/ppo_after_deepsdf_20261122/任务ID/时间_seed42/`。

- `config.json`、`robot.npz`：任务、参数、版本、固定机器人。
- `transitions.h5`：全部实际训练交互，包含obs、next_obs、原始策略动作、实际传入环境的动作、reward、done/terminated/truncated、环境/episode/step索引、value及log probability。自动reset时的next_obs使用真实终止观测，奖励在TimeLimit的value bootstrap修正前记录。baseline与evaluation不混入训练数据。
- `monitor/`、`progress.csv`、`evaluations.npz`、`evaluation.json`：逐回合、训练及评估原始数值。
- `training_curve.png`：训练回报和确定性评估回报。
- `ppo_diagnostics.png`：策略梯度loss、value loss、entropy loss、近似KL、clip fraction、explained variance、optimizer loss和学习率。
- `best_model.zip`、`final_model.zip`、`checkpoints/`：最佳、最终和定期PPO检查点。

每项训练完成后自动用最佳模型在CPU回放完整官方时限，导出GIF和MP4至：
`/home/vivian/Desktop/runyangl/evogym/media/ppo_after_deepsdf_20261122/`。
Jumper官方时限500步，UpStepper/Balancer为600步。非行走任务没有沿用Walker的水平位移成功判据；其goal_reached记录为null。

上线前已通过三任务CPU短训练、模型保存加载、1024步交互记录、自动reset/TimeLimit记录、GIF/MP4导出及13项队列等待/故障隔离检查。数值证据汇总于`validation.json`；这些短检查不是正式100万步结果。

队列已结束，无需停止进程。launch.json/status.json中的PID仅作为本次运行的历史追溯记录。
