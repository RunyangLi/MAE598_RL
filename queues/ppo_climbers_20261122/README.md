# 三项Climber普通PPO训练

后台监督进程PID：**923719**。GPU1执行`Climber-v0 → Climber-v2`，GPU0执行`Climber-v1`。每项从头训练独立策略，使用原speed_bot、seed42、100万环境步和上一批全部PPO参数；按512步rollout取整，预计每项实际1,000,448步。

训练/评估使用各官方任务的原奖励、物理和时限：v0为400步，v1为600步，v2为1000步。不进行HERD或形态优化。

- `plan.json`：完整命令、超参数、设备UUID、输出位置和源文件校验值。
- `status.json`：实时状态与各任务PID、启动/结束时间。
- `Climber-v0.log`、`Climber-v1.log`、`Climber-v2.log`：各任务训练和最终回放日志；尚未启动的任务日志在启动时创建。
- `preflight.json`：CPU reset/step检查和参数继承记录。

训练输出目录：`/home/vivian/Desktop/runyangl/evogym/runs/ppo_climbers_20261122/任务ID/时间_seed42/`。

每项保存`transitions.h5`（全部实际训练交互）、`config.json`、`robot.npz`、`progress.csv`、`monitor/`、`evaluations.npz`、`evaluation.json`、最佳/最终/定期模型检查点。曲线为`training_curve.png`（训练和评估回报）及`ppo_diagnostics.png`（策略/value/entropy等PPO指标）。

每项结束后自动用最佳模型CPU回放，GIF/MP4写入`/home/vivian/Desktop/runyangl/evogym/media/ppo_climbers_20261122/`。

```bash
cat /home/vivian/Desktop/runyangl/evogym/queues/ppo_climbers_20261122/status.json
tail -f /home/vivian/Desktop/runyangl/evogym/queues/ppo_climbers_20261122/Climber-v0.log
```

任务独立于SSH终端运行。此前所有任务和结果均保留，未覆盖。
