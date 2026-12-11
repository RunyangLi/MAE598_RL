# HERD：ObstacleTraverser-v0 复现与 ICRA 报告

本目录对应用户更新后的唯一主任务 **`ObstacleTraverser-v0`**（论文附录 B.1.8）。上一级目录先前的 Walker/BridgeWalker 固定机器人 PPO 实验保留原样，与本次 HERD 实验区分。

这里实现的是**机器人形态搜索与共享 Transformer 控制策略的联合优化**：HERD 在二维双曲嵌入中搜索；HERD w/o C2F 按论文 Algorithm 4 在 125 维 cell-type scores 中搜索。两者各自持续训练一个跨形态共享的策略，同一组件的 actuator 使用同一条指令。

官方源代码已固定在 `vendor/HERD`，提交为 `9fbdf8c7c369fe36b685d93fa64dcc2901f21612`。可执行实验采用经过源码审计的现代 Gymnasium 适配，而非声称原 Python 3.7 代码未经修改即可运行。逐项偏差见报告和 `sources/repo_audit.md`。

## 本次实际结果

[ICRA 格式报告 PDF](report/report.pdf) · [完整 LaTeX 源码包](report_latex_source.zip) · [LaTeX 主文件](report/main.tex)

| 方法 | 实际训练步数 | 最终 CEM mean 回报 | 最佳有效验证回报 | 运行耗时 |
| --- | ---: | ---: | ---: | ---: |
| HERD | 61,440 | 0.0152 | 0.0187 | 1046.5 秒 |
| HERD w/o C2F | 61,440 | -0.0480 | 0.1268 | 1678.2 秒 |

两份最佳模型均在 CUDA 1 上重新加载验证，分数差均为 0；[HERD 动画](media/herd_obstacle.gif) 与 [w/o C2F 动画](media/wo_c2f_obstacle.gif) 已保存。两者均达到 1000 步上限而未到终点；HERD 本次始终采到 1 组设计，**未观察到粗到细转变，也未复现原文完整性能结果**。最终 mean 与最佳检查点的排序不同，不能混用评价通道宣称哪种方法更好。

另有 HERD CPU 回放与 GPU 评分差 `2.7788e-4`，超过原定 `1e-5`，已单独保留失败记录，没有修改 GPU 结果或放宽阈值。计时来自共享工作站，不作为隔离的算法速度排名。

主实验**仅制定计划，未执行**：按实测最慢轮次、25% 安全系数及研究者自选的每方法/seed 两小时规划额度，冻结为每次 189,440 步（37 轮），计划四个 seed。它保持本次已测试的 128 步候选片段，与论文 2048 步 rollout/25M 总步数设置不同，详见报告的偏差清单。

## 实验范围与可靠性

- 两种方法均固定 seed 0、12 轮、每轮 10 个候选、4 个 CPU 仿真 worker、每候选每 worker 128 步，即每方法 **61,440 个真实训练 transition**。策略默认优先 **CUDA 1**，仿真在 CPU。
- 官方任务时限为 **1000 步**；评估保留全部原始奖励和终止条件，评估步数单独计数。128 步训练 fitness 不冒充完整任务回报。
- 每轮分别记录 CEM mean 与 best-population 的评估。无效 mean 明确记缺失，不修复后冒充原 mean；用于视频的最佳有效设计与对应策略、归一化状态一起保存。
- 一个训练 seed 的确定性重复回放不是多个独立 seed，不绘制虚假的跨 seed 置信区间。
- 论文完整实验使用约 25M 步、四个 seed；本目录交付截图要求的 setup、smoke、单 seed pilot、比较与预算制定，不声称已复现论文完整统计结果。计划中的 main runs 不计作已执行。

## 安装与测试

复用上级已安装的独立 Python 3.10 环境，统一通过 `run.sh` 禁用用户 site-packages，避免串入其他项目依赖。

```bash
cd /home/vivian/Desktop/runyangl/evogym
bash herd_reproduction/setup.sh
./run.sh -m unittest discover -s herd_reproduction/tests -v
```

23 项测试覆盖：Sarkar 与官方实现对照、双曲距离/CEM/Alg.4、组件与物理连通性、真实仿真 transition、观测角点索引、动作共享、原 fork 的 `+1` 指令转换、终止奖励、1000 步截断、策略概率/GAE/归一化冻结。原始报告模板及参考文献也已实际编译核验。

## 重跑等预算 pilot

输出目录必须尚不存在，防止覆盖已有实验：

```bash
./run.sh herd_reproduction/run_experiment.py \
  --config herd_reproduction/configs/pilot_obstacle.json \
  --output herd_reproduction/outputs/my_pilot
```

`--device auto` 优先选择 CUDA 1，其次 CUDA 0/CPU；显式 `--device cuda:1` 可严格指定可见设备索引。已有 `CUDA_VISIBLE_DEVICES=1` 时，物理 GPU 1 显示为进程内 `cuda:0`。

本次运行目录为 `outputs/pilot_obstacle_seed0_20261026/`。每种方法保存：

```text
config.json                 参数、初始策略指纹、设备、软件版本
iterations.csv              每轮回报/计数/耗时/均值范数/组件诊断
evaluations.jsonl           mean/population 原始完整回合记录
population_000.npz ...      实际候选、fitness、组件与选出的 elites
best_model.pt               最佳有效验证设计及同一时点策略/归一化
best_design.npz             最佳有效形态
final_model.pt              最后 CEM mean 与最后策略（mean 可能无效）
summary.json                完成后的汇总与分阶段计时
```

`cem_mean_norm_disk` 仅对 HERD 有意义。w/o C2F 的 125 维欧氏均值没有双曲 disk norm，该字段为空。`group_count`、有效/actuator 组数和 `physical_connected_components` 分开记录，避免把“物理连通块数=1”误当作设计粒度。

## 回放与视频

```bash
./run.sh herd_reproduction/replay.py \
  --run-dir herd_reproduction/outputs/pilot_obstacle_seed0_20261026/herd \
  --gif herd_reproduction/media/herd_obstacle.gif \
  --video herd_reproduction/media/herd_obstacle.mp4

./run.sh herd_reproduction/replay.py \
  --run-dir herd_reproduction/outputs/pilot_obstacle_seed0_20261026/wo_c2f \
  --gif herd_reproduction/media/wo_c2f_obstacle.gif \
  --video herd_reproduction/media/wo_c2f_obstacle.mp4
```

无 `DISPLAY` 时自动使用本地 Xvfb。默认冻结归一化并采用确定性动作；完整回放会与 checkpoint 保存的验证分数比较。用 `--render` 打开桌面窗口；它与 GIF/视频导出互斥。无效 `final` mean 会报明确信息，不会隐式切换为另一个形态。

## 报告、图表和预算

英文报告使用官方 ICRA `ieeeconf` 双栏模板；LaTeX 正文、参考文献、官方类文件和全部图表源码均保留。原始模板在 `report/template_original/`，未修改；来源、下载哈希、已验证的 BibTeX 位于 `sources/`。

完成实验后重新生成结果、预算、图表和 PDF：

```bash
./run.sh herd_reproduction/finalize_results.py \
  --suite herd_reproduction/outputs/pilot_obstacle_seed0_20261026
./run.sh herd_reproduction/plot_results.py \
  --suite herd_reproduction/outputs/pilot_obstacle_seed0_20261026 \
  --budget-json herd_reproduction/main_budget.json
cd herd_reproduction/report
latexmk -pdf -halt-on-error -outdir=build main.tex
```

`main_budget.json` 与 `configs/main_timing_budget.json` 是基于实测 pilot 时长制定的后续计划，含明确的资源假设与安全系数，不代表 main runs 已执行。`results_index.json` 是实际结果索引；`report/generated_results.tex`、`report/tables/` 和 `report/figures/` 由原始日志生成。

几何审计尤其需要保留：在重建的完整 20k 层次树上，source-like `tau=1.2` 会使原点最近邻落到细粒度节点。本次显式采用 `tau=5.0` 通过粗粒度初态检查，并记录近边界精度误差；这不是论文明确给出的参数，也不保证短训练会自然发生细化。详见 `sources/geometry_diagnostics.json` 和实际 iteration 日志。

## 原始依据

- Dong, Zhang, Zhang. *Leveraging Hyperbolic Embeddings for Coarse-to-Fine Robot Design*, ICLR 2024：[论文](https://proceedings.iclr.cc/paper_files/paper/2024/file/158f036baa5b80a4fe2af094de8f7539-Paper-Conference.pdf)。
- [作者官方 HERD 仓库](https://github.com/drdh/HERD)。
- [官方 EvoGym](https://github.com/EvolutionGym/evogym)。

截图中的两列事项通过报告的 traceability matrix 对照证据文件；原截图的 Walker 要求已按用户后续指令替换为 ObstacleTraverser-v0。参考编号 `[2,4]` 的原 bibliography 未随截图提供，报告使用已核验的实际来源，不伪造这些编号的含义。
