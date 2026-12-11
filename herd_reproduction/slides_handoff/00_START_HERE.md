# 在你的电脑上制作 slides

只需下载并解压 **HERD_slides_materials.zip**。本包已包含完整 prompt、12 页复现报告、28 页原论文、五组正式图、关键原始数据、规范视频和审计记录。

1. 解压整个包，保留文件夹结构。
2. 打开 `SLIDES_PROMPT.txt`，全选复制给你电脑上用于制作 slides 的 AI 工具。
3. 让工具读取解压后的 `HERD_slides_materials` 文件夹；如果是上传式工具，上传本包或解压后的文件。如果它不支持 ZIP，先解压。
4. 默认输出 **18 页主 slides + 4 页 backup、英文页面 + 中文讲稿、16:9、15–18 分钟**。想全部中文，只需把 prompt 的语言设置改为“中文页面与中文讲稿”。
5. 要求它真正生成可编辑 PPTX，并在本机支持时导出 PDF；不要只接收一个文字大纲。

## 文件怎么用

| 文件夹/文件 | 用途 |
| --- | --- |
| `SLIDES_PROMPT.txt` | 完整提示词，直接复制即可 |
| `report/reproduction_report.pdf` | 本次12页报告，主要讲述依据 |
| `paper/HERD_ICLR2024_original.pdf` | 原论文，28页；与复现报告分开 |
| `paper/Fig23_original_page25.png` | 原文 Figure23 所在页，用作有标注的对照 |
| `figures/*.png` | 直接放入 slides 的正式图 |
| `figures/*.pdf` | 对应矢量版本；另含绘图数据与来源清单 |
| `data/results_table.csv` | 演示用结果表，保留完整精度 |
| `data/results_index.json` | 完整结果索引 |
| `data/herd/`、`data/wo_c2f/` | 配置、逐轮CSV、评估、规范回放、形态等原始资料 |
| `data/main_budget.json` | 尚未执行的后续预算计划 |
| `data/validation.json` | GPU验证成功与CPU跨设备失败，均如实保留 |
| `media/*.mp4` | 两种方法的规范CUDA1回放 |
| `media/posters/` | 从规范视频提取的实际帧；不是新实验 |
| `audit/` | 几何/源码/任务审计、参考文献、需求对应表 |
| `reference/reproduction_report_latex.zip` | 报告LaTeX源码，核查或编辑报告时使用 |
| `INPUTS_MANIFEST.json` | 本包文件及SHA256/来源映射 |

## 必须保留的结论边界

这是 **ObstacleTraverser-v0 的等训练预算单 seed pilot**，不是完成论文25M步/四seed的全部实验。HERD 未观察到粗到细转变，两种最佳设计都未到终点。最终CEM mean与最佳验证检查点是不同通道，排名不同。GPU规范回放通过，但CPU跨设备检查失败，不能写成“全部验证通过”。

主实验189,440步/四seed仅是计划。不要让slides工具重新编造曲线、置信区间、成功步态或主实验结果。

## 如果上传工具有文件限制

先上传完整 `SLIDES_PROMPT.txt`、本次报告PDF、五张 `figures/*.png`、`data/results_table.csv`、`data/results_index.json`、`data/main_budget.json` 和 `data/validation.json`。方法或论文对照需要原论文PDF；视频不支持时改用实际poster，并说明视频未内嵌。不要把无法上传的素材说成已经读过。

制作 slides 无需下载 `.venv`、训练权重、EvoGym安装目录或 vendor 整个代码仓库，也不需要安装CUDA。原实验使用CUDA1是汇报内容，不是制作PPT的要求。
