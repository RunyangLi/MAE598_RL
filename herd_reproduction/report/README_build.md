# ICRA 格式与参考文献构建

本目录准备了官方 ICRA/PaperPlaza LaTeX 资源和已核验的 HERD、EvoGym、PPO 引用，供英文复现报告使用。正文与实验结论由正式报告文件整合。

## 模板来源与文件

[ICRA 2026 官方作者指南](https://2026.ieee-icra.org/contribute/call-for-icra-2026-papers-now-accepting-submissions/)中的 “Important Information for Manuscript Preparation” 链接指向 [PaperPlaza 支持页](https://ras.papercept.net/conferences/support/support.php)，再由 [LaTeX 支持页](https://ras.papercept.net/conferences/support/tex.php)提供以下完整文件包：

- [ieeeconf.zip](https://ras.papercept.net/conferences/support/files/ieeeconf.zip)：`ieeeconf.cls`、`root.tex`、`root.pdf`。
- [IEEEtranBST.zip](https://ras.papercept.net/conferences/support/files/IEEEtranBST.zip)：IEEE BibTeX 样式、示例 BibTeX 和使用说明。

两个原始 ZIP 保存在 `sources/`，全部成员原样解压到 `template_original/`。顶层 `ieeeconf.cls` 和 `IEEEtran.bst` 是对应原文件的字节一致副本。来源、下载响应 SHA-256、原文件 SHA-256 及编译验证记录分别见：

- `sources/download_manifest.json`
- `sources/source_provenance.json`

正式报告使用的文档类与版面命令应沿用官方示例：

```latex
\documentclass[letterpaper,10 pt,conference]{ieeeconf}
\IEEEoverridecommandlockouts
\overrideIEEEmargins
```

参考文献使用：

```latex
\usepackage{url} % 在导言区
% 在正文末尾
\bibliographystyle{IEEEtran}
\bibliography{references}
```

## 原始模板编译验证

已使用系统 TeX Live 的 pdfLaTeX 编译未修改的官方示例，结果位于 `build/template_original/root.pdf`：3 页、US Letter（612×792 pt），11 个字体均为嵌入的 Type 1 字体。原包自带的 `template_original/root.pdf` 仍保留下载时内容。

官方 `root.tex` 含 MacRoman 编码的引号和连接号。现代 pdfLaTeX 默认按 UTF-8 读取，直接运行会报编码错误；通过命令行指定其原编码即可编译，源码与类文件均无需修改：

```bash
cd /home/vivian/Desktop/runyangl/evogym/herd_reproduction/report
mkdir -p build/template_original
cd template_original
pdflatex -interaction=nonstopmode -halt-on-error -jobname=root \
  -output-directory=../build/template_original \
  '\RequirePackage[applemac]{inputenc}\input{root.tex}'
pdflatex -interaction=nonstopmode -halt-on-error -jobname=root \
  -output-directory=../build/template_original \
  '\RequirePackage[applemac]{inputenc}\input{root.tex}'
```

这一编码参数只用于原始示例；新写的英文 UTF-8 报告可正常使用默认输入编码。

## 正式报告编译

所需程序：`pdflatex`、`bibtex`、`latexmk`。本机已具备。报告入口为 `main.tex`，分节正文位于 `sections/`；在本目录执行：

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

PDF 输出为 `build/main.pdf`。也可手动执行：

```bash
mkdir -p build
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
bibtex build/main
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
```

不要改写 `ieeeconf.cls` 的版面参数；图表与正文直接使用此类的双栏宽度。

## 实测结果接口

`main.tex` 条件加载 `generated_results.tex`。该文件可定义以下宏，将经核对的实际结果接入正文：

- `\PilotResultsSummary`：两种方法的实测结果与解释。
- `\PilotBudgetSummary`：由 pilot 计时导出的主实验预算计划。
- `\PilotConclusion`：与已完成试验范围一致的结论。
- `\PilotHardwareSummary`、`\PilotExecutionSummary`：实际硬件与执行时间。
- `\HierarchyGeometrySummary`：最终嵌入尺度、origin decoder、径向与边界精度检查。
- `\ReproductionCommands`：已验证驱动与冻结配置的实际调用命令。

没有生成数据时，宏使用明确说明未包含实测结果的默认文本。`tables/results.tex` 和 `tables/budget.tex` 各自包含完整的表格环境，存在时自动插入；`tables/traceability.tex` 为固定的任务对应表。

以下 PDF 存在时接入相应位置：`figures/pilot_returns.pdf`、`figures/pilot_diagnostics.pdf`、`figures/hierarchy.pdf`、`figures/morphologies.pdf`、`figures/budget.pdf`。正文采用真实日志作为数值来源，不能用配置预算或论文表格值填充本机实测结果。用户最终指定的唯一实验任务为 `ObstacleTraverser-v0`，官方时限为 1,000 步；旧项目的 Walker/BridgeWalker 结果不进入本报告的主比较。

## 引用核验

`references.bib` 来自程序下载的官方 BibTeX，仅替换了引用键。原始响应保存在 `sources/*.bib`，便于复核：

| 引用键 | 原始 BibTeX | 交叉核验 |
| --- | --- | --- |
| `dong2024herd` | [ICLR 2024 官方 proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/file/158f036baa5b80a4fe2af094de8f7539-Bibtex-Conference.bib) | [arXiv:2311.00462](https://arxiv.org/abs/2311.00462)、[arXiv DOI 元数据](https://doi.org/10.48550/arXiv.2311.00462) |
| `bhatia2021evogym` | [NeurIPS 2021 官方 proceedings](https://proceedings.neurips.cc/paper_files/paper/2021/file/118921efba23fc329e6560b27861f0c2-Bibtex.bib) | [官方论文页](https://proceedings.neurips.cc/paper/2021/hash/118921efba23fc329e6560b27861f0c2-Abstract.html)、[arXiv:2201.09863](https://arxiv.org/abs/2201.09863) |
| `schulman2017ppo` | [arXiv BibTeX](https://arxiv.org/bibtex/1707.06347) | [官方论文页](https://arxiv.org/abs/1707.06347)、[arXiv DOI 元数据](https://doi.org/10.48550/arXiv.1707.06347) |

HERD 第一作者是 **Heng Dong**（姓 Dong），正式会议年份为 **2024**，arXiv 预印本年份为 2023。EvoGym 使用 NeurIPS **2021** 会议引用，尽管其 arXiv 版本发表于 2022。PPO 按 **2017 arXiv 技术报告**引用。

已另行完成 `pdflatex → bibtex → pdflatex → pdflatex` 验证，三个条目均能由官方 `ieeeconf.cls` 与 `IEEEtran.bst` 正常排版，无未定义引用。验证文档和 PDF 位于 `build/reference_check/`。参考文献选择保持在当前报告所需的三个基础来源；后续增加文献时继续从原始出版渠道获取并验证元数据。
