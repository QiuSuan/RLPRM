# RLPRM · 哪些路径符合摄像头留下的记录？

[English](README.md) · [论文](https://doi.org/10.1016/j.trc.2026.106098) · [运行论文算例](#运行论文规模的-sioux-falls-算例) · [指标说明](docs/method.md)

两台摄像头先后拍到了同一辆车。它在中间走过哪条路？多条路径都可能留下同样的记录，途中的摄像头也可能漏检。给定路网、检测系统和路径选择模型，RLPRM 衡量看到这些记录之后，这辆车的完整路径还剩多少不确定性。

[![示意图：同一辆车在两个位置被拍到，其间有多条可能路径。点击观看 10 分 09 秒的项目介绍。](docs/media/overview-zh.png)](https://github.com/QiuSuan/RLPRM/releases/tag/v0.1.0)

[观看项目介绍（10:09，英文配音 / 中英字幕）](https://github.com/QiuSuan/RLPRM/releases/tag/v0.1.0) · [仿真数据](data/README.md) · [实验结果与复现](docs/reproduction.md)

**配套论文**　[Measuring the recoverability of all individual vehicle paths with incomplete and imperfect roadside vehicle identification sensors](https://doi.org/10.1016/j.trc.2026.106098)  
Shuhan Qiu · Guoyang Qin · Chaoteng Wu · Melvin Wong · Xuejian Chen · Jian Sun  
*Transportation Research Part C: Emerging Technologies* · [同济大学 TOPS 课题组](https://tops.tongji.edu.cn/)

## 运行论文规模的 Sioux Falls 算例

建议使用 Python 3.10。在仓库根目录的 Windows PowerShell 中运行：

```text
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py run --config configs/paper_sioux.json --output outputs/paper_sioux
```

如果激活脚本受限，把后续命令中的 `python` 换成 `.\.venv\Scripts\python.exe`。本轮实际测试的平台为 Windows 11、Python 3.10.20 和 CPU；固定依赖不需要原开发 Conda 环境。

这个入口读取论文主实验保存的真实 16 传感器布局，采用 **76 条路段、102 个 OD、每个 OD 10,000 条冻结仿真路径，共 1,020,000 条、均匀 OD 权重、检出率 1.0**。代码用发布的评价器实际重算可恢复性。它是当前内核对论文固定布局的重评，不是重新优化，也不把单个布局的结果当成论文十个种子的均值。`python main.py run` 默认也运行这一配置。

在 Intel Core i9-13900KF 的全新依赖环境中，包含可选数值诊断和产物验证的一次完整运行内部计时为 4.11 秒（不含 Python 导入；不是其他机器的耗时承诺）。当前重评 NPRE 为 0.199183，PFCR 为 0.996664。`archive_comparison.json` 单列原归档单种子数值及与当前结果的差异。

![论文规模固定布局的实际重评结果](results/paper_sioux/figures/layout.png)

```text
outputs/paper_sioux/
├─ figures/                    layout.png, recoverability.png
├─ metrics.json                metrics.csv
├─ layout.json                 archive_comparison.json
├─ config.resolved.json        manifest.json
├─ inputs/                     冻结路网、转移矩阵、路径与来源
└─ validation.json
```

```text
python main.py validate --input outputs/paper_sioux
python main.py plot --input outputs/paper_sioux --output outputs/redraw
```

`validate` 检查完整冻结路径集、来源摘要和结果约束，不等于独立复现全部论文实验。再次运行请换一个输出目录。`configs/paper_sioux_imperfect.json` 还提供论文中检出率 0.6 的另一归档布局，保持相同完整样本规模。

## 从论文的三条路径算例开始

```text
python examples/paper_toy.py --output outputs/paper_toy
```

这个附录 A 精确算例从三条路径的先验概率 0.5、0.3、0.2 开始，输出传感器放在路段 2、3、4 时的观测概率、后验概率、先验熵、平均后验熵、NPRE 和 PFCR。检出率 1.0 对应论文给出的四舍五入数值；0.75 明确标为在同一算例上的精确延伸。可以配合介绍视频查看 `toy_results.json` 与 `toy_npre.png`。

## 可选数值诊断与小型安装自检

```text
python main.py run --config configs/paper_sioux.json --output outputs/checked_paper --numerical-checks
```

此开关在求解前检查暂态继续核的谱半径 `rho(Q)`，以及实际系数矩阵 `I-Q` 或 `I-Q.T` 的无穷范数倒条件数，并保存 `numerical_diagnostics.json`。确认不满足暂态性、近奇异（`rcond <= 1e-10`）或未能可靠确认时停止评价，不会自动改转移概率。范围与状态见[数值诊断说明](docs/reproduction.md#optional-numerical-analysis)。

如果只想做小型安装与搜索自检：

```text
python main.py run --config configs/demo.json --output outputs/quickcheck
```

它使用 4 个 OD、8 次布局评价，搜索/最终评价合计 1,280 条路径。原[自检输出](results/demo/) 保留，并与论文规模算例区分。`configs/sioux_reference.json` 则是较大的当前内核搜索预设（300 次评价、检出率 0.75），不是论文主表复现，本轮未完整运行。更新后的 44 项回归测试通过。

## 仓库里有什么

核心代码位于 `rlprm/`；`configs/` 保存运行设置；`data/` 提供小型网络和模型生成的仿真样本；`results/` 保留精选实验表格、布局、图及来源清单；`tests/` 是数值与科学口径回归。

精选论文归档包括准确率—覆盖率曲面、与主实验对齐的行为参数/OD 先验敏感性、历史运行的紧凑指标与布局，以及扩展性计时。下面是保存的论文归档图，与新运行的小仿真分开：

![Sioux Falls 行为先验敏感性](results/sioux/beta/sf_beta_reoptimization.png)

不重新优化，也可以从保存的 beta/OD 先验汇总表重绘两张图：

```text
python main.py plot --input results --output outputs/paper_figures
```

输出 `beta_sensitivity.png/.pdf`、`od_prior_concentration.png/.pdf` 和重绘清单。程序直接读取保存的均值与标准差，不重新估计它们，也不代表全部论文图表均已重新生成。

[下载项目介绍视频（10 分 09 秒，英文配音、中英字幕）](https://github.com/QiuSuan/RLPRM/releases)。

## 使用时需要知道的范围

默认观测是传感器记录的有序 link 标签。额外保留初始原点是否检出的标记 F，会引入额外信息，不是普通 raw 观测的自动修复。

分析 segment 表达式等于物理路径熵需要论文所述识别条件；一般情况下应按近似及其适用范围解释。布局结果是给定预算下找到的最佳解，不承诺全局最优。不同路径支持下的指标、不同 OD 权重和检出率不能不加区分地比较。详细定义见 [指标说明](docs/method.md)。

`results/` 中历史论文结果与后来的固定布局复评分开保存。后者不等于把全部布局优化重跑了一次。上海原始轨迹和模型权重未收入本仓库，现有上海表格属于真实数据案例的派生结果，不能称为仿真真值。

## 引用与许可

论文作者：Shuhan Qiu、Guoyang Qin、Chaoteng Wu、Melvin Wong、Xuejian Chen、Jian Sun。

论文题目：*Measuring the recoverability of all individual vehicle paths with incomplete and imperfect roadside vehicle identification sensors*。Transportation Research Part C: Emerging Technologies，第 194 卷（2027），文章号 106098。[DOI](https://doi.org/10.1016/j.trc.2026.106098)。软件引用信息见 `CITATION.cff`。

当前为发布候选，代码许可证等待作者选择，尚未授予开源再利用许可。数据条款和第三方归属分别见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)，不能因仓库公开就推断所有数据和代码均可任意再分发。
