<div align="center">

# kaisetsu

**带解说的精修**

一边精修，一边说明正在调整什么、结果该怎么看的 Rietveld / PDF / MEM 分析工具。<br>
（*kaisetsu* 源自日语“解说”。）

[日本語](README.md) | [English](README.en.md) | 中文

[![Release](https://img.shields.io/github/v/release/kinjo-tohoku/kaisetsu?label=release)](https://github.com/kinjo-tohoku/kaisetsu/releases/latest)
[![CI](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml/badge.svg)](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**[下载 Windows 版](https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe)**<br>
免费、无需管理员权限、MIT 许可证

![用“数据 → 首次精修（向导）”自动精修附带的氟磷灰石示例数据](docs/images/demo_zh.gif)

附带的氟磷灰石 Ca5(PO4)3F 示例数据（实验室 Cu Kα）。原本偏离的计算曲线从 Rwp 71.7% 一路贴合到 8.4%，实际耗时约一分钟（视频为快进）。<br>
图中显示观测值（点）、计算值（线）与差值（下方曲线），窗口底部显示日志与 χ² 的变化。

</div>

## 看看视频里的精修日志

刚在课题组接触 Rietveld 精修时，手写输入文件、等仪器电脑空出来固然让人头疼，更常见的是另一道坎：程序终于跑完了，屏幕上一堆数字，身边却没人能告诉你这结果到底算不算靠谱。

上面视频中的那次自动精修，kaisetsu 实际输出的日志如下（省略了每次迭代的行和部分阶段）：

```text
[标度与背景] 完成：变量 13 个  Rwp = 23.172%  χ² = 17.100
[晶胞参数与峰位] 完成：变量 16 个  Rwp = 10.775%  χ² = 3.700
[峰宽 U, V, X, Y] 完成：变量 21 个  Rwp = 9.251%  χ² = 2.729
  流程“标准”阶段“尝试去掉 Kα2”：去掉 Kα2 没有改善（Rwp 9.25% → 29.15%）。保留 Kα2 继续
[原子坐标] 完成：变量 33 个  Rwp = 8.740%  χ² = 2.441
[原子位移参数] 完成：变量 40 个  Rwp = 8.435%  χ² = 2.277
  流程“标准”阶段“检查结构参数”：所精修的原子坐标和原子位移参数可以由这组数据确定
  流程“标准”阶段“尝试不对称性”：精修不对称性 SH/L 没有改善（Rwp 8.44% → 8.43%，残差减少 +0.22%，判据 2.91%）。保留仪器设置中的值继续
  数据能确定到什么程度：这组数据确定了晶胞参数的数值以及所精修的结构参数
    物相 Fluorapatite
      晶胞参数：已确定（标准不确定度在长度的 0.00048% 以内）
      原子坐标：已确定（Ca1、Ca2、P、O1、O2、O3）
      原子位移参数：已确定（Ca1、Ca2、P、O1、O2、O3、F）
完成：Rwp = 8.435%  χ² = 2.277
Le Bail（无结构）的 Rwp = 7.39%。与 Rietveld 的 8.44% 相差很小，剩余残差是峰形和背景的极限
注意：h0：33.06° 处反射的观测强度高于计算值（残差为最强峰的 6%）。请怀疑占位率、择优取向或第二相的重叠
```

日志按阶段记录了每一步让 Rwp 下降了多少。中途的尝试（去掉 Kα2、精修不对称性）只有在拟合变好时才采用，不采用时会写明理由。结束时给出以下三项：

- **数据能确定到什么程度**：按物相说明晶胞参数、原子坐标和原子位移参数是由这组数据确定了，还是无法确定而恢复为初始值并固定。统计不足的数据会给出例如“这组数据只能确定到物相含量和晶胞参数”这样的结论。
- **与 Le Bail 自动对比**：用不使用结构模型的 Le Bail 拟合算出下限（7.39%），再与 Rietveld 结果对比，判断剩余残差是来自晶体结构，还是峰形和背景本身的极限。
- **定位未拟合好的峰**：遇到观测与计算不符的反射时，直接标出角度和残差占比，并给出下一步该排查的方向。

## 在自己的电脑上试试

在 Windows 上运行安装程序即可开始。手头还没有自己的数据也没关系，程序自带包括上面氟磷灰石在内的练习用示例数据。

1. 运行 [Windows 安装程序](https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe)，启动 kaisetsu（无需管理员权限）。
2. 打开菜单 **数据 → 首次精修（向导）**，依次选好三项：**测量数据、CIF、仪器**。
3. 剩下的由程序自动完成，按“标度与背景 → 晶胞参数 → 峰宽 → 原子坐标 → 原子位移参数”的顺序推进。

详细用法请见[用户指南](docs/user-guide/zh/getting-started.md)（在程序中按 `F1` 也能打开）。如果安装时弹出警告，或想在 macOS / Linux 上使用，请参阅[安装说明](docs/user-guide/zh/install.md)。首次启动后可在 **视图 → “言語 / Language / 语言” → 中文(简体)** 中切换界面语言，重启生效。

## 能做什么

跑通第一次精修后，课题组日常的衍射分析也可以继续在这里完成：

- **直接读取仪器文件**：支持 Rigaku（`.ras` / `.rasx` / `.asc`）、Bruker（`.raw`）、PANalytical（`.xrdml`）、GSAS、RIETAN、FullProf、常见文本格式（`.xy` / `.csv` 等）以及含粉末数据的 CIF（pdCIF）。
- **Rietveld 精修**：支持实验室 X 射线、同步辐射、定波长中子和 TOF 中子数据，以及两相及以上混合物与质量分数、择优取向、表面粗糙度、各向异性峰展宽、键长和键角的软约束。
- **结构未知时**：用 Le Bail / Pawley 法先确定晶胞参数和峰形。
- **结果检查**：将未归属峰和弥散峰的候选连同 d 值列成一览表；还可以改变初始值和校正模型重新求解，检查是否回到同一个答案。
- **深度自动搜索**：逐项尝试择优取向、表面粗糙度、吸收、背景项数等校正，只采用使拟合显著改善的项。
- **磁结构与调制结构**：对中子数据，可从 magCIF 读取磁结构并精修磁矩；也支持只有一个调制波矢的调制结构（位置调制、自旋密度波、螺旋）。
- **PDF 与 MEM**：支持 PDF（原子对分布函数）的精修，以及 MEM 电子密度和核密度（可用 VESTA 查看）。
- **系列数据**：支持变温等系列数据的序列精修，以及多个文件晶胞参数的批量处理。
- **批处理与多语言**：命令行和 Python 可以调用同样的计算引擎；界面支持日语、英语和简体中文。

基本想法、标准流程所做的事以及已经验证的内容，整理在 [kaisetsu 介绍](docs/introduction.md)（日语）中。

## 计算结果验证

为了确认计算数值可靠，kaisetsu 使用相同的公开数据和相同的精修步骤，与 GSAS-II（5.7.4）做了逐项对照。以下是公开 PbSO4 数据的结果：

| 数据 | kaisetsu（Rwp） | GSAS-II（Rwp） |
|---|---|---|
| X 射线 | 9.86% | 10.03% |
| 中子 | 4.34% | 4.35% |

两组数据中，晶胞参数和原子坐标都在 3 倍标准不确定度以内一致。此外，PDF 与 `diffpy.pdffit2` 和 PDFgui 的解答、MEM 密度与 Dysnomia 例题的结果、磁结构与 FullProf 分别进行了对比。对组成已知的混合物的 208 组公开数据，物相含量与称量值之差的中位数，两个样品分别为 0.5 wt% 和 1.0 wt%。对比结果的一览见 [kaisetsu 介绍](docs/introduction.md)，验证记录存放在 [docs/validation](docs/validation)（均为日语）。每次代码变更都会运行 1500 多项自动测试。

## 目前还不能做的

- **不做物相鉴定**：无法从数据库里检索样品含有哪些物相，CIF 需要自行准备（可在免费的 [COD](https://www.crystallography.net/cod/) 中查找）。
- **不能指定内标**：目前还没有固定混入样品的标准物质的晶胞参数、并据此确定峰位校正的流程。
- **不会自动添加约束**：键长变化较大时会给出提示，但约束需要自己指定。
- **不能处理的结构**：复合晶体，以及有两个以上调制波矢的调制结构。
- **Windows 以外没有安装程序**：macOS 和 Linux 需通过 Python 安装（见[安装说明](docs/user-guide/zh/install.md)）。
- **不支持 Bruker 的 `.brml` 格式**：请先导出为 `.raw` 或 `.xy` 再读取。
- **目前处于 0.1 版本阶段**：如果遇到异常结果，欢迎在 [Issues](https://github.com/kinjo-tohoku/kaisetsu/issues) 中反馈。

## 命令行、Python 与相关文档

- 命令行的中文说明：[用户指南](docs/user-guide/zh/getting-started.md)的 7h 节
- 命令行调用、Python 脚本用法及从源码运行：[开发者说明](docs/developer.md)（日语）
- 后续计划与设计文档：[ROADMAP](docs/ROADMAP.md)（日语）

## 许可证

免费开源，采用 MIT 许可证（[LICENSE](LICENSE)），可用于企业与商业用途。随附第三方库的许可证见发行包中的 `THIRD_PARTY_LICENSES.txt`，示例数据的出处见 [data/public/README.md](data/public/README.md)。
