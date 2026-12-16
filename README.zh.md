<div align="center">

# kaisetsu

**把每一步讲清楚的粉末衍射精修软件。**

一边精修，一边说明正在调整什么、结果该怎么看的 Rietveld / PDF / MEM 分析工具。<br>
（*kaisetsu* 源自日语“解说”。）

[日本語](README.md) | [English](README.en.md) | 中文

[![Release](https://img.shields.io/github/v/release/kinjo-tohoku/kaisetsu?label=release)](https://github.com/kinjo-tohoku/kaisetsu/releases/latest)
[![CI](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml/badge.svg)](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**[下载 Windows 版](https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe)** — 免费、无需管理员权限、MIT 许可证

![用“数据 → 首次精修（向导）”自动精修附带的氟磷灰石示例数据](docs/images/demo_zh.gif)

附带的氟磷灰石 Ca5(PO4)3F 示例数据（实验室 Cu Kα）。原本偏离的计算曲线从 Rwp 71.7% 一路贴合到 8.4%，实际耗时一分多钟（视频为快进）。<br>
图中显示观测值（点）、计算值（线）与差值（下方曲线），窗口底部显示日志与 χ² 的变化。

</div>

## 看看视频里的精修日志

刚在课题组接触 Rietveld 精修时，手写输入文件、等仪器电脑空出来固然让人头疼，更常见的是另一道坎：程序终于跑完了，屏幕上一堆数字，身边却没人能告诉你这结果到底算不算靠谱。

上面视频中的那次自动精修，kaisetsu 实际输出的日志如下：

```text
[标度与背景] 完成：变量 13 个  Rwp = 23.172%  χ² = 17.100
[晶胞参数与峰位] 完成：变量 16 个  Rwp = 10.775%  χ² = 3.700
[峰宽 U, V, X, Y] 完成：变量 21 个  Rwp = 9.251%  χ² = 2.729
[原子坐标] 完成：变量 33 个  Rwp = 8.740%  χ² = 2.441
[原子位移参数] 完成：变量 40 个  Rwp = 8.435%  χ² = 2.277
完成：Rwp = 8.435%  χ² = 2.277
Le Bail（无结构）的 Rwp = 7.39%。与 Rietveld 的 8.44% 相差很小，剩余残差是峰形和背景的极限
注意：h0：33.06° 处反射的观测强度高于计算值（残差为最强峰的 6%）。请怀疑占位率、择优取向或第二相的重叠
```

日志按阶段记录了每一步让 Rwp 下降了多少，精修结束后还会自动做两项检查：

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

- **直接读取仪器文件**：支持 Rigaku（`.ras` / `.rasx` / `.asc`）、Bruker（`.raw`）、PANalytical（`.xrdml`）、GSAS、RIETAN、FullProf 以及常见文本格式（`.xy` / `.csv` 等）。
- **Rietveld 精修**：支持两相及以上混合物与质量分数、择优取向、表面粗糙度、各向异性峰展宽。
- **结构未知时**：用 Le Bail / Pawley 法先确定晶胞参数和峰形。
- **残差检查**：将未归属峰和弥散峰的候选连同 d 值列成一览表。
- **更进一步的分析**：支持 PDF（原子对分布函数）、MEM 电子密度（可用 VESTA 查看）、TOF 中子以及变温等系列数据。
- **批处理与多语言**：命令行和 Python 可以调用同样的计算引擎；界面支持日语、英语和简体中文。

## 计算结果验证

为了确认计算数值可靠，kaisetsu 使用相同的公开数据和相同的精修步骤，与 GSAS-II（5.7.4）做了逐项对照。以下是公开 PbSO4 数据的结果：

| 数据 | kaisetsu（Rwp） | GSAS-II（Rwp） |
|---|---|---|
| X 射线 | 9.86% | 10.03% |
| 中子 | 4.34% | 4.35% |

两组数据中，晶胞参数和原子坐标都在 3 倍标准不确定度以内一致。PDF 拟合也与 `diffpy.pdffit2` 进行了对比。完整的验证记录存放在 [docs/validation](docs/validation)（日语），每次代码变更都会运行 900 多项自动测试。

## 目前还不能做的

- **不做物相鉴定**：无法从数据库里检索样品含有哪些物相，CIF 需要自行准备（可在免费的 [COD](https://www.crystallography.net/cod/) 中查找）。
- **Windows 以外没有安装程序**：macOS 和 Linux 需通过 Python 安装（见[安装说明](docs/user-guide/zh/install.md)）。
- **不支持 Bruker 的 `.brml` 格式**：请先导出为 `.raw` 或 `.xy` 再读取。
- **不支持磁结构**。
- **目前处于 0.1 版本阶段**：如果遇到异常结果，欢迎在 [Issues](https://github.com/kinjo-tohoku/kaisetsu/issues) 中反馈。

## 命令行、Python 与相关文档

- 命令行的中文说明：[用户指南](docs/user-guide/zh/getting-started.md)的 7h 节
- 命令行调用、Python 脚本用法及从源码运行：[开发者说明](docs/developer.md)（日语）
- 后续计划与设计文档：[ROADMAP](docs/ROADMAP.md)（日语）

## 许可证

免费开源，采用 MIT 许可证（[LICENSE](LICENSE)），可用于企业与商业用途。随附第三方库的许可证见发行包中的 `THIRD_PARTY_LICENSES.txt`，示例数据的出处见 [data/public/README.md](data/public/README.md)。
