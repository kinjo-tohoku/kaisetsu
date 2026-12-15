<div align="center">

# kaisetsu

**选好数据和 CIF，剩下的看着就行。**

一边解说正在做什么、一边进行的粉末衍射 Rietveld 精修软件。
（kaisetsu 是日语“解说”的意思。）

[![Release](https://img.shields.io/github/v/release/kinjo-tohoku/kaisetsu?label=release)](https://github.com/kinjo-tohoku/kaisetsu/releases/latest)
[![CI](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml/badge.svg)](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

### [下载 Windows 版](https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe)

免费，无需管理员权限

[日本語](README.md) | [English](README.en.md) | 中文

![用“首次精修”向导自动精修附带的示例数据](docs/images/demo_zh.gif)

正在精修附带的示例数据（氟磷灰石，实验室 Cu Kα）。视频为快进，实际需要一分多钟。<br>
看着 Rwp 一点点降下去，还挺有意思的。

</div>

## 这些情况你遇到过吗？

- 查输入文件该怎么写，一天就过去了
- 分析软件只装在仪器的电脑上，得排队等
- 本来要教你的师兄师姐已经毕业了
- 身边没有人可以问“Rwp 为什么降不下去”
- 程序是跑起来了，但不知道它刚才做了什么

只要中了一条，kaisetsu 大概就适合你。

## 三步开始

1. **安装**。运行[安装程序](https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe)。
2. **选择**。在“数据 → 首次精修（向导）”中选择三项：测量数据、CIF 和仪器。
3. **观看**。程序按 标度与背景 → 晶胞参数 → 峰宽 → 原子坐标 → 原子位移参数 的顺序自动进行。

还没有自己的数据也没关系，程序附带了练习用的示例数据（上面的视频用的就是其中之一）。

- 使用方法：[入门](docs/user-guide/zh/getting-started.md)（在程序中按 F1 也可以阅读）
- 安装时出现警告、在 macOS / Linux 上使用：[安装](docs/user-guide/zh/install.md)
- 语言：视图 → “言語 / Language / 语言” → 中文(简体)，重新启动后生效

## 名副其实：它会解说

kaisetsu 不会只丢给你一堆数字。日志里会写出现在在精修什么、结果该怎么看。上面视频中的那次精修，日志是这样的：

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

最后两行是重点。拟合结束后，程序会自动比较“不使用结构模型时 Rwp 能降到多少”，告诉你剩下的偏差来自结构还是峰形。如果有峰没有拟合好，它还会告诉你接下来该怀疑什么。

## 能做什么

- **直接读取仪器文件**：Rigaku（.ras / .rasx / .asc）、Bruker（.raw）、PANalytical（.xrdml）、GSAS、RIETAN、FullProf、文本（.xy / .csv 等）
- **Rietveld 精修**：两相及以上的混合物与质量分数、择优取向、表面粗糙度、各向异性峰展宽
- **结构未知时**：用 Le Bail / Pawley 只确定晶胞参数和峰形
- **残差检查**：列出未归属峰和弥散峰的候选，并给出 d 值
- **更进一步**：PDF（原子对分布函数）、MEM 电子密度（可用 VESTA 显示）、TOF 中子、变温等系列数据
- **批量处理**：命令行和 Python 可以调用同样的计算
- **日语、英语、简体中文**界面
- **免费**。采用 MIT 许可证，可用于商业用途

## 目前还不能做的

先说清楚。

- 不做物相鉴定（找出样品里有什么）。CIF 需要自己准备，可以在免费的 [COD](https://www.crystallography.net/cod/) 中查找
- Windows 以外没有安装程序（可以通过 Python 安装，见[安装](docs/user-guide/zh/install.md)）
- 不能读取 Bruker 的 .brml（请导出为 .raw 或 .xy）
- 不支持磁结构
- 目前版本还是 0.1。如果结果看起来不对，请在 [Issues](https://github.com/kinjo-tohoku/kaisetsu/issues) 中反馈

## 数值可靠吗？

用相同的数据、相同的步骤在 GSAS-II（5.7.4）中精修，并进行比较。公开的 PbSO4 数据的结果如下：

| | kaisetsu 的 Rwp | GSAS-II 的 Rwp |
|---|---|---|
| X 射线 | 9.86% | 10.03% |
| 中子 | 4.34% | 4.35% |

两种情况下，晶胞参数和原子坐标都在 3 倍标准不确定度以内一致。PDF 拟合与 diffpy.pdffit2 进行了比较。记录见 [docs/validation](docs/validation)（日语），每次修改都会运行 900 多项自动测试。

## 命令行与 Python

```
kaisetsu-cli --lang zh refine sample.kaisetsu.json --csv pattern.csv --cif refined.cif
kaisetsu-cli --lang zh search sample.kaisetsu.json
kaisetsu-cli --help
```

Windows 安装程序会同时安装 `kaisetsu-cli`（通过 Python 安装时命令为 `kaisetsu`）。日志、注意信息和结果摘要使用 `--lang`（或 `KAISETSU_LANG=zh`）指定的语言；导出的 CSV 文件的列名在任何语言下都相同。在 Python 脚本中的用法见[开发者说明](docs/developer.md)（日语）。

## 许可证

MIT（[LICENSE](LICENSE)）。所附库的许可证见发行包中的 `THIRD_PARTY_LICENSES.txt`，示例数据的出处见 [data/public/README.md](data/public/README.md)。
