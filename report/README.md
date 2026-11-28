# Workshop report · 项目报告

## 第二版 · Version 2

[English PDF · 7 pages](v2/SpecEdge-Workshop-EN-v2.pdf) · [中文 PDF · 6 页](v2/SpecEdge-Workshop-ZH-v2.pdf) · [LaTeX 与绘图源码](v2/source/)

第二版采用六幅黑白矢量图，并对照 SpecEdge 原论文表 1 的服务器吞吐基线和图 10 的树深选择。作者栏沿用课程项目名称。

从仓库根目录进入 `report/v2/source/`，运行 `tectonic paper.tex` 或 `tectonic paper-zh.tex` 编译。目录内附中英文插图。如需从归档数据重新绘图，在该目录使用安装了 Matplotlib 和中文字体的 Python 运行 `python figures.py ../../..`。

## 初稿 · First draft

[English draft (PDF)](SpecEdge-Workshop-EN.pdf) · [中文初稿（PDF）](SpecEdge-Workshop-ZH.pdf)

| 版本 | 页数 | LaTeX 入口 |
| --- | ---: | --- |
| English | 7 | [paper.tex](source/paper.tex) |
| 中文 | 6 | [paper-zh.tex](source/paper-zh.tex) |

从本目录复现排版时，进入 `source/`，运行 `tectonic paper.tex` 或 `tectonic paper-zh.tex`。矢量插图随源码提供。字体和 XeLaTeX 编译说明见 [BUILD.txt](source/BUILD.txt)。作者栏保留课程项目占位名称。
