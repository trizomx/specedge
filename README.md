# SpecEdge 协同推理的部署与性能研究

基于 SpecEdge 的 Qwen3-14B BF16 实验，研究两个问题：草稿模型与验证模型放在哪里，每次验证前应起草多深的候选树？我们在 NVIDIA A100-SXM4 40 GB 和 RTX 5060 8 GB 上实现并比较进程内、同卡 gRPC 和真实跨机三种部署，随后测量网络延迟及并发草稿对系统的影响。

**实验范围**　8 项协同实验，67 组配置，每组使用相同的 60 条 SpecBench 请求，另有 1 组无草稿参考。公开数据包含 4,080 次逐请求观测。实验 01–08 连续编号，00 为独立参考基线。

[English overview](README.en.md) · [实验方法](docs/methodology.md) · [结果分析](docs/results.md) · [环境准备](setup/README.md) · [SpecEdge 上游](https://github.com/kaist-ina/specedge/tree/1edcaf02ffc41a7b57726450c5357ed216a3b9bc)

**项目报告（第二版）**　[英文 PDF](report/SpecEdge-Workshop-EN.pdf) · [中文 PDF](report/SpecEdge-Workshop-ZH.pdf) · [源码与版本记录](report/)

## 系统与实现

![三种部署共用 A100 上的 14B 验证器。草稿可位于同一进程、同卡的另一进程，或远端 RTX 5060。](docs/figures/deployment.svg)

实验 07 的两个草稿进程都在同一张 5060 上。实验 08 则让两份草稿与验证器共用一张 A100。图中箭头表示一轮候选提交和验证回复；两个客户端并发时各自推进独立请求。

候选树生成、目标验证和主动起草模式沿用上游 SpecEdge。本项目实现了部署、扰动、调度与计量工具。下表将每项实现直接对应到可检查的结果。

| 本项目实现 | 实现入口 | 数据证据 |
|---|---|---|
| 在三种路径上运行相同提示，按有效输出 token 统计请求耗时 | [请求时间与输出计数](https://github.com/trizomx/specedge/blob/1be1e0da5dbf1dc2f139cbfc7fdc727e903b869e/experiments/01-inprocess-depth/a100_14b_bf16_single_gpu_inprocess_full_2_7_t07_v3.sh#L449-L456) | [进程内扫描](experiments/01-inprocess-depth/summary.csv) · [同卡 gRPC 扫描](experiments/02-grpc-depth/summary.csv) · [跨机对照](experiments/04-wan-depth/summary.csv) |
| 在两个方向分别保持流量，记录实际附加延迟 | [双向代理](https://github.com/trizomx/specedge/blob/1be1e0da5dbf1dc2f139cbfc7fdc727e903b869e/experiments/05-rtt-sweep/a100_14b_bf16_grpc_delay_full_8_t07_v3.sh#L522-L553) | [八档 RTT 的去程、回程保持时间及验证耗时](experiments/05-rtt-sweep/summary.csv) |
| 用事务领取独立请求，对照固定分配与共享队列 | [队列与领取逻辑](https://github.com/trizomx/specedge/blob/1be1e0da5dbf1dc2f139cbfc7fdc727e903b869e/experiments/08-colocated-dual-draft/a100_14b_bf16_dual_06b_task8.sh#L167-L193) | [逐客户端完工时刻](docs/data/completion.csv)。同卡完工差从 **4.04 s** 缩至 **0.56 s**，整批吞吐几乎持平。 |
| 逐条件核验请求身份、计时及固定深度下跨 RTT 的输出摘要 | [离线校验](https://github.com/trizomx/specedge/blob/1be1e0da5dbf1dc2f139cbfc7fdc727e903b869e/analysis/verify.py#L30-L73) | [深度 × RTT 的逐请求记录](experiments/06-depth-rtt/requests.csv) |

## 主要结果

| 研究问题 | 实测结果 |
|---|---|
| 同卡执行路径 | 0.6B、深度 4 时，进程内为 **29.19 ms/token**，同卡 gRPC 为 **43.50 ms/token**。 |
| 真实跨机验证 | 1.7B 的树深从 4 增至 6，验证轮数从 **1,000 降至 900**，每 token 用时从 **63.73 增至 67.38 ms**。 |
| 额外 RTT 与树深 | 注入 100 ms 往返延迟时，深度 2→7 使每 token 用时从 **71.33 降至 52.45 ms**，首 token 中位等待约从 **305 增至 371 ms**。 |
| 并发草稿与调度 | 同一张 5060 上，单草稿、双草稿固定分配、双草稿共享队列的整批吞吐分别为 **16.51、14.63、15.31 token/s**。 |

![同卡部署的两种执行路径中两个草稿模型的树深扫描](docs/figures/topology-depth.svg)

**图 1.** 两个子图采用相同的纵轴尺度。0.6B 在两种路径下均以深度 4 取得本轮最低用时。1.7B 的较低用时分别出现在进程内深度 3–4 与同卡 gRPC 深度 7。

## 实验索引

| 实验 | 改变的因素 | 配置数 |
|---|---|---:|
| [00 · 无草稿参考](experiments/00-target-only/) | A100 单独运行 14B，贪心解码 | 1 |
| [01 · 进程内树深](experiments/01-inprocess-depth/) | 两个草稿模型 × 深度 2–7 | 12 |
| [02 · 同卡 gRPC 树深](experiments/02-grpc-depth/) | 同样的模型和树深，改用本机 gRPC | 12 |
| [03 · 跨机主动草稿](experiments/03-wan-proactive/) | disabled / excluded / included | 3 |
| [04 · 跨机树深](experiments/04-wan-depth/) | included，深度 4 / 6 | 2 |
| [05 · 额外 RTT](experiments/05-rtt-sweep/) | 固定深度 4，额外 RTT 0–200 ms | 8 |
| [06 · 树深 × RTT](experiments/06-depth-rtt/) | 深度 2–7 × 额外 RTT 0 / 20 / 50 / 100 ms | 24 |
| [07 · 跨机双草稿](experiments/07-wan-dual-draft/) | 单 5060 上单草稿与两种双草稿调度 | 3 |
| [08 · 同卡双草稿](experiments/08-colocated-dual-draft/) | 14B 与一个或两个 0.6B 共享 A100 | 3 |

## 复核与复现

在仓库根目录执行以下命令即可复核统计量并重新绘图，无需 GPU。实际推理的环境和启动命令见对应实验目录。

```bash
python3 analysis/verify.py
python3 analysis/subgroups.py
uv run --no-project --with matplotlib python analysis/figures.py
```

无草稿参考使用温度 0 和上游生成周期计时；协同实验使用验证温度 0.7 和请求计时。单客户端每 token 用时与双客户端整批吞吐的计算方式见方法页。

早期 A100 BF16 温度 0 对照与 RTX 5090 Q6 实验另见[完整历史归档](https://github.com/trizomx/specedge/tree/legacy-q6/archive)。

## 致谢与引用

感谢 KAIST INA Lab 的 Jinwoo Park、Seunggeun Cho 和 Dongsu Han 公开 SpecEdge 的实现与实验配置。本文档中的候选树构建、目标模型验证和主动起草机制沿用其工作。本课程项目在此基础上实现了部署与计时脚本、双向延迟代理、双客户端任务分配和逐请求校验。[原作者仓库](https://github.com/kaist-ina/specedge) · [本实验使用的上游提交 `1edcaf02`](https://github.com/kaist-ina/specedge/tree/1edcaf02ffc41a7b57726450c5357ed216a3b9bc) · [上游许可全文](docs/UPSTREAM-LICENSE.txt)

**原论文**　Jinwoo Park, Seunggeun Cho, and Dongsu Han. “SpecEdge: Scalable Edge-Assisted Serving Framework for Interactive LLMs.” *NeurIPS*, 2025. [会议论文页面](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8587069d00a69d0ea498d547fffad6dd-Abstract-Conference.html)

感谢 Qwen 团队发布本实验使用的模型，以及 Spec-Bench 作者公开评测工作负载。[Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) · [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) · [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [Spec-Bench 仓库](https://github.com/hemingkx/Spec-Bench)
