# SpecEdge 协同推理的部署与性能研究

基于 SpecEdge 的 Qwen3-14B BF16 实验，研究两个问题：草稿模型与验证模型放在哪里，每次验证前应起草多深的候选树？我们在 NVIDIA A100-SXM4 40 GB 和 RTX 5060 8 GB 上实现并比较进程内、同卡 gRPC 和真实跨机三种部署，随后测量网络延迟及并发草稿对系统的影响。

**实验范围**　8 项协同实验，67 组配置，每组使用相同的 60 条 SpecBench 请求，另有 1 组无草稿参考。公开数据包含 4,080 次逐请求观测。实验 01–08 连续编号，00 为独立参考基线。

[English overview](README.en.md) · [实验方法](docs/methodology.md) · [结果分析](docs/results.md) · [环境准备](setup/README.md) · [SpecEdge 上游](https://github.com/kaist-ina/specedge/tree/1edcaf02ffc41a7b57726450c5357ed216a3b9bc)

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

无草稿参考使用温度 0 和上游生成周期计时；协同实验使用验证温度 0.7 和请求计时。单客户端每 token 用时与双客户端整批吞吐的计算方式见方法页。早期 5090 Q6 工程保存在[历史快照](https://github.com/trizomx/specedge/tree/3b9eab8e2123e0b6e55e83518852a1c7f45b227d)。
