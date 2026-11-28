# RTX 5090 与 Qwen3-14B Q6_K

RTX 5090 运行 GGUF 目标模型，原型将 SpecEdge 验证请求接入 llama.cpp CUDA worker。在已经确认 GPU 加载的三轮正式运行中，每轮 60 条、对照输出合计 3,422 个 token。较早的慢速试跑没有纳入统计。

| 部署 | 对照 token/s | 首 token 中位延迟 | 与无草稿基线逐条 token 匹配 |
|---|---:|---:|---:|
| 5090 无草稿 | 100.67 | 29.74 ms | 参考序列 |
| 5090 同卡 1.7B 草稿 | 35.16 | 164.01 ms | 45 / 60 |
| RTX 5060 远端 1.7B 草稿 | 18.26 | 386.73 ms | 39 / 60 |

![三种 Q6 部署的输出速率及首 token 等待](../figures/q6-deployment.svg)

两种草稿配置采用共同长度或 EOS 对齐的 comparison 计时。总输出数量相同仍可生成不同序列；匹配计数已对照原始 token ID 核验。这三组单次记录支持描述本实现的性能和一致性，无法分离量化、执行后端和部署差异各自的贡献。

三份目标端日志均记录 RTX 5090、41/41 层卸载和 CUDA 模型缓冲区。证据节选在同目录。服务端原型和构建代码位于 experiments/q6；复现实验时用 scripts 中带 CUDA 检查的服务脚本，先准备与运行配置相符的模型和网络。跨机启动器要求显式提供自己的 `--host HOST:PORT`。无草稿基线正式取样间隔为 8。

[条件汇总](conditions.csv) · [逐请求记录](requests.csv) · [GPU 日志节选](gpu-evidence.txt) · [启动脚本](scripts/) · [验证端原型](../../experiments/q6/)
