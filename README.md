# SpecEdge 早期实验快照

本分支归档两个阶段的个人实验。A100 阶段以原始 BF16 权重、验证温度 0 完成草稿规模、部署方式、树深和延迟对照；RTX 5090 阶段以 Qwen3-14B Q6_K GGUF 完成云端目标模型、同卡双模型和跨机验证。每条数据均可由公开的逐请求记录追溯到对应运行编号。

| 归档 | 已核验的运行条件 | 请求观测 | 内容 |
|---|---:|---:|---|
| [A100 BF16 · 温度 0](archive/a100-final/) | 37 | 2,220 | 无草稿、同卡与跨机、24 组模型与树深对照、八档额外 RTT |
| [RTX 5090 · Q6_K](archive/rtx5090-q6/) | 3 | 180 | 14B 单独运行、同卡 1.7B 草稿、远端 5060 草稿，以及基线 token 核对 |

每个条件使用 60 条请求。A100 无草稿运行与主分支的参考基线共用同一份记录；合并统计时只能计一次。主分支收录验证温度 0.7 的协同实验。历史代码原貌见首次工程提交。

[正式 A100 实验](https://github.com/trizomx/specedge/tree/main) · [原 Q6 实现](experiments/q6/) · [原始工程快照](https://github.com/trizomx/specedge/tree/3b9eab8e2123e0b6e55e83518852a1c7f45b227d)

## 离线复核与绘图

```bash
python3 archive/analysis/verify.py
uv run --no-project --with matplotlib python archive/analysis/figures.py
```
