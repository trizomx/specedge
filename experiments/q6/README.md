# SpecEdge Q6 短测

云端用 Qwen3-14B Q6_K GGUF 做验证，本地用 Qwen3-1.7B FP16 做草稿。当前版本支持单客户端、贪心解码，关闭主动草稿和预计算 KV 缓存。

## 云端单机安装和短测

在带 NVIDIA 驱动的 Ubuntu x86-64 实例上运行：

```bash
python3 script/cloud5090_14B_q6.py install --root "$HOME/specedge-cloud"
python3 script/cloud5090_14B_q6.py smoke --root "$HOME/specedge-cloud"
```

## 联机验证文件

`config/`、`script/`、`src/` 和 `tests/` 里的文件按相同路径复制到 SpecEdge 上游仓库的 `1edcaf02ffc41a7b57726450c5357ed216a3b9bc` 工作树。草稿端在上游仓库根目录应用 `client-tree-order.patch`，保留候选树的父子顺序。

用 llama.cpp `b12810` 的源码头文件和同版本库构建 worker。云端运行 `PYTHONPATH=src python -m script.q6_server --help` 查看入口，单卡基线入口是 `PYTHONPATH=src python -m script.q6_baseline --help`。验证端默认监听 `127.0.0.1:8000`，可用 SSH 端口转发从草稿端连接。
