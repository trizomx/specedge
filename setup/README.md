# GPU environment

Run commands from the repository root. The archived launchers use Linux, NVIDIA CUDA, BF16 weights, and upstream SpecEdge revision `1edcaf02ffc41a7b57726450c5357ed216a3b9bc`. The remote draft machine used Ubuntu under WSL on an RTX 5060 (8 GB). The verifier used an A100-SXM4 (40 GB).

## A100

```bash
bash experiments/00-target-only/a100_14b_bf16_baseline_v2.sh --prepare --model-dir /workspace/models/Qwen3-14B-ms
bash setup/cloud_draft_0.6B_install.sh
/workspace/specedge-a100-bf16/upstream/.venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-1.7B", local_dir="/workspace/models/Qwen3-1.7B")'
```

The first command installs the pinned upstream environment and prepares the verifier weights. The next two prepare the smaller models for colocated runs. Set a different weight directory with the options in the corresponding launcher's `--help`.

## RTX 5060

In Ubuntu WSL, with the NVIDIA Windows driver, Git and uv available, prepare the upstream checkout and its environment. Use an existing checkout at the pinned revision if already installed.

```bash
git clone https://github.com/kaist-ina/specedge.git ~/specedge
git -C ~/specedge checkout --detach 1edcaf02ffc41a7b57726450c5357ed216a3b9bc
(cd ~/specedge && uv sync --locked --no-install-project)
bash setup/local5060_draft_0.6B_install.sh
~/specedge/.venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-1.7B")'
```

For cross-machine experiments start the A100 verifier first. Set `ENDPOINT` on the RTX 5060 to the reachable host and mapped TCP port. Access should be restricted to the experiment clients because the gRPC listener is unauthenticated. For colocated experiments the launchers manage their own local processes.

[Upstream source at the experimental revision](https://github.com/kaist-ina/specedge/tree/1edcaf02ffc41a7b57726450c5357ed216a3b9bc)
