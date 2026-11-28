# Colocated Dual Draft

One A100 hosts the target and all draft clients. Draft model size: 0.6B. Each condition uses 60 requests.

From this directory, after [environment preparation](../../setup/README.md), run

```bash
bash a100_14b_bf16_dual_06b_task9.sh
```

[Condition summary](summary.csv) · [Per-request measurements](requests.csv) · [Measurement definitions](../../docs/methodology.md)
