# Wan Dual Draft

Two draft clients share one RTX 5060 and one remote A100 verifier. Draft model size: 0.6B. Each condition uses 60 requests.

From this directory, after [environment preparation](../../setup/README.md), run

```bash
# A100
bash a100_14b_bf16_5060_06b_task7.sh server
# RTX 5060 (WSL)
bash a100_14b_bf16_5060_06b_task7.sh client --endpoint "$ENDPOINT"
```

[Condition summary](summary.csv) · [Per-request measurements](requests.csv) · [Measurement definitions](../../docs/methodology.md)
