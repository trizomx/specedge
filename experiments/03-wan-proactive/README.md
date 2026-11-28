# Wan Proactive

One RTX 5060 drafts over a real network for the A100 verifier. Draft model size: 1.7B. Each condition uses 60 requests.

From this directory, after [environment preparation](../../setup/README.md), run

```bash
# A100
bash a100_14b_bf16_cross_server_t07_v4.sh --port 8800
# RTX 5060 (WSL)
bash a100_14b_bf16_cross_client_t07_v4.sh "$ENDPOINT" --task proactive --full
```

[Condition summary](summary.csv) · [Per-request measurements](requests.csv) · [Measurement definitions](../../docs/methodology.md)
