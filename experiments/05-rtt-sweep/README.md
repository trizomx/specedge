# Rtt Sweep

A loopback proxy delays traffic in each direction by half the configured extra RTT. Draft model size: 1.7B. Each condition uses 60 requests.

From this directory, after [environment preparation](../../setup/README.md), run

```bash
bash a100_14b_bf16_grpc_delay_full_8_t07_v3.sh
```

[Condition summary](summary.csv) · [Per-request measurements](requests.csv) · [Measurement definitions](../../docs/methodology.md)
