# Grpc Depth

Separate processes communicate over loopback gRPC on the A100. Draft model size: 0.6B / 1.7B. Each condition uses 60 requests.

From this directory, after [environment preparation](../../setup/README.md), run

```bash
bash a100_14b_bf16_single_gpu_grpc_full_2_7_t07_v3.sh
```

[Condition summary](summary.csv) · [Per-request measurements](requests.csv) · [Measurement definitions](../../docs/methodology.md)
