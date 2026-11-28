# SpecEdge cooperative decoding on an A100 and an RTX 5060

This artifact examines how draft placement, tree depth and communication delay affect speculative decoding with a Qwen3-14B BF16 verifier. The study covers in-process execution, colocated gRPC, and a remote RTX 5060 draft client. Eight collaborative experiments contribute 67 configurations. Each uses the same 60 SpecBench prompts. A separate target-only reference brings the total to 4,080 request observations.

[Chinese overview and experiment index](README.md) · [GPU setup](setup/README.md) · [Experimental methods (Chinese)](docs/methodology.md) · [Results and figures (Chinese)](docs/results.md)

## Reading the results

- With a 0.6B draft at depth four, in-process execution took 29.19 ms/token and loopback gRPC took 43.50 ms/token. The difference includes scheduling and execution costs across both paths.
- In the WAN experiment, increasing depth from four to six reduced verification rounds from 1,000 to 900. Time per token nevertheless increased from 63.73 to 67.38 ms. The fraction of non-prefill rounds reusing proactive work fell from 12.34% to 6.07%.
- Across the colocated delay sweep, server-side elapsed time fell as injected RTT increased. Temporal separation of draft and verifier work is one possible explanation. The recorded timers cannot isolate GPU contention.
- A shared work queue brought the clients' final completion times closer together in both dual-client deployments. On the A100, the shared clients produced 1,711 and 1,710 tokens; whole-batch throughput remained close to fixed assignment.

The greedy reference uses temperature zero and upstream generation-cycle timing. Collaborative runs use verifier temperature 0.7 and request-level timing. Each configuration represents one workload pass. Category means are descriptive and the category sample sizes vary from one to ten prompts. Experiment 08 archives the colocated dual-draft run originally recorded as task 9.

## Reproduce the analysis

From the repository root, run

```bash
python3 analysis/verify.py
python3 analysis/subgroups.py
uv run --no-project --with matplotlib python analysis/figures.py
```

The first command verifies the published summaries against the request records. The second regenerates the category and client completion tables. The third renders the SVG figures. Each experiment directory provides per-request measurements and instructions for invoking its GPU launcher.
