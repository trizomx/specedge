# SpecEdge cooperative decoding on an A100 and an RTX 5060

This artifact examines how draft placement, tree depth and communication delay affect speculative decoding with a Qwen3-14B BF16 verifier. The study covers in-process execution, colocated gRPC, and a remote RTX 5060 draft client. Eight collaborative experiments contribute 67 configurations. Each uses the same 60 SpecBench prompts. A separate target-only reference brings the total to 4,080 request observations.

[Chinese overview and experiment index](README.md) · [GPU setup](setup/README.md) · [Experimental methods (Chinese)](docs/methodology.md) · [Results and figures (Chinese)](docs/results.md)

**Workshop report (version 2)**　[English PDF](report/SpecEdge-Workshop-EN.pdf) · [Chinese PDF](report/SpecEdge-Workshop-ZH.pdf) · [Source and version history](report/)

## System and implementation

![Three deployments share an A100 verifier. The draft runs in the same process, in a separate process on that GPU, or on a remote RTX 5060.](docs/figures/deployment.svg)

Both draft workers in experiment 07 share the RTX 5060. In experiment 08 both drafts share the A100 with the verifier. Each worker owns a separate request and exchanges candidates and verification replies along the indicated path.

Candidate-tree construction, target verification and proactive drafting come from [upstream SpecEdge](https://github.com/kaist-ina/specedge/tree/1edcaf02ffc41a7b57726450c5357ed216a3b9bc). This study adds the following experimental infrastructure.

| Implementation | Source | Evidence |
|---|---|---|
| Run matched prompts across three paths and time eligible output tokens | [Request timing and accounting](https://github.com/trizomx/specedge/blob/1be1e0da5dbf1dc2f139cbfc7fdc727e903b869e/experiments/01-inprocess-depth/a100_14b_bf16_single_gpu_inprocess_full_2_7_t07_v3.sh#L449-L456) | [In-process](experiments/01-inprocess-depth/summary.csv) · [loopback gRPC](experiments/02-grpc-depth/summary.csv) · [remote](experiments/04-wan-depth/summary.csv) |
| Hold traffic in both directions and record the applied delay | [Bidirectional proxy](https://github.com/trizomx/specedge/blob/1be1e0da5dbf1dc2f139cbfc7fdc727e903b869e/experiments/05-rtt-sweep/a100_14b_bf16_grpc_delay_full_8_t07_v3.sh#L522-L553) | [Directional holds and verifier timing across eight RTT levels](experiments/05-rtt-sweep/summary.csv) |
| Allocate requests by fixed ownership or transactional queue claims | [Queue and claim implementation](https://github.com/trizomx/specedge/blob/1be1e0da5dbf1dc2f139cbfc7fdc727e903b869e/experiments/08-colocated-dual-draft/a100_14b_bf16_dual_06b_task8.sh#L167-L193) | [Per-client finish times](docs/data/completion.csv). The colocated finish gap fell from **4.04 s** to **0.56 s** with little change in batch throughput. |
| Validate request identities, timing and fixed-depth output digests across RTT levels | [Offline checks](https://github.com/trizomx/specedge/blob/1be1e0da5dbf1dc2f139cbfc7fdc727e903b869e/analysis/verify.py#L30-L73) | [Per-request depth-by-RTT measurements](experiments/06-depth-rtt/requests.csv) |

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

The [historical archive](https://github.com/trizomx/specedge/tree/legacy-q6/archive) contains the earlier A100 greedy controls and RTX 5090 Q6 study.

## Acknowledgments and citation

We thank Jinwoo Park, Seunggeun Cho, and Dongsu Han of KAIST INA Lab for releasing the SpecEdge implementation and experimental configurations. We use their candidate-tree construction, target verification, and proactive drafting mechanisms. This course project adds deployment and timing scripts, a bidirectional delay proxy, two-client work assignment, and per-request validation. [Original repository](https://github.com/kaist-ina/specedge) · [Upstream revision used in this study, `1edcaf02`](https://github.com/kaist-ina/specedge/tree/1edcaf02ffc41a7b57726450c5357ed216a3b9bc) · [Upstream license](docs/UPSTREAM-LICENSE.txt)

**Original paper**　Jinwoo Park, Seunggeun Cho, and Dongsu Han. “SpecEdge: Scalable Edge-Assisted Serving Framework for Interactive LLMs.” *NeurIPS*, 2025. [Conference proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8587069d00a69d0ea498d547fffad6dd-Abstract-Conference.html)

We thank the Qwen team for the model checkpoints and the Spec-Bench authors for the evaluation workload. [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) · [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) · [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) · [Spec-Bench repository](https://github.com/hemingkx/Spec-Bench)
