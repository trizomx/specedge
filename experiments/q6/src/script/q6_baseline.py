"""Measure greedy single-node generation with the same GGUF worker as the verifier."""

import argparse
import json
from pathlib import Path
import random
import time

from transformers import AutoTokenizer
import yaml

from script.q6_server import Worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gpu-layers", type=int, default=999)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    client = config["client"]
    if client["dataset"] != "specbench" or config["server"]["temperature"] != 0:
        parser.error("The Q6 baseline supports SpecBench with temperature 0")
    dataset = Path("data/specbench_prompts.jsonl")
    prompts = [json.loads(row)["turns"][0] for row in dataset.read_text(encoding="utf-8").splitlines() if row]
    stop = None if client["max_request_num"] == -1 else client["max_request_num"]
    order = list(range(len(prompts)))[client["req_offset"]:stop:client["sample_req_cnt"]]
    random.Random(0).shuffle(order)
    limit = client["max_new_tokens"]
    max_len = config["base"]["max_len"]
    if not order or limit < 1:
        parser.error("The configuration must select requests and allow at least one new token")
    tokenizer = AutoTokenizer.from_pretrained(client["draft_model"], legacy=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        worker = Worker(args.worker, args.model, args.gpu_layers, max_len, client["max_budget"] + 1)
        try:
            for request_id in order:
                started = time.perf_counter_ns()
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompts[request_id]}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=client["reasoning"],
                )
                prompt = tokenizer.encode(rendered)
                position = len(prompt) - 1
                if position < 0 or position + limit > max_len:
                    raise ValueError(f"Request {request_id} exceeds the context")
                worker.call("reset", position, *prompt[:-1])
                current = prompt[-1]
                generated = []
                first = 0
                for _ in range(limit):
                    token, = worker.call("step", current, position)
                    position += 1
                    generated.append(token)
                    if not first:
                        first = time.perf_counter_ns()
                    if token == tokenizer.eos_token_id:
                        break
                    current = token
                ended = time.perf_counter_ns()
                output.write(json.dumps({
                    "req_idx": request_id, "output_tokens": len(generated),
                    "token_ids": generated, "ttft_ms": (first - started) / 1e6,
                    "latency_ms": (ended - started) / 1e6,
                }) + "\n")
                output.flush()
        finally:
            worker.close()
    print(f"PASS: wrote {len(order)} requests to {args.output}")


if __name__ == "__main__":
    main()
