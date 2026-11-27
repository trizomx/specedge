"""Test or chat with a local Qwen3 model, or launch one SpecEdge client."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

DRAFT_MODEL = "Qwen/Qwen3-1.7B"
CHAT_MAX_NEW_TOKENS = 256


def clean_chat_text(text):
    # The fast tokenizer requires valid UTF-8, but terminal input can contain
    # isolated surrogate code points when decoding pasted bytes.
    return re.sub(r"[\ud800-\udfff]", "\ufffd", text)


def load_model(model_name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="cuda:0",
    ).eval()
    return tokenizer, model


def cuda_device(torch):
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check Windows NVIDIA driver and WSL GPU access.")
    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(device)} | Torch: {torch.__version__} | CUDA: {torch.version.cuda}")
    return device


def chat_inputs(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=True, return_tensors="pt",
    )


def smoke(model_name):
    import torch

    device = cuda_device(torch)
    torch.ones(8, device=device).sum().item()
    torch.cuda.reset_peak_memory_stats(device)

    tokenizer, model = load_model(model_name)
    inputs = chat_inputs(
        tokenizer, [{"role": "user", "content": "用一句话解释什么是云计算。"}],
    ).to(device)
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=32, do_sample=False,
            temperature=None, top_p=None, top_k=None,
        )
    torch.cuda.synchronize(device)
    generated = output[0, inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    if not answer:
        raise SystemExit("Model returned no visible text.")
    print(f"Text: {answer}")
    used = torch.cuda.max_memory_allocated(device) / 2**30
    reserved = torch.cuda.max_memory_reserved(device) / 2**30
    print(f"PASS | output_tokens={generated.numel()} | peak_allocated_GiB={used:.2f} | peak_reserved_GiB={reserved:.2f}")


def chat(model_name):
    import torch

    device = cuda_device(torch)
    print(f"正在加载 {model_name}…", flush=True)
    tokenizer, model = load_model(model_name)
    print("可以开始对话。/reset 开新对话，/exit 退出。")
    history = []
    while True:
        prompt = input("你：").strip()
        if prompt == "/exit":
            return
        if prompt == "/reset":
            history.clear()
            print("已开始新对话。")
            continue
        if not prompt:
            continue
        messages = [*history, {"role": "user", "content": clean_chat_text(prompt)}]
        try:
            inputs = chat_inputs(tokenizer, messages)
        except TypeError as error:
            if "TextEncodeInput" not in str(error):
                raise
            print(f"分词失败，请重输这句话，或输入 /reset 后重试。\n{error}")
            continue
        prompt_tokens = inputs["input_ids"].shape[1]
        if prompt_tokens > 2048:
            print("对话超过 2048 个输入 token。请缩短问题，或输入 /reset 开新对话。")
            continue
        with torch.inference_mode():
            output = model.generate(
                **inputs.to(device), max_new_tokens=CHAT_MAX_NEW_TOKENS, do_sample=True,
                temperature=0.7, top_p=0.8, top_k=20,
            )
        tokens = output[0, prompt_tokens:]
        answer = clean_chat_text(tokenizer.decode(tokens, skip_special_tokens=True).strip())
        if not answer:
            print("模型没有生成可见文字，请再试一次。")
            continue
        print(f"模型：{answer}")
        if tokens.numel() == CHAT_MAX_NEW_TOKENS:
            print(f"本轮达到 {CHAT_MAX_NEW_TOKENS} 个新 token 的上限，可以追问「继续」。")
        history = [*messages, {"role": "assistant", "content": answer}]


def run_client(config_path):
    import yaml

    src = Path.cwd() / "src"
    entry = src / "script" / "client.py"
    if not entry.is_file():
        raise SystemExit("Run this command from the root of the SpecEdge checkout.")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if cfg["server"]["num_clients"] != 1:
        raise SystemExit("Set server.num_clients: 1 on the verifier and in this configuration.")
    base, client = cfg["base"], cfg["client"]
    values = {
        key.upper(): base[key] for key in ("result_path", "exp_name", "seed", "max_len", "dtype")
    }
    values.update({
        key.upper(): client[key] for key in (
            "host", "draft_model", "dataset", "reasoning", "req_offset", "sample_req_cnt",
            "max_n_beams", "max_beam_len", "max_branch_width", "max_budget",
            "max_new_tokens", "max_request_num",
        )
    })
    values.update({f"PROACTIVE_{key.upper()}": value for key, value in client["proactive"].items()})
    values.update(
        OPTIMIZATION=cfg["opt"], PROCESS_NAME=f'{client["process_name"]}_0',
        DEVICE="cuda:0", CLIENT_IDX=0, NUM_CLIENTS=cfg["server"]["num_clients"],
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(src), env.get("PYTHONPATH")) if p)
    env.update({f"SPECEDGE_{key}": str(value) for key, value in values.items()})
    options = ["-O"] if int(cfg["opt"]) >= 1 else []
    return subprocess.call([sys.executable, *options, str(entry)], env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    smoke_parser = commands.add_parser("smoke", help="Generate text on CUDA without contacting a verifier.")
    smoke_parser.add_argument("--model", default=DRAFT_MODEL, help=f"Model ID or local path (default: {DRAFT_MODEL}).")
    chat_parser = commands.add_parser("chat", help="Chat with a local model on CUDA.")
    chat_parser.add_argument("--model", default=DRAFT_MODEL, help=f"Model ID or local path (default: {DRAFT_MODEL}).")
    run = commands.add_parser("run", help="Connect the local draft to a running verifier.")
    run.add_argument("config", type=Path)
    args = parser.parse_args()
    if args.command == "smoke":
        smoke(args.model)
        return 0
    if args.command == "chat":
        try:
            chat(args.model)
        except (EOFError, KeyboardInterrupt):
            print()
        return 0
    return run_client(args.config)


if __name__ == "__main__":
    sys.exit(main())
