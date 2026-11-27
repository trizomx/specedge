#!/usr/bin/env python3
"""Install and smoke-test the cloud Qwen3-14B Q6_K model on Linux x86-64."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


LLAMA_TAG = "b12810"
CUDA_BUNDLE = f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64"
RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
ARCHIVES = (
    (f"{CUDA_BUNDLE}.tar.gz", 227286099,
     "896094e79fac3bbb820cda906f0fbd0819ee3abb98fcf707b90d66e043efdc55"),
    (f"cudart-{CUDA_BUNDLE}.tar.gz", 594379618,
     "ec312336301f6ecd3e15e9aee8e1c81003c573705aad83a3a067a2cd077f0818"),
)
MODEL_NAME = "Qwen3-14B-Q6_K.gguf"
MODEL_REV = "530227a7d994db8eca5ab5ced2fb692b614357fd"
MODEL_URL = f"https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/{MODEL_REV}/{MODEL_NAME}"
MODEL_SIZE = 12121937248
MODEL_SHA256 = "ec1f1d1421d7636a23e17645cac6fda39ee4b5f1f11e42eb09238089705ef699"
GIB = 1024 ** 3


def download(url, path, size, digest):
    if path.exists():
        if path.stat().st_size != size:
            raise RuntimeError(f"Cached file has the wrong size: {path}")
        print(f"Using cached {path.name}", flush=True)
        return

    partial = path.with_name(path.name + ".part")
    print(f"Downloading {path.name}", flush=True)
    if not partial.exists() or partial.stat().st_size < size:
        subprocess.run(
            ["curl", "--fail", "--location", "--continue-at", "-", "--retry", "3",
             "--connect-timeout", "20", "--output", str(partial), url],
            check=True,
        )
    print(f"Checking SHA-256 of {path.name}", flush=True)
    checksum = hashlib.sha256()
    with partial.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 ** 2), b""):
            checksum.update(chunk)
    if partial.stat().st_size != size or checksum.hexdigest() != digest:
        raise RuntimeError(f"File verification failed. Move {partial} aside before retrying.")
    partial.replace(path)


def gpu_info():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total",
         "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    )
    if not result.strip():
        raise RuntimeError("nvidia-smi did not report an NVIDIA GPU.")
    uuid, name, driver, memory = (field.strip() for field in result.splitlines()[0].split(","))
    print(f"GPU: {name} | VRAM: {memory} MiB | driver: {driver}", flush=True)
    return uuid


def runtime(root, gpu):
    bundle = root / CUDA_BUNDLE
    binary = bundle / f"llama-{LLAMA_TAG}" / "llama-server"
    libraries = (binary.parent, bundle / f"cudart-{CUDA_BUNDLE}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        part for part in (*map(str, libraries), env.get("LD_LIBRARY_PATH")) if part
    )
    return bundle, binary, env


def install(root, gpu):
    for command in ("curl", "tar"):
        if not shutil.which(command):
            raise RuntimeError(f"Install {command} from your Linux package manager and retry.")

    bundle, binary, env = runtime(root, gpu)
    cache = root / "downloads"
    cache.mkdir(exist_ok=True)
    model = root / MODEL_NAME
    remaining = 0 if model.exists() else MODEL_SIZE
    partial = model.with_name(model.name + ".part")
    if not model.exists() and partial.exists():
        remaining = max(0, remaining - partial.stat().st_size)
    if not bundle.exists():
        remaining += 3 * GIB
    if shutil.disk_usage(root).free < remaining:
        raise RuntimeError(f"Not enough free disk space in {root}. Use --root on the data disk.")
    if not bundle.exists():
        with tempfile.TemporaryDirectory(prefix="unpack-", dir=root) as directory:
            stage = Path(directory)
            for filename, size, digest in ARCHIVES:
                archive = cache / filename
                download(f"{RELEASE}/{filename}", archive, size, digest)
                subprocess.run(["tar", "-xzf", str(archive), "-C", str(stage)], check=True)
            if not (stage / binary.relative_to(bundle)).is_file():
                raise RuntimeError("The NVIDIA release archive did not contain llama-server.")
            stage.rename(bundle)
    devices = subprocess.run(
        [str(binary), "--list-devices"], env=env, text=True, stderr=subprocess.STDOUT,
        stdout=subprocess.PIPE, timeout=45,
    )
    print(devices.stdout.strip(), flush=True)
    if devices.returncode or not re.search(r"\bCUDA0\b", devices.stdout):
        raise RuntimeError("llama.cpp did not list CUDA0. Check the cloud NVIDIA driver.")
    download(MODEL_URL, model, MODEL_SIZE, MODEL_SHA256)
    print(f"INSTALL PASS | release={LLAMA_TAG} | model={model}", flush=True)


@contextmanager
def background(command, **kwargs):
    process = subprocess.Popen(command, **kwargs)
    try:
        yield process
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def smoke(root, gpu, port):
    _, binary, env = runtime(root, gpu)
    model = root / MODEL_NAME
    if not binary.is_file() or not model.is_file() or model.stat().st_size != MODEL_SIZE:
        raise RuntimeError("Run install first with the same --root.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))

    log_root = root / "logs"
    log_root.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="smoke-", dir=log_root))
    server_log = run_dir / "server.log"
    memory_log = run_dir / "vram_mib.txt"
    print(f"Loading {MODEL_NAME} | logs: {run_dir}", flush=True)
    smi = ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    baseline_mib = int(subprocess.check_output(smi, text=True, timeout=15).strip())
    command = [
        str(binary), "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
        "--device", "CUDA0", "--gpu-layers", "all", "--fit", "off",
        "--ctx-size", "2048", "--parallel", "1",
    ]
    base_url = f"http://127.0.0.1:{port}"
    # The local smoke request should also work on images with an HTTP proxy.
    client = build_opener(ProxyHandler({}))
    with server_log.open("w") as server_out, memory_log.open("w") as memory_out:
        with background([*smi, "-lms", "250"], stdout=memory_out) as monitor:
            with background(command, env=env, stdout=server_out, stderr=subprocess.STDOUT) as server:
                started = time.monotonic()
                while time.monotonic() - started < 300:
                    if server.poll() is not None:
                        raise RuntimeError(f"llama-server exited with code {server.returncode}. See {server_log}")
                    try:
                        with client.open(base_url + "/health", timeout=2) as response:
                            if json.load(response).get("status") == "ok":
                                break
                    except HTTPError as error:
                        if error.code != 503:
                            raise
                    except (URLError, TimeoutError):
                        pass
                    time.sleep(1)
                else:
                    raise RuntimeError(f"Model was not ready after 300 seconds. See {server_log}")
                startup_s = time.monotonic() - started
                payload = {
                    "messages": [{"role": "user", "content": "用一句话解释什么是云计算。"}],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "max_tokens": 64, "temperature": 0, "stream": False,
                }
                request = Request(
                    base_url + "/v1/chat/completions",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                started = time.monotonic()
                with client.open(request, timeout=120) as response:
                    completion = json.load(response)
                request_s = time.monotonic() - started
            if monitor.poll() is not None:
                raise RuntimeError("The NVIDIA memory monitor stopped early.")

    answer = completion["choices"][0]["message"]["content"]
    output_tokens = completion["usage"]["completion_tokens"]
    samples = [int(line) for line in memory_log.read_text().splitlines() if line.strip().isdigit()]
    layers = re.search(r"offloaded ([0-9]+)/([0-9]+) layers to GPU", server_log.read_text(errors="replace"))
    if not layers or layers[1] != layers[2] or int(layers[1]) == 0:
        raise RuntimeError(f"Could not confirm that all model layers ran on GPU. See {server_log}")
    if not answer or not answer.strip() or output_tokens < 1 or not samples:
        raise RuntimeError(f"Smoke test needs a visible answer, output tokens and memory samples. See {run_dir}")
    metrics = {
        "model": MODEL_NAME, "llama_release": LLAMA_TAG, "answer": answer,
        "output_tokens": output_tokens, "startup_s": round(startup_s, 3),
        "request_s": round(request_s, 3), "vram_baseline_mib": baseline_mib,
        "vram_sampled_peak_mib": max(samples), "gpu_layers": int(layers[1]),
    }
    (run_dir / "summary.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Text: {answer.strip()}")
    print(f"PASS | output_tokens={output_tokens} | sampled_peak_vram_MiB={max(samples)} | logs={run_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "smoke"))
    parser.add_argument("--root", type=Path, default=Path.home() / "specedge-cloud",
                        help="Runtime, model and log directory on the data disk")
    parser.add_argument("--port", type=int, default=18080, help="Loopback port for smoke")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.exit(1, "This script needs an NVIDIA Linux x86-64 instance.\n")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        root = args.root.expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        gpu = gpu_info()
        if args.action == "install":
            install(root, gpu)
        else:
            smoke(root, gpu, args.port)
    except (OSError, ValueError, RuntimeError, LookupError, subprocess.SubprocessError) as error:
        parser.exit(1, f"FAIL: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nStopped. Use the same --root to retry.\n")


if __name__ == "__main__":
    main()
