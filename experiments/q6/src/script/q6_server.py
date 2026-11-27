"""Run a single-client, greedy SpecEdge verifier with a native GGUF worker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
import subprocess
from time import perf_counter

import grpc
import numpy as np
from transformers import AutoTokenizer
import yaml

from specedge_grpc import specedge_pb2, specedge_pb2_grpc


class Worker:
    def __init__(self, binary, model, gpu_layers, max_len, max_nodes):
        self.process = subprocess.Popen(
            [str(binary.resolve()), str(model.resolve()), str(gpu_layers), str(max_len), str(max_nodes)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        try:
            self._receive()
        except RuntimeError:
            self.close()
            raise

    def _receive(self):
        line = self.process.stdout.readline()
        status, _, payload = line.strip().partition(" ")
        if status != "OK":
            raise RuntimeError(payload or "native worker exited or sent an invalid response")
        return [int(value) for value in payload.split()]

    def call(self, action, *values):
        try:
            self.process.stdin.write(" ".join(map(str, (action, *values))) + "\n")
            self.process.stdin.flush()
        except BrokenPipeError as error:
            raise RuntimeError("native worker exited") from error
        return self._receive()

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()


class CandidateTree:
    def __init__(self, request, max_len, max_nodes):
        self.tokens = np.frombuffer(request.input_ids, dtype="<i8").tolist()
        self.positions = np.frombuffer(request.position_ids, dtype="<i8").tolist()
        slots = np.frombuffer(request.cache_seq_indices, dtype="<i8").tolist()
        parent_slots = np.frombuffer(request.parent_indices, dtype="<i8").tolist()
        count = len(self.tokens)
        if not 1 <= count <= max_nodes or len(slots) != count or len(self.positions) != count:
            raise ValueError("invalid candidate tree dimensions")
        if len(parent_slots) != count - 1 or sorted(set(slots)) != slots:
            raise ValueError("candidate slots and parents must describe one ordered tree")
        self.prefix_length = slots[0]
        if not 0 <= self.prefix_length <= slots[-1] < max_len:
            raise ValueError("candidate slot outside configured context")

        rows_by_slot = {slot: index for index, slot in enumerate(slots)}
        self.parents = [rows_by_slot.get(slot, -1) for slot in parent_slots]
        paths = [(0,)]
        for node, parent in enumerate(self.parents, start=1):
            if not 0 <= parent < node:
                raise ValueError("parent must be an earlier candidate")
            paths.append((*paths[parent], node))
        self.paths = paths

        mask = np.frombuffer(request.attention_mask, dtype="<f2").reshape(count, max_len)
        root = self.prefix_length
        if not np.all(mask[:, :root] == 1) or not np.all((mask == 0) | (mask == 1)):
            raise ValueError("expected binary masks with a shared visible prefix")
        for node, path in enumerate(paths):
            if self.positions[node] != root + len(path) - 1:
                raise ValueError("candidate position differs from its tree depth")
            if (np.flatnonzero(mask[node, root:]) + root).tolist() != [slots[index] for index in path]:
                raise ValueError("attention mask does not match the candidate's ancestor path")

        parents = set(self.parents)
        leaves = [node for node in range(count) if node not in parents]
        self.num_leaves = len(leaves)
        self.memberships = [[] for _ in slots]
        for sequence, leaf in enumerate(leaves, start=1):
            for node in paths[leaf]:
                self.memberships[node].append(sequence)

    def evaluate(self, worker):
        values = [self.prefix_length, self.num_leaves, len(self.tokens)]
        for token, position, sequences in zip(self.tokens, self.positions, self.memberships, strict=True):
            values.extend((token, position, len(sequences), *sequences))
        selection = worker.call("eval", *values)
        if len(selection) != len(self.tokens):
            raise RuntimeError("native worker returned the wrong number of candidate results")

        accepted = [True]
        winner = 0
        for node, parent in enumerate(self.parents, start=1):
            matched = accepted[parent] and self.tokens[node] == selection[parent]
            accepted.append(matched)
            if matched and len(self.paths[node]) > len(self.paths[winner]):
                winner = node
        kept_length = self.prefix_length + len(self.paths[winner])
        worker.call("keep", self.memberships[winner][0], kept_length)
        return selection, kept_length, selection[winner], len(self.paths[winner]) - 1


class Q6Verifier(specedge_pb2_grpc.SpecEdgeServiceServicer):
    def __init__(self, worker, tokenizer, max_len, max_nodes):
        self.worker = worker
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.max_nodes = max_nodes
        self.state = None

    def Sync(self, request, context):
        return specedge_pb2.SyncResponse()

    def Validate(self, request, context):
        started = perf_counter()
        if request.client_idx != 0:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "expected client_idx=0")
        try:
            tree = CandidateTree(request, self.max_len, self.max_nodes)
            if request.prefill:
                if not request.prefix:
                    raise ValueError("prefill requires the rendered prompt")
                prompt = self.tokenizer.encode(request.prefix)
                if len(prompt) != tree.prefix_length + 1 or prompt[-1] != tree.tokens[0]:
                    raise ValueError("prompt tokens do not match the initial tree root")
            elif self.state != (request.req_idx, tree.prefix_length, tree.tokens[0]):
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, "root does not match the retained request")
        except ValueError as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))

        try:
            if request.prefill:
                self.worker.call("reset", len(prompt) - 1, *prompt[:-1])
            selection, length, bonus, accepted = tree.evaluate(self.worker)
        except (RuntimeError, OSError):
            self.state = None
            logging.exception("Q6 inference failed for request %s", request.req_idx)
            context.abort(grpc.StatusCode.INTERNAL, "Q6 inference failed; start with a new prefill")
        self.state = (request.req_idx, length, bonus)
        logging.info(
            "request=%d prefill=%s candidates=%d accepted_draft=%d elapsed_ms=%.3f",
            request.req_idx, request.prefill, len(tree.tokens), accepted, (perf_counter() - started) * 1000,
        )
        return specedge_pb2.ValidateResponse(
            selection=np.asarray(selection, dtype="<i8").tobytes(),
            prefill=int(request.prefill),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="Path to the local Q6_K GGUF")
    parser.add_argument("--gpu-layers", type=int, default=999, help="Use 0 for CPU-only testing")
    parser.add_argument("--bind", default="127.0.0.1:8000")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    server_config = config["server"]
    if (
        server_config["num_clients"] != 1 or server_config["max_batch_size"] != 1
        or server_config["temperature"] != 0 or server_config.get("cache_prefill", False)
        or config["base"]["dtype"] != "fp16"
        or config["client"]["proactive"]["type"] != "disabled"
    ):
        parser.error(
            "Q6 mode requires one client, batch size 1, temperature 0, FP16 masks, "
            "cache_prefill=false and proactive.type=disabled"
        )
    max_len = config["base"]["max_len"]
    max_nodes = config["client"]["max_budget"] + 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tokenizer = AutoTokenizer.from_pretrained(config["client"]["draft_model"], legacy=False)
    worker = Worker(args.worker, args.model, args.gpu_layers, max_len, max_nodes)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            server = grpc.server(executor)
            verifier = Q6Verifier(worker, tokenizer, max_len, max_nodes)
            specedge_pb2_grpc.add_SpecEdgeServiceServicer_to_server(verifier, server)
            server.add_insecure_port(args.bind)
            server.start()
            logging.info("Q6 verifier ready at %s", args.bind)
            try:
                server.wait_for_termination()
            except KeyboardInterrupt:
                server.stop(0).wait()
    finally:
        worker.close()


if __name__ == "__main__":
    main()
