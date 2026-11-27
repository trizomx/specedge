"""Exercise the existing SpecEdge protobuf contract against a real small Qwen3 GGUF."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct

import grpc
import numpy as np
from transformers import AutoTokenizer

from script.q6_server import Q6Verifier, Worker
from specedge_grpc import specedge_pb2, specedge_pb2_grpc


CONTEXT_SIZE = 256


def packed(values):
    return struct.pack(f"<{len(values)}q", *values)


def request(request_id, prefix_size, tokens, parents, prompt=None):
    slots = list(range(prefix_size, prefix_size + len(tokens)))
    paths = [[0]]
    for row, parent in enumerate(parents, start=1):
        paths.append([*paths[parent], row])
    mask = np.zeros((len(tokens), CONTEXT_SIZE), dtype="<f2")
    mask[:, :prefix_size] = 1
    for row, path in enumerate(paths):
        mask[row, [slots[index] for index in path]] = 1
    return specedge_pb2.ValidateRequest(
        req_idx=request_id, input_ids=packed(tokens), parent_indices=packed([slots[i] for i in parents]),
        position_ids=packed([prefix_size + len(path) - 1 for path in paths]),
        cache_seq_indices=packed(slots), attention_mask=mask.tobytes(),
        prefill=prompt is not None, prefix=prompt,
    )


def decode(stub, message):
    reply = stub.Validate(message, timeout=30)
    assert reply.prefill == int(message.prefill)
    return np.frombuffer(reply.selection, dtype="<i8").tolist()


def expect_error(stub, message, expected_code):
    try:
        decode(stub, message)
    except grpc.RpcError as error:
        assert error.code() == expected_code, error
    else:
        raise AssertionError(f"Expected {expected_code}")


def exercise(stub, tokenizer, reference):
    def next_token(tokens):
        size = len(tokens) - 1
        reference.call("reset", size, *tokens[:-1])
        return reference.call("step", tokens[-1], size)[0]

    stub.Sync(specedge_pb2.SyncRequest(), timeout=10)
    for request_id, prompt in enumerate(("The capital of France is", "中国的首都是"), start=1):
        ids = tokenizer.encode(prompt)
        prefix_size = len(ids) - 1
        good = next_token(ids)
        bonus = next_token([*ids, good])
        wrong = (good + 1) % 100000
        wrong_child = (bonus + 1) % 100000
        tree = [ids[-1], wrong, good, wrong_child]
        expected = [
            good, next_token([*ids, wrong]), bonus, next_token([*ids, good, wrong_child]),
        ]
        expect_error(
            stub, request(request_id, prefix_size, tree, [0, 0, 2]),
            grpc.StatusCode.FAILED_PRECONDITION,
        )
        assert decode(stub, request(request_id, prefix_size, tree, [0, 0, 2], prompt)) == expected
        bad_mask = request(request_id, prefix_size + 2, [bonus], [])
        bad_mask.attention_mask = bytes(len(bad_mask.attention_mask))
        expect_error(stub, bad_mask, grpc.StatusCode.INVALID_ARGUMENT)
        ids.append(good)
        for _ in range(3):
            state = request(request_id, len(ids), [bonus], [])
            ids.append(bonus)
            bonus = next_token(ids)
            assert decode(stub, state) == [bonus]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    args = parser.parse_args()
    settings = (args.worker, args.model, 0, CONTEXT_SIZE, 8)
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", legacy=False)
    worker = Worker(*settings)
    reference = Worker(*settings)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            server = grpc.server(pool)
            verifier = Q6Verifier(worker, tokenizer, CONTEXT_SIZE, 8)
            specedge_pb2_grpc.add_SpecEdgeServiceServicer_to_server(verifier, server)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            try:
                with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
                    exercise(specedge_pb2_grpc.SpecEdgeServiceStub(channel), tokenizer, reference)
            finally:
                server.stop(0).wait()
    finally:
        worker.close()
        reference.close()
    print("PASS: gRPC candidate order, branch acceptance, rollback, continuation and request reset")


if __name__ == "__main__":
    main()
