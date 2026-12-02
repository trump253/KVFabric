"""Measure one outstanding scatter/gather transfer between two Linux processes."""
import argparse
from contextlib import ExitStack
import hashlib
import math
import mmap
import multiprocessing
import socket
import time

from kvfabric_native import transfer_buffers


def pattern(part, size):
    return hashlib.shake_128(part.to_bytes(4, "little")).digest(size)


def receive_message(pipe):
    if not pipe.poll(30):
        raise TimeoutError("transfer acknowledgement timed out")
    return pipe.recv()


def receiver(pipe, stream, mapping, args):
    buffers = [bytearray(args.part_bytes) for _ in range(args.parts)]
    pipe.send("ready")
    for seq in range(-4, args.iterations + 1):
        if seq == 0:
            start_cpu = time.process_time()
        if receive_message(pipe) != seq:
            raise ValueError("unexpected batch header")
        if stream is not None:
            transfer_buffers(buffers, write=False, socket_fd=stream.fileno())
        if receive_message(pipe) != seq:
            raise ValueError("unexpected completion")
        if mapping is not None:
            transfer_buffers(buffers, write=False, region=mapping)
        if seq in (-4, args.iterations):
            for part, buffer in enumerate(buffers):
                expected = bytearray(pattern(part, args.part_bytes))
                expected[0] = (part + seq) % 256
                if buffer != expected:
                    raise ValueError(f"incorrect payload in part {part}")
        pipe.send(seq)
        if seq == args.iterations - 1:
            cpu = time.process_time() - start_cpu
    pipe.send(cpu)


def measure(args):
    # Fork inherits the established TCP sockets or MAP_SHARED mapping.
    # The two private sets of page buffers are allocated after the fork.
    ctx = multiprocessing.get_context("fork")
    with ExitStack() as stack:
        sender, consumer, mapping = None, None, None
        if args.backend == "tcp":
            with socket.create_server(("127.0.0.1", 0)) as listener:
                sender = stack.enter_context(socket.create_connection(listener.getsockname()))
                consumer = stack.enter_context(listener.accept()[0])
        else:
            mapping = stack.enter_context(mmap.mmap(-1, args.parts * args.part_bytes))
        control, peer = (stack.enter_context(end) for end in ctx.Pipe())
        proc = ctx.Process(target=receiver, args=(peer, consumer, mapping, args))
        proc.start()
        peer.close()
        if consumer is not None:
            consumer.close()
        try:
            pages = [bytearray(pattern(i, args.part_bytes)) for i in range(args.parts)]
            if receive_message(control) != "ready":
                raise ValueError("receiver setup failed")
            samples = []
            for seq in range(-4, args.iterations + 1):
                for i, page in enumerate(pages):
                    page[0] = (i + seq) % 256
                if seq == 0:
                    start_cpu = time.process_time()
                    start = time.perf_counter()
                t0 = time.perf_counter_ns()
                control.send(seq)
                if sender is not None:
                    transfer_buffers(pages, write=True, socket_fd=sender.fileno())
                else:
                    transfer_buffers(pages, write=True, region=mapping)
                control.send(seq)
                if receive_message(control) != seq:
                    raise ValueError("incorrect acknowledgement")
                if 0 <= seq < args.iterations:
                    samples.append((time.perf_counter_ns() - t0) / 1000)
                if seq == args.iterations - 1:
                    elapsed = time.perf_counter() - start
                    cpu = time.process_time() - start_cpu
            peer_cpu = receive_message(control)
            proc.join(5)
            if proc.exitcode != 0:
                raise RuntimeError(f"receiver exit status {proc.exitcode}")
        finally:
            if proc.is_alive():
                proc.kill()
            proc.join()
        samples.sort()
        gib = args.part_bytes * args.parts * args.iterations / 2**30
        print("backend,parts,part_bytes,iterations,GiB_s,p50_us,p99_us,send_cpu_ms_GiB,recv_cpu_ms_GiB")
        print(f"{args.backend},{args.parts},{args.part_bytes},{args.iterations},{gib/elapsed:.3f},"
              f"{samples[math.ceil(.50 * len(samples)) - 1]:.1f},"
              f"{samples[math.ceil(.99 * len(samples)) - 1]:.1f},{cpu*1000/gib:.1f},{peer_cpu*1000/gib:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["tcp", "shm"])
    parser.add_argument("--parts", type=int, default=4)
    parser.add_argument("--part-bytes", type=int, default=1 << 20)
    parser.add_argument("--iterations", type=int, default=500)
    args = parser.parse_args()
    if min(args.parts, args.part_bytes, args.iterations) <= 0:
        parser.error("parts, part-bytes and iterations must be positive")
    measure(args)
