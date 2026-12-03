"""Measure one outstanding scatter/gather transfer between two Linux processes."""
import argparse
from contextlib import ExitStack
import hashlib
import math
import mmap
import multiprocessing
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
import socket
import time
import zlib

from kvfabric_native import SharedBufferPool, transfer_buffers


def pattern(part, size):
    return hashlib.shake_128(part.to_bytes(4, "little")).digest(size)


def receive_message(pipe):
    if not pipe.poll(30):
        raise TimeoutError("transfer acknowledgement timed out")
    return pipe.recv()


def pool_parts(pool, slot, args):
    start = slot * pool.stride
    view = memoryview(pool)
    return [view[start + i*args.part_bytes:start + (i+1)*args.part_bytes] for i in range(args.parts)]


def receiver(pipe, stream, mapping, args):
    size = args.parts * args.part_bytes
    pool = None
    if args.backend == "pool":
        pool = SharedBufferPool.open(receive_message(pipe), 2, size)
    buffers = [] if pool else [bytearray(args.part_bytes) for _ in range(args.parts)]
    crc = [zlib.crc32(pattern(i, args.part_bytes)[1:]) for i in range(args.parts)] if args.consume else []
    pipe.send("ready")
    for seq in range(-4, args.iterations + 1):
        if seq == 0:
            start_cpu = time.process_time()
        if receive_message(pipe) != seq:
            raise ValueError("unexpected batch header")
        if stream is not None:
            transfer_buffers(buffers, write=False, socket_fd=stream.fileno())
        done, descriptor = receive_message(pipe)
        if done != seq:
            raise ValueError("unexpected completion")
        if mapping is not None:
            transfer_buffers(buffers, write=False, region=mapping)
        elif args.backend == "shm-temp":
            segment = SharedMemory(descriptor)
            try:
                transfer_buffers(buffers, write=False, region=segment.buf)
            finally:
                segment.close()
        elif pool:
            slot, generation = descriptor
            pool.begin_read(slot, generation, f"{seq+4:032x}", size)
            buffers = pool_parts(pool, slot, args)
        if args.consume:
            for i, buf in enumerate(buffers):
                if buf[0] != (i + seq) % 256 or zlib.crc32(memoryview(buf)[1:]) != crc[i]:
                    raise ValueError("consumer checksum mismatch")
        if seq in (-4, args.iterations):
            for part, buffer in enumerate(buffers):
                expected = bytearray(pattern(part, args.part_bytes))
                expected[0] = (part + seq) % 256
                if buffer != expected:
                    raise ValueError(f"incorrect payload in part {part}")
        if pool:
            buffers.clear()
            pool.release(slot, generation)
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
        elif args.backend == "shm":
            mapping = stack.enter_context(mmap.mmap(-1, args.parts * args.part_bytes))
        elif args.backend == "shm-temp":
            # A common tracker prevents the two forked Python 3.12 processes
            # from independently unlinking the same per-request segment.
            resource_tracker.ensure_running()
        control, peer = (stack.enter_context(end) for end in ctx.Pipe())
        proc = ctx.Process(target=receiver, args=(peer, consumer, mapping, args))
        proc.start()
        peer.close()
        if consumer is not None:
            consumer.close()
        try:
            size = args.parts * args.part_bytes
            pool = None
            if args.backend == "pool":
                pool = SharedBufferPool.create(2, size)
                control.send(pool.name)
            else:
                pages = [bytearray(pattern(i, args.part_bytes)) for i in range(args.parts)]
            if receive_message(control) != "ready":
                raise ValueError("receiver setup failed")
            if pool:
                pool.unlink()
            samples = []
            for seq in range(-4, args.iterations + 1):
                if seq == 0:
                    start_cpu = time.process_time()
                    start = time.perf_counter()
                t0 = time.perf_counter_ns()
                descriptor, segment = None, None
                if pool:
                    slot, generation = pool.acquire(f"{seq+4:032x}", size)
                    pages = pool_parts(pool, slot, args)
                    if generation == 1:
                        for i, page in enumerate(pages):
                            page[:] = pattern(i, args.part_bytes)
                    descriptor = (slot, generation)
                for i, page in enumerate(pages):
                    page[0] = (i + seq) % 256
                control.send(seq)
                if sender is not None:
                    transfer_buffers(pages, write=True, socket_fd=sender.fileno())
                elif mapping is not None:
                    transfer_buffers(pages, write=True, region=mapping)
                elif pool:
                    pool.publish(slot, generation)
                else:
                    segment = SharedMemory(create=True, size=size)
                    descriptor = segment.name
                try:
                    if segment is not None:
                        transfer_buffers(pages, write=True, region=segment.buf)
                    control.send((seq, descriptor))
                    if receive_message(control) != seq:
                        raise ValueError("incorrect acknowledgement")
                finally:
                    if segment is not None:
                        segment.close()
                        segment.unlink()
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
    parser.add_argument("backend", choices=["tcp", "shm", "shm-temp", "pool"])
    parser.add_argument("--consume", action="store_true", help="scan and check the entire payload before every ACK")
    parser.add_argument("--parts", type=int, default=4)
    parser.add_argument("--part-bytes", type=int, default=1 << 20)
    parser.add_argument("--iterations", type=int, default=500)
    args = parser.parse_args()
    if min(args.parts, args.part_bytes, args.iterations) <= 0:
        parser.error("parts, part-bytes and iterations must be positive")
    measure(args)
