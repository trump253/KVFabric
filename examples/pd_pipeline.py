"""One persistent TCP connection and one or two reusable host chunks per worker."""
from contextlib import nullcontext
import hashlib
import resource
import socket
import struct
from time import perf_counter, process_time

import torch
from kvfabric_native import transfer_buffers
from pd_buffers import cache_tensors, checked, validate_layout


# UUID, sequence and payload size, all in network order.
HEADER = struct.Struct("!16sII")


def byte_chunks(tensors, capacity):
    """Partition the logical manifest byte stream without concatenating device tensors."""
    chunks, pieces, size = [], [], 0
    for tensor in tensors.values():
        data = tensor.contiguous().view(torch.uint8).view(-1)
        offset = 0
        while offset < data.numel():
            count = min(capacity - size, data.numel() - offset)
            pieces.append((size, data.narrow(0, offset, count)))
            size += count
            offset += count
            if size == capacity:
                chunks.append((size, pieces))
                pieces, size = [], 0
    if size:
        chunks.append((size, pieces))
    return chunks


class ChunkedTCP:
    def __init__(self, role, shapes, dtype, device, args, limit):
        self.shapes, self.dtype, self.device, self.limit = shapes, dtype, device, limit
        self.capacity = args.chunk_kib * 1024
        self.pipeline = args.pipeline
        pinned = args.pinned and device.startswith("cuda")
        self.stream = torch.cuda.Stream(device=device) if pinned else None
        self.slots = [torch.empty(self.capacity, dtype=torch.uint8, pin_memory=pinned)
                      for _ in range(2 if self.pipeline else 1)]
        self.views = [memoryview(slot.numpy()) for slot in self.slots]
        self.listener = None
        self.address = None
        if role == "D":
            self.listener = socket.create_server((args.data_address, 0), backlog=1)
            self.listener.settimeout(30)
            self.address = self.listener.getsockname()
        self.sock = None
        self.connections = 0
        self.fault = args.check_disconnect
        self.stats = {}

    def connect(self):
        if self.sock is None:
            self.sock = (self.listener.accept()[0] if self.listener else
                         socket.create_connection(tuple(self.address), timeout=30))
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.connections += 1

    def disconnect(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def close(self):
        self.disconnect()
        if self.listener is not None:
            self.listener.close()

    def describe(self, cache):
        layout, size, tensors = cache_tensors(cache, self.shapes, self.limit)
        return {"layout": layout, "size": size, "chunk_bytes": self.capacity}, tensors

    def read(self, manifest, rid):
        # Accept even a rejected first manifest so both sides discard the same stream.
        self.connect()
        dtypes = validate_layout(manifest, self.shapes, self.dtype, self.limit)
        checked(manifest["chunk_bytes"] == self.capacity, "unexpected TCP chunk size")
        tensors = {key: torch.empty(shape, dtype=dtypes[key], device=self.device)
                   for key, shape in self.shapes.items()}
        self.transfer(rid, tensors, write=False)
        return tensors

    def transfer(self, rid, tensors, write):
        self.connect()
        chunks = byte_chunks(tensors, self.capacity)
        digest = hashlib.sha256()
        tag = bytes.fromhex(rid)
        events, io_times = [], []
        cpu = process_time()
        started = perf_counter()
        if self.stream is not None:
            # Covers the forward and any contiguous conversion/allocation on the model stream.
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            origin = torch.cuda.Event(enable_timing=True)
            earliest = perf_counter()
            origin.record(self.stream)
            origin.synchronize()
            latest = perf_counter()

        def copy_chunk(index):
            _, pieces = chunks[index]
            slot = self.slots[index % len(self.slots)]
            if self.stream is not None:
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record(self.stream)
            for offset, device in pieces:
                host = slot.narrow(0, offset, device.numel())
                dst, src = (host, device) if write else (device, host)
                dst.copy_(src, non_blocking=self.stream is not None)
            if self.stream is not None:
                end.record(self.stream)
                events.append((start, end))

        def wait_copy(index):
            if self.stream is not None:
                events[index][1].synchronize()

        # The Python loop owns the socket. The copy stream can advance the other slot
        # while the current host chunk is hashed and consumed by the native TCP call.
        scope = torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
        try:
            with scope:
                for index, (size, _) in enumerate(chunks):
                    view = self.views[index % len(self.slots)][:size]
                    if write:
                        if not self.pipeline or index == 0:
                            copy_chunk(index)
                        wait_copy(index)
                        digest.update(view)
                        if self.pipeline and index + 1 < len(chunks):
                            copy_chunk(index + 1)
                        header = HEADER.pack(tag, index, size)
                    else:
                        if index >= len(self.slots):
                            wait_copy(index - len(self.slots))
                        header = bytearray(HEADER.size)
                    mark = torch.cuda.nvtx.range("PD chunk send" if write else "PD chunk receive") if self.stream else nullcontext()
                    with mark:
                        begin = perf_counter()
                        transfer_buffers([header, view], write=write, socket_fd=self.sock.fileno())
                        io_times.append((begin, perf_counter()))
                    if write and self.fault:
                        self.fault = False
                        raise ConnectionAbortedError("injected disconnect after first chunk")
                    if not write:
                        checked(HEADER.unpack(header) == (tag, index, size), "invalid TCP chunk")
                        digest.update(view)
                        copy_chunk(index)
                trailer = digest.digest() if write else bytearray(digest.digest_size)
                transfer_buffers([trailer], write=write, socket_fd=self.sock.fileno())
                checked(trailer == digest.digest(), "handoff checksum mismatch")
        finally:
            # Invalid header, digest, timeout or partial I/O can follow queued DMA.
            if self.stream is not None:
                self.stream.synchronize()

        dma = [(origin.elapsed_time(a) / 1000, origin.elapsed_time(b) / 1000)
               for a, b in events]
        # Both interval lists are ordered and nonoverlapping within each local worker.
        io_index, overlap = 0, 0.0
        for a, b in dma:
            # Use only the interior common to every placement of the CUDA anchor
            # inside its host bracket. Per-worker clocks never cross machines.
            start, end = latest + a, earliest + b
            while io_index < len(io_times) and io_times[io_index][1] <= start:
                io_index += 1
            j = io_index
            while j < len(io_times) and io_times[j][0] < end:
                a, b = io_times[j]
                overlap += max(0, min(b, end) - max(a, start))
                j += 1
        self.stats = dict(chunks=len(chunks), connections=self.connections,
                          slot_bytes=self.capacity * len(self.slots),
                          dma_ms=1000*sum(b-a for a, b in dma),
                          anchor_us=(latest-earliest)*1e6 if events else 0,
                          io_ms=1000*sum(b-a for a, b in io_times),
                          overlap_ms=1000*overlap, wall_ms=1000*(perf_counter()-started),
                          cpu_ms=1000*(process_time()-cpu),
                          peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
