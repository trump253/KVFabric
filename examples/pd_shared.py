"""Same-host PD workers borrow typed views of one persistent POSIX mapping."""
from contextlib import contextmanager
from collections import deque
import ctypes
import hashlib
import json
import math
from types import SimpleNamespace
import resource
from time import perf_counter, process_time

from kvfabric_native import SharedBufferPool


@contextmanager
def create_pool(args):
    from pd_handoff import MAX_PAGES, PAGE, schema
    # The largest allowed recurrent state is FP32. Other states use the model's 2-byte dtype.
    config = json.loads((args.model / "config.json").read_text())["text_config"]
    shapes = schema(SimpleNamespace(**config), args.prompt_tokens)
    slot_bytes = sum(math.prod(shape) * (4 if name.startswith("recurrent_states.") else 2)
                     for name, shape in shapes.items())
    if args.pipeline:
        slot_bytes = min(slot_bytes, args.chunk_kib * 1024)
    pool = SharedBufferPool.create(2, min(slot_bytes, MAX_PAGES * PAGE))
    args.pool_name, args.pool_slot_bytes = pool.name, min(slot_bytes, MAX_PAGES * PAGE)
    try:
        yield pool
    finally:
        pool.unlink()


class SharedState:
    def __init__(self, role, shapes, model_dtype, device, args, limit):
        import torch
        from pd_buffers import HostState

        self.producer = role == "P"
        self.pool = SharedBufferPool.open(args.pool_name, 2, args.pool_slot_bytes, producer=self.producer)
        self.region = memoryview(self.pool).cast("B")
        self.shapes, self.dtype, self.device = shapes, model_dtype, device
        self.limit = min(limit, args.pool_slot_bytes)
        self.lease = None
        self.registered = None
        self.staging = None
        self.mode = "pageable"
        if device.startswith("cuda") and args.pinned:
            reason = "forced"
            if not args.pool_staging:
                pointer = ctypes.addressof(ctypes.c_char.from_buffer(self.region))
                runtime = torch.cuda.cudart()
                status = runtime.cudaHostRegister(pointer, self.region.nbytes, 0)
                if int(status) == 0:
                    self.registered = pointer
                    self.mode = "registered"
                else:
                    reason = runtime.cudaGetErrorString(status)
            if self.registered is None:
                self.staging = HostState(shapes, model_dtype, device, True, limit)
                self.mode = f"staging ({reason})"

    def payload(self, slot, length):
        offset = slot * self.pool.stride
        return self.region[offset:offset + length]

    def stage(self, cache, rid):
        import torch
        from pd_buffers import cache_tensors

        layout, size, tensors = cache_tensors(cache, self.shapes, self.limit)
        slot, generation = self.pool.acquire(rid, size)
        self.lease = (slot, generation)
        data = self.payload(slot, size)
        with torch.inference_mode():
            try:
                for key, _, shape, offset, length in layout:
                    source = tensors[key]
                    target = torch.frombuffer(data[offset:offset + length], dtype=source.dtype).view(shape)
                    if self.staging:
                        target = self.staging.allocate(key, source.dtype)
                    target.copy_(source, non_blocking=self.mode != "pageable")
            finally:
                if self.device.startswith("cuda"):
                    torch.cuda.current_stream(self.device).synchronize()
            if self.staging:
                from kvfabric_native import transfer_buffers
                transfer_buffers(self.staging.views(), write=True, region=data)
        checksum = hashlib.sha256(data).hexdigest()
        self.pool.publish(slot, generation)
        return dict(layout=layout, size=size, sha256=checksum, slot=slot, generation=generation,
                    pool_writer=self.mode)

    def read(self, manifest, rid):
        import torch
        from pd_buffers import checked, validate_layout

        dtypes = validate_layout(manifest, self.shapes, self.dtype, self.limit)
        slot, generation, size = manifest["slot"], manifest["generation"], manifest["size"]
        self.pool.begin_read(slot, generation, rid, size)
        self.lease = (slot, generation)
        data = self.payload(slot, size)
        checked(hashlib.sha256(data).hexdigest() == manifest["sha256"], "handoff checksum mismatch")
        if self.staging:
            from kvfabric_native import transfer_buffers
            self.staging.prepare(manifest)
            transfer_buffers(self.staging.views(), write=False, region=data)
            return self.staging.tensors
        tensors = {}
        for key, _, shape, offset, length in manifest["layout"]:
            view = torch.frombuffer(data[offset:offset + length], dtype=dtypes[key]).view(shape)
            # A CPU decoder keeps its cache after ACK too. Its tensors must outlive this lease.
            tensors[key] = view.clone() if self.device == "cpu" else view
        return tensors

    def finish(self, accepted=False):
        if self.lease is not None:
            if self.producer:
                self.pool.cancel(*self.lease)
            else:
                self.pool.release(*self.lease)
            self.lease = None

    def close(self):
        import torch
        if self.device.startswith("cuda"):
            torch.cuda.current_stream(self.device).synchronize()
        self.finish()
        if self.registered is not None:
            torch.cuda.check_error(torch.cuda.cudart().cudaHostUnregister(self.registered))
        self.region.release()
        self.pool = None


class ChunkedSharedState(SharedState):
    """Two shared slots. Credits acknowledge the consumer's completed H2D."""
    def __init__(self, role, shapes, dtype, device, args, limit):
        import torch
        super().__init__(role, shapes, dtype, device, args, limit)
        self.limit = limit
        self.capacity = args.pool_slot_bytes
        self.stream = torch.cuda.Stream(device=device)
        self.slots = [torch.frombuffer(self.payload(i, self.capacity), dtype=torch.uint8) for i in range(2)]
        self.dma_slots = ([torch.empty_like(t, pin_memory=True) for t in self.slots]
                          if self.staging else self.slots)
        self.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                       for _ in self.slots]
        self.active = set()
        self.channel = None
        self.stats = {}

    def describe(self, cache):
        from pd_buffers import cache_tensors
        layout, size, tensors = cache_tensors(cache, self.shapes, self.limit)
        return dict(layout=layout, size=size, chunk_bytes=self.capacity, pool_writer=self.mode), tensors

    def read(self, manifest, rid):
        import torch
        from pd_buffers import checked, validate_layout
        dtypes = validate_layout(manifest, self.shapes, self.dtype, self.limit)
        checked(manifest["chunk_bytes"] == self.capacity, "unexpected pool chunk size")
        tensors = {k: torch.empty(shape, dtype=dtypes[k], device=self.device) for k, shape in self.shapes.items()}
        self.transfer(rid, tensors, write=False)
        return tensors

    def message(self):
        if not self.channel.poll(30):
            raise TimeoutError("pool chunk control timeout")
        return self.channel.recv()

    def copy(self, slot, pieces, write):
        import torch
        start, end = self.events[slot]
        with torch.cuda.stream(self.stream):
            start.record(self.stream)
            for offset, device in pieces:
                host = self.dma_slots[slot].narrow(0, offset, device.numel())
                dst, src = (host, device) if write else (device, host)
                dst.copy_(src, non_blocking=True)
            end.record(self.stream)

    def completed(self, slot):
        start, end = self.events[slot]
        end.synchronize()
        self.dma_ms += start.elapsed_time(end)
        # Both local processes use the same monotonic host clock. Shrink both
        # ends by the uncertain placement of this GPU's reference event.
        return (self.latest + self.origin.elapsed_time(start) / 1000,
                self.earliest + self.origin.elapsed_time(end) / 1000)

    def send(self, rid, chunks, digest):
        pending, credits = deque(), deque()
        posted = 0
        while posted < len(chunks) or pending or credits:
            while posted < len(chunks) and len(pending) + len(credits) < 2:
                size, pieces = chunks[posted]
                slot, generation = self.pool.acquire(rid, size)
                self.active.add((slot, generation))
                self.copy(slot, pieces, True)
                pending.append((posted, slot, generation, size))
                posted += 1
            if pending:
                seq, slot, generation, size = pending.popleft()
                interval = self.completed(slot)
                if self.staging:
                    self.slots[slot][:size].copy_(self.dma_slots[slot][:size])
                self.pool.publish(slot, generation)
                self.channel.send((rid, seq, slot, generation, size, interval))
                # Both sides only read these bytes. This sole producer cannot reuse the
                # slot until it has hashed it and processed the consumer's credit.
                digest.update(self.payload(slot, size))
                credits.append((rid, seq, slot, generation))
            if credits and (self.channel.poll() or not pending):
                expected = credits.popleft()
                if self.message() != expected:
                    raise ValueError("invalid shared chunk credit")
                self.active.remove(expected[2:])
        self.channel.send((rid, digest.digest()))

    def receive(self, rid, chunks, digest):
        from pd_buffers import checked
        pending, source_dma, target_dma = deque(), [], []

        def credit():
            seq, slot, generation = pending.popleft()
            target_dma.append(self.completed(slot))
            self.pool.release(slot, generation)
            self.active.remove((slot, generation))
            self.channel.send((rid, seq, slot, generation))

        for seq, (size, pieces) in enumerate(chunks):
            while pending and not self.channel.poll():
                credit()
            tag, index, slot, generation, length, interval = self.message()
            checked((tag, index, length) == (rid, seq, size), "invalid shared chunk")
            self.pool.begin_read(slot, generation, rid, size)
            self.active.add((slot, generation))
            source_dma.append(interval)
            if self.staging:
                self.dma_slots[slot][:size].copy_(self.slots[slot][:size])
            self.copy(slot, pieces, False)
            digest.update(self.payload(slot, size))
            pending.append((seq, slot, generation))
            if len(pending) == 2:
                credit()
        while pending:
            credit()
        checked(self.message() == (rid, digest.digest()), "handoff checksum mismatch")

        # Per-direction intervals run on a single stream, in chunk order.
        i = j = 0
        while i < len(source_dma) and j < len(target_dma):
            a, b = source_dma[i]
            c, d = target_dma[j]
            self.overlap_ms += 1000 * max(0, min(b, d) - max(a, c))
            if b <= d:
                i += 1
            else:
                j += 1

    def transfer(self, rid, tensors, write):
        import torch
        from pd_pipeline import byte_chunks
        start, cpu = perf_counter(), process_time()
        chunks = byte_chunks(tensors, self.capacity)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        self.origin = torch.cuda.Event(enable_timing=True)
        self.earliest = perf_counter()
        self.origin.record(self.stream)
        self.origin.synchronize()
        self.latest = perf_counter()
        self.dma_ms = self.overlap_ms = 0.
        try:
            operation = self.send if write else self.receive
            operation(rid, chunks, hashlib.sha256())
        finally:
            self.finish()
        self.stats = dict(chunks=len(chunks), slot_bytes=2*self.capacity,
                          staging_bytes=2*self.capacity if self.staging else 0,
                          dma_ms=self.dma_ms, overlap_ms=self.overlap_ms,
                          anchor_us=(self.latest-self.earliest)*1e6,
                          wall_ms=1000*(perf_counter()-start), cpu_ms=1000*(process_time()-cpu),
                          peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)

    def finish(self, accepted=False):
        # If the peer failed, retire only local leases after outstanding DMA.
        self.stream.synchronize()
        for slot, generation in self.active:
            if self.producer:
                self.pool.cancel(slot, generation)
            else:
                self.pool.release(slot, generation)
        self.active.clear()

    def close(self):
        self.dma_slots = self.slots = []
        super().close()
