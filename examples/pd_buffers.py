"""Host tensor staging shared by the direct TCP and shared-memory handoff."""
import hashlib
import math
from multiprocessing.shared_memory import SharedMemory
import socket

import torch
from kvfabric_native import transfer_buffers


def checked(condition, reason):
    if not condition:
        raise ValueError(reason)


class HostState:
    """One batch-1 request at a time owns these reusable CPU tensors."""
    def __init__(self, shapes, model_dtype, device, pinned, limit):
        self.shapes = shapes
        self.model_dtype = model_dtype
        self.device = device
        self.pinned = pinned and device.startswith("cuda")
        self.limit = limit
        self.tensors = {}

    def allocate(self, key, dtype):
        tensor = self.tensors.get(key)
        if tensor is None or tensor.dtype != dtype:
            self.tensors[key] = torch.empty(self.shapes[key], dtype=dtype, pin_memory=self.pinned)
        return self.tensors[key]

    def views(self):
        return [memoryview(self.tensors[k].view(torch.uint8).numpy()).cast("B") for k in self.shapes]

    def digest(self):
        digest = hashlib.sha256()
        for view in self.views():
            digest.update(view)
        return digest.hexdigest()

    def stage(self, cache):
        layout, offset = [], 0
        stream = torch.cuda.current_stream(self.device) if self.pinned else None
        try:
            for key, shape in self.shapes.items():
                field, layer = key.split(".")
                source = getattr(cache, field)[int(layer)]
                checked(tuple(source.shape) == shape, f"invalid producer shape for {key}")
                length = source.numel() * source.element_size()
                checked(0 < length <= self.limit - offset, "state exceeds transfer budget")
                self.allocate(key, source.dtype).copy_(source, non_blocking=self.pinned)
                layout.append((key, str(source.dtype), shape, offset, length))
                offset += length
        finally:
            # Even a rejected later tensor must let earlier DMA into these slots finish.
            if stream is not None:
                stream.synchronize()
        return {"layout": layout, "size": offset, "sha256": self.digest()}

    def prepare(self, manifest):
        layout = manifest["layout"]
        checked(len(layout) == len(self.shapes), "incomplete tensor manifest")
        offset = 0
        for (key, shape), (name, dtype_name, dims, start, length) in zip(self.shapes.items(), layout):
            allowed = [self.model_dtype, torch.float32] if key.startswith("recurrent_states.") else [self.model_dtype]
            dtype = next((kind for kind in allowed if str(kind) == dtype_name), None)
            checked(name == key and tuple(dims) == shape and dtype is not None, f"invalid tensor {name}")
            expected = math.prod(shape) * dtype.itemsize
            checked(start == offset and length == expected, f"invalid extent for {name}")
            offset += length
            checked(offset <= self.limit, "state exceeds transfer budget")
            self.allocate(key, dtype)
        checked(offset == manifest["size"], "incomplete transfer extent")


def shared_write(state, manifest, owned):
    segment = SharedMemory(create=True, size=manifest["size"])
    owned.callback(segment.unlink)
    owned.callback(segment.close)
    transfer_buffers(state.views(), write=True, region=segment.buf)
    return segment.name


def tcp_write(state, address, rid):
    with socket.create_connection(tuple(address), timeout=30) as sock:
        sock.sendall(bytes.fromhex(rid))
        transfer_buffers(state.views(), write=True, socket_fd=sock.fileno())


def direct_read(state, manifest, rid, conn, args):
    state.prepare(manifest)
    if args.transport == "shm":
        segment = SharedMemory(name=manifest["segment"])
        try:
            checked(segment.size == manifest["size"], "unexpected segment extent")
            transfer_buffers(state.views(), write=False, region=segment.buf)
        finally:
            segment.close()
    else:
        with socket.create_server((args.data_address, 0), backlog=1) as listener:
            listener.settimeout(30)
            conn.send(("LISTEN", (rid, listener.getsockname())))
            sock, _ = listener.accept()
            with sock:
                tag = bytearray(16)
                transfer_buffers([tag], write=False, socket_fd=sock.fileno())
                checked(tag == bytes.fromhex(rid), "stale request on data socket")
                transfer_buffers(state.views(), write=False, socket_fd=sock.fileno())
    checked(state.digest() == manifest["sha256"], "handoff checksum mismatch")
    return state.tensors
