"""Run the decode worker over SSH. Only bounded JSON control messages use stdio."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import select
import shlex
import subprocess
import sys
import time

MAX_CONTROL = 1 << 20


class ControlPipe:
    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer
        os.set_blocking(writer.fileno(), False)

    def poll(self, timeout):
        return bool(select.select([self.reader], [], [], timeout)[0])

    def send(self, message):
        data = json.dumps(message, separators=(",", ":"), allow_nan=False).encode()
        if len(data) > MAX_CONTROL:
            raise ValueError("PD control message exceeds size limit")
        frame = memoryview(len(data).to_bytes(4, "big") + data)
        deadline = time.monotonic() + 30
        while frame:
            if not select.select([], [self.writer], [], max(0, deadline-time.monotonic()))[1]:
                raise TimeoutError("PD control write timed out")
            try:
                frame = frame[os.write(self.writer.fileno(), frame):]
            except BlockingIOError:
                continue

    def read_exact(self, count, deadline):
        data = bytearray()
        while len(data) < count:
            if not self.poll(max(0, deadline-time.monotonic())):
                raise TimeoutError("incomplete PD control frame")
            chunk = os.read(self.reader.fileno(), count - len(data))
            if not chunk:
                raise EOFError("PD control connection closed")
            data.extend(chunk)
        return data

    def recv(self):
        deadline = time.monotonic() + 30
        count = int.from_bytes(self.read_exact(4, deadline), "big")
        if not 0 < count <= MAX_CONTROL:
            raise ValueError("invalid PD control length")
        return json.loads(self.read_exact(count, deadline))

    def close(self):
        self.writer.close()
        self.reader.close()


@contextmanager
def start(args, endpoint):
    root = args.remote_project
    if not root.is_absolute():
        raise ValueError("--remote-project must be absolute")
    command = shlex.join([str(root / ".venv/bin/python"), str(root / "examples/pd_remote.py")])
    with subprocess.Popen(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                           "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2", "--", args.decode_ssh, command],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        conn = ControlPipe(process.stdout, process.stdin)
        try:
            options = dict(vars(args), model=args.remote_model or args.model, build=root / "build")
            conn.send(({k: str(v) if isinstance(v, Path) else v for k, v in options.items()}, endpoint))
            yield conn
        finally:
            conn.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    # Keep framework diagnostics off the framed stdout descriptor.
    output = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    control = ControlPipe(sys.stdin.buffer, output)
    config, endpoint = control.recv()
    args = argparse.Namespace(**config)
    args.model = Path(args.model)
    sys.path.insert(0, str(Path(args.build) / "python"))
    from pd_handoff import worker
    worker("D", args, endpoint, control)
