"""Run the C++ transport scenarios against a fresh loopback storage server."""

from contextlib import ExitStack, contextmanager
import os
import select
import socket
import subprocess
import sys
import tempfile


def run(server_exe, test_exe, page_size, block_count, timeout_ms, *test_args):
    with subprocess.Popen(
        [server_exe, "127.0.0.1", "0", str(page_size), str(block_count), str(timeout_ms),
         "--io-threads", "4", "--shards", str(min(2, block_count)), "--put-spares", "1"],
        stdout=subprocess.PIPE,
        text=True,
    ) as server:
        try:
            if not select.select([server.stdout], [], [], 10)[0]:
                raise RuntimeError("Storage server did not announce its port")
            line = server.stdout.readline()
            fields = line.split()
            if len(fields) != 2 or fields[0] != "LISTEN":
                raise RuntimeError(f"Unexpected server startup output: {line!r}")
            subprocess.run([test_exe, fields[1], str(page_size), *test_args], check=True, timeout=20)
        finally:
            server.terminate()
            try:
                server.wait(timeout=3)
            except subprocess.TimeoutExpired:
                server.kill()
    if server.returncode != 0:
        raise RuntimeError(f"Storage server exited with status {server.returncode}")


@contextmanager
def listening(command, env=None):
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, env=env)
    try:
        if not select.select([proc.stdout], [], [], 10)[0]:
            raise RuntimeError(f"Startup timed out: {command[0]}")
        line = proc.stdout.readline().split()
        if len(line) != 2 or line[0] != "LISTEN":
            raise RuntimeError(f"Startup failed: {command[0]} {line}")
        yield proc, int(line[1])
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()


def parallel_put(test, endpoint):
    with ExitStack() as peers:
        listeners = [peers.enter_context(socket.create_server(("127.0.0.1", 0))) for _ in range(2)]
        ports = [str(listener.getsockname()[1]) for listener in listeners]
        proc = subprocess.Popen([test, endpoint, "parallel", *ports])
        try:
            for listener in listeners:
                # Both peers must receive PUT bytes before either may return or
                # disconnect. A sequential client stalls waiting on its first peer.
                listener.settimeout(3)
                conn = peers.enter_context(listener.accept()[0])
                conn.settimeout(3)
                if not conn.recv(1):
                    raise RuntimeError("Client disconnected before sending its PUT")
            peers.close()
            if proc.wait(timeout=5):
                raise RuntimeError("Cross-node PUT failed")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def cluster(master, server, test, hot=False):
    with ExitStack() as stack:
        _, port = stack.enter_context(listening([master, "127.0.0.1:0", "1000", str(3 if hot else 0)]))
        endpoint = f"127.0.0.1:{port}"
        nodes = []
        for node, slots in (("a", 32), ("b", 64)):
            proc, _ = stack.enter_context(listening(
                [server, "127.0.0.1", "0", "256", str(slots), "--master", endpoint, "--node", node,
                 "--io-threads", "2", "--workers", "4", "--put-spares", "2" if node == "a" else "0"]))
            nodes.append(proc)
        args = [test, endpoint, str(nodes[0].pid)]
        if hot:
            args.append(str(nodes[1].pid))
        else:
            parallel_put(test, endpoint)
        subprocess.run(args, check=True, timeout=25)

        if hot:
            return
        # A distinct page size routes this scenario to the tiered node.
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, KVFABRIC_SSD_DIR=directory, KVFABRIC_SSD_SLOTS="2")
            command = [server, "127.0.0.1", "0", "512", "1", "--master", endpoint, "--node", "tiered", "--put-spares", "2"]
            with listening(command, env):
                subprocess.run([test, endpoint, "cold"], check=True, timeout=15)


if __name__ == "__main__":
    if sys.argv[1] == "--cluster":
        cluster(*sys.argv[2:])
        cluster(*sys.argv[2:], hot=True)
        sys.exit(0)
    server_exe, test_exe = sys.argv[1:]
    run(server_exe, test_exe, 4096, 16, 1000)
    run(server_exe, test_exe, 8 * 1024 * 1024, 1, 10000, "slow-reader")
