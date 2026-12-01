"""Run the C++ transport scenarios against a fresh loopback storage server."""

from contextlib import ExitStack, contextmanager
import select
import subprocess
import sys


def run(server_exe, test_exe, page_size, block_count, timeout_ms, *test_args):
    with subprocess.Popen(
        [server_exe, "127.0.0.1", "0", str(page_size), str(block_count), str(timeout_ms)],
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
def listening(command):
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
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


def cluster(master, server, test):
    with ExitStack() as stack:
        _, port = stack.enter_context(listening([master, "127.0.0.1:0", "1000"]))
        endpoint = f"127.0.0.1:{port}"
        nodes = []
        for node, slots in (("a", 32), ("b", 64)):
            proc, _ = stack.enter_context(listening(
                [server, "127.0.0.1", "0", "256", str(slots), "--master", endpoint, "--node", node]))
            nodes.append(proc)
        subprocess.run([test, endpoint, str(nodes[0].pid)], check=True, timeout=25)


if __name__ == "__main__":
    if sys.argv[1] == "--cluster":
        cluster(*sys.argv[2:])
        sys.exit(0)
    server_exe, test_exe = sys.argv[1:]
    run(server_exe, test_exe, 4096, 16, 1000)
    run(server_exe, test_exe, 8 * 1024 * 1024, 1, 10000, "slow-reader")
