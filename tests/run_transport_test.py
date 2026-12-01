"""Run the C++ transport scenarios against a fresh loopback storage server."""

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


if __name__ == "__main__":
    server_exe, test_exe = sys.argv[1:]
    run(server_exe, test_exe, 4096, 16, 1000)
    run(server_exe, test_exe, 8 * 1024 * 1024, 1, 10000, "slow-reader")
