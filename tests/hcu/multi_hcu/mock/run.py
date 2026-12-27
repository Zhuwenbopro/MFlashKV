"""Linux RAM-only contract test for the 8 HCU x 4 SSD benchmark.

Use Python 3.8+, a C++17 compiler and a linker supporting --wrap.
The full test needs at least 14 GiB of available RAM, including four
anonymous 1 GiB memfds. All device identities and I/O are simulated.
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import random
import shlex
import struct
import subprocess
import sys
import tempfile

mock = Path(__file__).resolve().parent
base = mock.parent
include = base.parents[2] / "include"
slots = [1, 6, 2, 0]  # Deliberately different from the Target indices.
bdfs = [f"0000:{48 + i:02x}:00.0" for i in range(4)]
serials = [f"RAMSIM{i:014d}" for i in range(4)]
first = [1048576 * (i + 3) for i in range(4)]
capacity = [(1 << 28) - 4096 * i for i in range(4)]
positions = "".join(f"0000:{16 + i:02x}:00.0\n" for i in range(8))
arm = positions + "".join(f"{s} {b} {sn} {f} {n}\n"
                          for s, b, sn, f, n in zip(slots, bdfs, serials, first, capacity))


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def pattern(index):
    fd = os.memfd_create(f"mock-disk-{index}")
    try:
        rng = random.Random(12345 + index)
        for i in range(0, 262144, 1024):
            buf = bytearray(rng.getrandbits(4096 * 8).to_bytes(4096, "little") * 1024)
            for j in range(1024):
                tag = 262144 * index + i + j + 1
                struct.pack_into("=Q", buf, j * 4096, tag)
                struct.pack_into("=Q", buf, (j + 1) * 4096 - 8, 2**64 - tag)
            check(os.write(fd, buf) == len(buf), "short pattern write")
        return os.open(f"/proc/self/fd/{fd}", os.O_RDONLY)
    finally:
        os.close(fd)


def audit(case, zero):
    cmd = [sys.executable, "-B", str(base / "analyze.py"), str(case),
           "--require-log", "--slots", *map(str, slots)]
    if zero:
        cmd.append("--zero")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    with (case / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = {"zero": (0, 1048576)} if zero else {
        "write": (1048576, 0), "mixed": (524288, 524288), "cross": (0, 7340032)}
    counts = {"gpu": 8, "disk": 4, "link": 32, "total": 1}
    for phase, (w, r) in expected.items():
        for scope, n in counts.items():
            records = [row for row in rows if row["phase"] == phase and row["scope"] == scope]
            pages = [(int(row["write_pages"]), int(row["read_pages"])) for row in records]
            check(pages == [(w // n, r // n)] * n, (phase, scope))
    if not zero:
        with (case / "cross_matrix.csv").open() as f:
            matrix = list(csv.DictReader(f))
        pairs = {(int(x["disk"]), int(x["reader"]), int(x["source"])) for x in matrix}
        wanted = {(d, g, s) for d in slots for g in range(8) for s in range(8) if g != s}
        check(len(matrix) == 224 and pairs == wanted, "cross matrix")
    return expected


def run(work, name, mode, files=(), *, expected=None, env=None, reused=None):
    case = work / (reused or name)
    if not reused:
        case.mkdir()
        params = case / "params"
        params.mkdir()
        (params / "bdfs").write_text(",".join(bdfs) + "\n")
        (params / "serials").write_text(",".join(serials) + "\n")
        (params / "queue_count").write_text("8\n")
        (case / "armed.once").write_text(arm)
    if name == "cancel":
        (case / "CANCEL").touch()
    if name == "base":
        (case / "armed.once").write_text(arm.replace(str(first[2]), "0"))
    if name == "system":
        (case / "armed.once").write_text(arm.replace(f"{slots[0]} {bdfs[0]}", f"7 {bdfs[0]}"))
    if name == "duplicate":
        (case / "armed.once").write_text(arm.replace(f"{slots[1]} {bdfs[1]}", f"{slots[0]} {bdfs[1]}"))
    if name == "serial":
        (case / "params/serials").write_text(",".join(reversed(serials)) + "\n")
    if name == "bdf":
        (case / "armed.once").write_text(arm.replace("0000:11", "0000:22"))
    if name == "queues":
        (case / "params/queue_count").write_text("7\n")
    res = subprocess.run([work / "ram", mode, *map(str, files)], cwd=case, capture_output=True,
                         text=True, env=env or {}, pass_fds=tuple(set(files)), timeout=180)
    lines = res.stdout.splitlines()
    if expected:
        check(res.returncode == 1 and expected in res.stderr and res.stderr.endswith("CLOSED rc=1\n"),
              res.stderr)
        if name in ("corruption", "nonzero"):
            source = 4 if name == "nonzero" else 5
            check(f"MISMATCH gpu=4 disk={slots[2]} source={source}" in res.stderr and "bad_bytes=1" in res.stderr and
                  not any(line.startswith(("cross,", "zero,")) for line in lines), res.stderr)
        elif name == "wrong_qid":
            check("BEGIN " not in res.stderr and not lines, "I/O after bad QID")
        elif not reused:
            check("OPEN gpu=" not in res.stderr and not lines and not (case / "write.started").exists(),
                  "guard did not reject before open")
        print(f"PASS {name}: rejected {expected}")
        return
    check(res.returncode == 0 and res.stderr.endswith("CLOSED rc=0\n"), res.stderr)
    if name == "probe":
        check("OPEN gpu=" not in res.stderr and not lines, res.stderr)
        print("PASS probe: eight mock HCUs, no links")
        return
    (case / "client.log").write_text(res.stderr)
    (case / "latency.csv").write_text(res.stdout)
    check(len(lines) == (257 if name == "zero" else 4993), "unexpected number of batches")
    pages = audit(case, name == "zero")
    print(f"PASS {name}: {len(lines)-1} batches, verified client.log and all CSV scopes, (W,R) pages {pages}")


def main(work, compile_only):
    src = (base / "bench.cc").read_bytes()
    print("RAM ONLY. Simulated HIP API, SSD contents, target geometry and CPU affinity.")
    print("bench.cc sha256", hashlib.sha256(src).hexdigest())
    print("analyze.py sha256", hashlib.sha256((base / "analyze.py").read_bytes()).hexdigest())
    # The only change in this disposable copy redirects module parameters to local fixtures.
    root = b"/sys/module/mflashkv_target/parameters/"
    check(src.count(root) == 1, "sysfs path changed")
    (work / "client.cc").write_bytes(src.replace(root, b"params/"))
    subprocess.run([*shlex.split(os.environ.get("CXX", "g++")), "-std=c++17",
                    "-O2", "-pthread", "-Wall", "-Wextra", "-Werror",
                    "-DMFLASHKV_IO_DEPTH=1024", "-DMFLASHKV_HCU_LOCAL_ONLY", "-DMFLASHKV_CPU_TEST",
                    "-Wl,--wrap=sched_getaffinity", "-Wl,--wrap=pthread_setaffinity_np",
                    "-I", str(mock), "-I", str(include), "client.cc", str(mock / "ram.cc"),
                    "-o", "ram"], cwd=work, check=True)
    if compile_only:
        print("PASS compile only, client not run")
        return
    run(work, "probe", "--probe")
    run(work, "zero", "--read-zero", env={"MOCK_ZERO": "1"})
    run(work, "nonzero", "--read-zero", expected="read verification",
        env={"MOCK_ZERO": "1", "MOCK_CORRUPT": "1"})
    files = []
    try:
        for i in range(4):
            files.append(pattern(i))
        write = "--write-scratch"
        for case, error in (
            ("cancel", "cancelled"), ("bdf", "HCU BDF/order"),
            ("base", "test range and guards outside namespace"),
            ("system", "invalid slot or system disk"), ("duplicate", "duplicate target"),
            ("serial", "target identity or order mismatch"), ("queues", "need 8 queues per SSD"),
        ):
            run(work, case, write, files, expected=error)
        run(work, "wrong_qid", write, files, expected="SSD geometry or QID", env={"MOCK_BAD_QID": "1"})
        dup = os.dup(files[0])
        try:
            run(work, "pattern", write, files[:3] + [dup], expected="duplicate pattern file")
        finally:
            os.close(dup)
        run(work, "full", write, files)
        run(work, "repeat", write, files, reused="full", expected="write already attempted")
        run(work, "corruption", write, files, expected="read verification", env={"MOCK_CORRUPT": "1"})
    finally:
        for fd in files:
            os.close(fd)
    check((base / "bench.cc").read_bytes() == src, "client source changed")
    print("PASS host tests, no HIP runtime, kernel driver, NVMe or performance validation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-only", action="store_true", help="build without allocating the test images")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="hcu8-four-ram-") as tmp:
        main(Path(tmp), args.compile_only)
