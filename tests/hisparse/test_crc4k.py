"""Check CRC-32 against Python zlib. Set MF_CRC4K_HIPCC to opt into HCU tests."""
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import unittest
import zlib


INCLUDE = Path(__file__).resolve().parents[2] / "src/hcu"
SOURCE = r"""
#include "c4_crc.hpp"
#include <cstdio>

#ifdef __HIPCC__
#define CHECK(op) do { if ((op) != hipSuccess) return __LINE__; } while (0)
__global__ void verify(const uint8_t* src, uint32_t* answers) {
    __shared__ uint8_t tile[4096];
    const unsigned i = threadIdx.x;
    for (unsigned j = i; j < 4096; j += 256)
        tile[j] = src[j];
    answers[i] = mf_crc4k(tile);
    answers[256 + i] = mf_crc4k(src);
}
#endif

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    FILE* in = std::fopen(argv[1], "rb");
    if (!in) return 2;
    alignas(16) uint8_t data[4096];
#ifdef __HIPCC__
    uint8_t* src = nullptr;
    uint32_t* out = nullptr;
    uint32_t answers[512];
    CHECK(hipMalloc(reinterpret_cast<void**>(&src), sizeof(data)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&out), sizeof(answers)));
#endif
    while (std::fread(data, 1, sizeof(data), in) == sizeof(data)) {
#ifdef __HIPCC__
        CHECK(hipMemcpy(src, data, sizeof(data), hipMemcpyHostToDevice));
        hipLaunchKernelGGL(verify, dim3(1), dim3(256), 0, nullptr, src, out);
        CHECK(hipGetLastError());
        CHECK(hipMemcpy(answers, out, sizeof(answers), hipMemcpyDeviceToHost));
        for (auto answer : answers)
            if (answer != answers[0]) return 3;
        const uint32_t crc = answers[0];
#else
        const uint32_t crc = mf_crc4k(data);
#endif
        std::printf("%08x\n", unsigned(crc));
    }
#ifdef __HIPCC__
    CHECK(hipFree(out));
    CHECK(hipFree(src));
#endif
    return std::fclose(in);
}
"""


class CRC4KTest(unittest.TestCase):
    def check_blocks(self, compiler, hip=False):
        rng = random.Random(407)
        blocks = [bytes(4096), b"\xff" * 4096, bytes(range(256)) * 16]
        for lane in range(256):
            block = bytearray(4096)
            block[16 * lane:16 * lane + 16] = rng.randbytes(16)
            blocks.append(bytes(block))
        blocks.extend(rng.randbytes(4096) for _ in range(64))
        expected = [zlib.crc32(b) for b in blocks]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / ("verify.hip" if hip else "verify.cpp")
            exe = root / ("verify.exe" if os.name == "nt" else "verify")
            data = root / "blocks.bin"
            source.write_text(SOURCE, encoding="ascii")
            data.write_bytes(b"".join(blocks))
            if Path(compiler).stem.lower() == "cl":
                cmd = [compiler, "/nologo", "/std:c++17", "/O2", "/I" + str(INCLUDE),
                       "/Fe:" + str(exe), str(source)]
            else:
                cmd = [compiler, "-std=c++17", "-O2", "-I", str(INCLUDE),
                       str(source), "-o", str(exe)]
            subprocess.run(cmd, cwd=root, check=True)
            result = subprocess.check_output([str(exe), str(data)], cwd=root)
        self.assertEqual([int(s, 16) for s in result.splitlines()], expected)

    def test_host(self):
        compiler = (os.environ.get("CXX") or shutil.which("c++")
                    or shutil.which("clang++") or shutil.which("cl"))
        if not compiler:
            self.skipTest("C++17 compiler unavailable")
        self.check_blocks(compiler)

    @unittest.skipUnless(os.environ.get("MF_CRC4K_HIPCC"), "opt-in HIP test")
    def test_hip(self):
        self.check_blocks(os.environ["MF_CRC4K_HIPCC"], hip=True)


if __name__ == "__main__":
    unittest.main()
