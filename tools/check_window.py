"""Offline check of two 16 MiB regular files from the QID 2 lab schedule.

This verifier never accepts a device path, writes an image or performs recovery.
Use the full expected schedule only after completion. A timeout leaves command
status unknown; a partial trace cannot determine the final bytes by itself.
"""
import argparse
import os
import stat
import struct

GUARD = 4 << 20
WORK = 8 << 20
FULL = GUARD * 2 + WORK
DEPTHS = (1, 4, 16, 64, 128, 256, 512, 1024)
SALT = 0x7C31D9A5


def snapshot(path):
    meta = os.lstat(path)
    if not stat.S_ISREG(meta.st_mode) or meta.st_size != FULL:
        raise ValueError("expected a regular 16 MiB snapshot")
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        current = os.fstat(fd)
        if not os.path.samestat(meta, current) or not stat.S_ISREG(current.st_mode):
            raise ValueError("snapshot changed while opening")
        image = stream.read(FULL + 1)
        if len(image) != FULL:
            raise ValueError("snapshot size changed")
        return image


def expected(before, policy):
    """Replay the eight repeats and keep the final generation of each page."""
    if len(before) != FULL:
        raise ValueError("wrong image size")
    span = {"ReadOnly": 0, "Normal": 2, "FUA": 2, "BatchFlush": 2, "Compare": 4}[policy]
    image = bytearray(before)
    versions = {}
    for ordinal in range(len(DEPTHS) * 8 * span):
        k, repeat = ordinal // (span * 8), (ordinal // span) % 8
        seq = 10000 + repeat * 11 + k
        for j in range(DEPTHS[k]):
            page = 2 * ((seq * 79 + 137 + 613 * j) % 1024) + seq % 2
            versions[page] = 40000 + ordinal
    for page, gen in versions.items():
        seed = (SALT ^ gen * 0x9E3779B9 ^ page * 0x85EBCA6B) & 0xFFFFFFFF
        words = [SALT, page, gen, seed]
        for i in range(4, 1024):
            words.append(((seed + i * 0x27D4EB2D) ^ i * 0x632BE59B) & 0xFFFFFFFF)
        struct.pack_into("<1024I", image, GUARD + page * 4096, *words)
    return image


def verify(before, after, policy):
    if before[:GUARD] != after[:GUARD] or before[-GUARD:] != after[-GUARD:]:
        raise ValueError("guard changed")
    if expected(before, policy) != after:
        raise ValueError("payload mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=("ReadOnly", "Normal", "FUA", "BatchFlush", "Compare"))
    parser.add_argument("before")
    parser.add_argument("after")
    args = parser.parse_args()
    try:
        if os.path.samefile(args.before, args.after):
            raise ValueError("supply two independently captured snapshots")
        verify(snapshot(args.before), snapshot(args.after), args.policy)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print("PASS payload and both guards")
