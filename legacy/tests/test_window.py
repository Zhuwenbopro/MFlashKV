"""Exercise the offline verifier using only synthetic in-memory images."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_window import FULL, GUARD, expected, verify


class SnapshotTests(unittest.TestCase):
    def test_read_only(self):
        image = bytes(FULL)
        verify(image, image, "ReadOnly")
        for offset, error in ((0, "guard"), (GUARD, "payload"), (-1, "guard")):
            changed = bytearray(image)
            changed[offset] = 1
            with self.assertRaisesRegex(ValueError, error):
                verify(image, changed, "ReadOnly")

    def test_last_write_wins(self):
        image = bytes([0xA5]) * FULL
        for policy, ordinal in (("Normal", 127), ("Compare", 255)):
            after = expected(image, policy)
            self.assertEqual(image[:GUARD], after[:GUARD])
            self.assertEqual(image[-GUARD:], after[-GUARD:])
            # Final QD1024 batch has even sequence 10084, covering all even pages.
            for page in range(0, 2048, 2):
                offset = GUARD + page * 4096
                self.assertEqual(struct.unpack_from("<III", after, offset),
                                 (0x7C31D9A5, page, 40000 + ordinal))
            after[GUARD + 4095] ^= 1
            with self.assertRaisesRegex(ValueError, "payload"):
                verify(image, after, policy)


if __name__ == "__main__":
    unittest.main()
