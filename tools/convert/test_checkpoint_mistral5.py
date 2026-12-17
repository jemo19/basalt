"""Exercise MXFP4 transport and reject malformed checkpoint headers without model weights."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import checkpoint_mistral5 as nano  # noqa: E402
import model_sections as S  # noqa: E402


class Transport(unittest.TestCase):
    def test_repacking(self):
        codes = [(i * 11) % 16 for i in range(32)] + list(range(16)) + list(reversed(range(16)))
        src = bytes(a + 16*b for a, b in zip(codes[::2], codes[1::2]))
        out = nano.transport(src, bytes((123, 128)))
        self.assertEqual(len(out), 34)
        for index, scale in enumerate((123, 128)):
            block = out[index*17:(index+1)*17]
            self.assertEqual(block[0], scale)
            self.assertEqual([x & 15 for x in block[1:]] + [x >> 4 for x in block[1:]], codes[index*32:(index+1)*32])

    def test_bad_scale(self):
        for scales in (b"", bytes((255,))):
            with self.assertRaises(S.ConvertError):
                nano.transport(bytes(16), scales)

    def test_header_range(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            header = json.dumps({"w": {"shape": [2], "dtype": "BF16", "data_offsets": [0, 4]}}).encode()
            shard = root / "consolidated-0.safetensors"
            shard.write_bytes(struct.pack("<Q", len(header)) + header + bytes(3))
            with self.assertRaises(S.ConvertError):
                nano.headers(root)
