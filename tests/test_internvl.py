import unittest

import torch

from rei_wam.internvl import shift_keys


class InternVLTests(unittest.TestCase):
    def test_removing_image_offset_preserves_text_positions(self):
        freq = 10000 ** (-torch.arange(32).float() / 32)
        pos = torch.arange(5)[:, None]
        offset = 259
        angle = (pos + offset) * freq
        keys = torch.cat((angle.cos(), angle.sin()), -1)
        expected = torch.cat(((pos * freq).cos(), (pos * freq).sin()), -1)
        torch.testing.assert_close(shift_keys(keys, offset, freq), expected, atol=3e-5, rtol=0)
