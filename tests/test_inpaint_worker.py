"""Verify mask processing without loading the super-resolution model."""

from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np


class TestInpaintWorker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / 'modules/inpaint_worker.py'
        torch_stub = SimpleNamespace(nn=SimpleNamespace(Module=object))
        with patch.dict('sys.modules', {'modules.upscaler': Mock(), 'modules.util': Mock(), 'torch': torch_stub}):
            cls.worker = runpy.run_path(str(source))

    def test_crop_includes_every_selected_pixel_even_at_image_edges(self):
        for height, width in ((1, 1), (2, 2), (4, 3), (3, 10), (10, 10), (14, 14), (17, 26)):
            for top, left in ((0, 0), (12, 19), (40 - height, 60 - width)):
                mask = np.zeros((40, 60), dtype=np.uint8)
                mask[top:top + height, left:left + width] = 255
                initial = self.worker['compute_initial_abcd'](mask > 0)
                for field in (0, .618, 1):
                    with self.subTest(shape=(height, width), origin=(top, left), field=field):
                        a, b, c, d = self.worker['solve_abcd'](mask, *initial, k=field)
                        self.assertEqual(np.count_nonzero(mask[a:b, c:d]), width * height)
                        if field == 1:
                            self.assertEqual((a, b, c, d), (0, 40, 0, 60))

    def test_soft_edges_match_repeated_square_dilation(self):
        rng = np.random.default_rng(42)
        mask = np.zeros((103, 151), dtype=np.uint8)
        mask[0, 0] = 128
        mask[44:48, 40:70] = 255
        mask[-1, -1] = 127
        for source in (mask, mask[::-1], np.zeros_like(mask), np.full_like(mask, 255),
                       rng.integers(0, 256, size=mask.shape, dtype=np.uint8)):
            expected = (source > 127).astype(np.int16) * 256
            for _ in range(32):
                expected = np.maximum(expected, cv2.dilate(expected, np.ones((3, 3), np.uint8)) - 8)
            with np.errstate(over='raise'):
                actual = self.worker['morphological_open'](source)
            self.assertEqual(actual.dtype, np.uint8)
            np.testing.assert_array_equal(actual, expected.clip(0, 255).astype(np.uint8))

    def test_fill_matches_original_and_preserves_input(self):
        rng = np.random.default_rng(43)
        image = rng.integers(0, 256, size=(31, 47, 3), dtype=np.uint8)[:, ::-1]
        original = image.copy()
        mask = rng.choice(np.array([0, 126, 127, 128, 255], np.uint8), size=image.shape[:2])
        for source in (mask, np.full_like(mask, 255), np.zeros_like(mask)):
            expected = original.copy()
            area = np.where(source < 127)
            for radius, count in ((512, 2), (256, 2), (128, 4), (64, 4), (33, 8), (15, 8), (5, 16), (3, 16)):
                for _ in range(count):
                    expected = self.worker['box_blur'](expected, radius)
                    expected[area] = original[area]
            actual = self.worker['fooocus_fill'](image, source)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(image, original)
