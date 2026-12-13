import unittest
from unittest.mock import patch

import torch

from modules.performance import ResolutionCompiledForward, compile_profile_key


class TestPerformanceCompile(unittest.TestCase):
    def test_failed_creation_is_skipped_for_that_shape_only(self):
        forward = ResolutionCompiledForward(lambda x: x + 1, mode=None, max_profiles=2)
        first = torch.zeros((1, 4, 8, 8))
        second = torch.zeros((1, 4, 16, 16))
        with patch('modules.performance.torch.compile',
                   side_effect=[RuntimeError('unsupported'), lambda x: x + 2]) as compile_model:
            for _ in range(30):
                self.assertTrue(torch.equal(forward(first), first + 1))
            self.assertEqual(compile_model.call_count, 1)
            self.assertTrue(torch.equal(forward(second), second + 2))
            self.assertEqual(compile_model.call_count, 2)

    def test_profile_creation_oom_reaches_vram_retry_handler(self):
        forward = ResolutionCompiledForward(lambda x: x, mode=None, max_profiles=1)
        with patch('modules.performance.torch.compile', side_effect=torch.cuda.OutOfMemoryError()):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                forward(torch.zeros((1, 4, 8, 8)))
        self.assertFalse(forward.skipped_profiles)

    def test_profile_key_tracks_resolution_and_context(self):
        key = compile_profile_key(
            (torch.zeros((2, 4, 128, 96)),),
            {'context': torch.zeros((2, 77, 2048))},
        )

        self.assertEqual(key[0], (2, 4, 128, 96))
        self.assertEqual(key[3], (2, 77, 2048))

    def test_resolution_profiles_are_bounded(self):
        original = lambda x, **kwargs: x + 1
        compiled = ResolutionCompiledForward(original, mode=None, max_profiles=1)

        with patch('modules.performance.torch.compile', side_effect=lambda function, **kwargs: function):
            first = compiled(torch.zeros((1, 4, 8, 8)))
            second = compiled(torch.zeros((1, 4, 16, 16)))

        self.assertTrue(torch.equal(first, torch.ones_like(first)))
        self.assertTrue(torch.equal(second, torch.ones_like(second)))
        self.assertEqual(len(compiled.profiles), 1)
        self.assertEqual(len(compiled.skipped_profiles), 1)


if __name__ == '__main__':
    unittest.main()
