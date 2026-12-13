import os
import multiprocessing
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from modules import external_api
from modules import private_logger


def _append_child_history(directory, ready, proceed):
    def append(index):
        path = os.path.join(directory, f'child-{index}.png')
        private_logger.write_history('day', path, os.path.basename(path), [], None)

    append(0)
    ready.set()
    if not proceed.wait(60):
        raise RuntimeError('Timed out waiting for the second writer')
    for index in range(1, 5):
        append(index)


class TestExternalAPILog(unittest.TestCase):
    def test_unavailable_history_keeps_saved_images_and_fallback_copies(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(private_logger.modules.config, 'path_outputs', directory), \
                patch.object(private_logger.args_manager.args, 'disable_image_log', False), \
                patch.object(private_logger, 'write_history', side_effect=PermissionError('locked')), \
                patch('builtins.print') as report:
            pixels = np.full((8, 8, 3), 123, dtype=np.uint8)
            image = private_logger.log(pixels, [], output_format='png')
            copy = private_logger.persist_image_copy(image, 'png', [], None)
            self.assertNotEqual(image, copy)
            for path in (image, copy):
                with Image.open(path) as saved:
                    np.testing.assert_array_equal(saved, pixels)
            self.assertIn('could not update log.html', str(report.call_args))
            with patch.object(Image.Image, 'save', side_effect=OSError('disk full')), \
                    self.assertRaisesRegex(OSError, 'disk full'):
                private_logger.log(pixels, [], output_format='png')
            self.assertEqual(len(list(Path(directory).rglob('*.png'))), 2)

    def test_image_and_fallback_copies_survive_repeated_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for extension in ('png', 'jpeg', 'webp'):
                with self.subTest(format=extension):
                    name = f'image.{extension}'
                    candidate = ('day', str(root / name), name)
                    with patch.object(private_logger, 'generate_temp_filename', return_value=candidate), \
                         patch.object(private_logger.args_manager.args, 'disable_image_log', False):
                        black = np.zeros((8, 8, 3), dtype=np.uint8)
                        first = Path(private_logger.log(black, [], output_format=extension))
                        original = first.read_bytes()
                        second = Path(private_logger.log(black + 255, [], output_format=extension))
                        copy = Path(private_logger.persist_image_copy(first, extension, [], None))
                    self.assertEqual(len({first, second, copy}), 3)
                    self.assertEqual(first.read_bytes(), original)
                    self.assertEqual(copy.read_bytes(), original)
                    with Image.open(second) as image:
                        self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))

    def test_two_processes_preserve_every_history_entry(self):
        ctx = multiprocessing.get_context('spawn')
        ready, proceed = ctx.Event(), ctx.Event()
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'log.html'
            log.write_text('legacy entry', encoding='utf-8')
            child = ctx.Process(target=_append_child_history, args=(directory, ready, proceed))
            child.start()
            try:
                self.assertTrue(ready.wait(90))
                proceed.set()
                for index in range(5):
                    name = f'parent-{index}.png'
                    private_logger.write_history('day', os.path.join(directory, name), name, [], None)
                child.join(60)
                self.assertEqual(child.exitcode, 0)
            finally:
                if child.is_alive():
                    child.terminate()
                child.join()
                child.close()
            text = log.read_text(encoding='utf-8')
            self.assertEqual(text.count('legacy entry'), 1)
            for owner in ('parent', 'child'):
                for index in range(5):
                    self.assertEqual(text.count(f'id="{owner}-{index}_png"'), 1)

    def test_failed_history_replace_keeps_the_previous_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            history = root / 'log.html'
            history.write_text('previous', encoding='utf-8')
            with patch.object(private_logger.os, 'replace', side_effect=OSError('busy')), self.assertRaises(OSError):
                private_logger.write_history('day', str(root / 'new.png'), 'new.png', [], None)
            self.assertEqual(history.read_text(encoding='utf-8'), 'previous')
            self.assertEqual(list(root.glob('*.tmp')), [])

    def test_direct_api_image_is_written_to_daily_html_log(self):
        metadata = [
            ('Prompt', 'prompt', 'a glass city at sunrise & <blue>'),
            ('Negative Prompt', 'negative_prompt', 'fog'),
        ]
        metadata.extend(external_api.get_generation_metadata(
            external_api.PROVIDER_FAL,
            'fal:nano-banana-2'))
        task = {
            'positive': ['a glass city at sunrise & <blue>'],
            'negative': ['fog'],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            day_dir = os.path.join(temp_dir, '2026-07-27')
            image_path = os.path.join(day_dir, 'api-image.png')
            with patch.object(
                    private_logger.args_manager.args, 'disable_image_log', False), \
                    patch.object(private_logger.modules.config, 'path_outputs', temp_dir), \
                    patch.object(
                        private_logger,
                        'generate_temp_filename',
                        return_value=('2026-07-27', image_path, 'api-image.png')):
                saved_path = private_logger.log(
                    np.zeros((8, 8, 3), dtype=np.uint8),
                    metadata,
                    output_format='png',
                    task=task)

            with open(os.path.join(day_dir, 'log.html'), encoding='utf-8') as log_file:
                html = log_file.read()

        self.assertEqual(saved_path, image_path)
        self.assertEqual(2, html.count('a glass city at sunrise &amp; &lt;blue&gt;'))
        self.assertNotIn('<blue>', html)
        self.assertIn('Nano Banana 2', html)
        self.assertIn('Local Refinement', html)
        self.assertIn('Disabled', html)


if __name__ == '__main__':
    unittest.main()
