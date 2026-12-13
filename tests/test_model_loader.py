import ast
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from modules.model_loader import load_file_from_url, set_model_downloads_enabled


class TestModelLoader(unittest.TestCase):
    def tearDown(self):
        set_model_downloads_enabled(True)

    def test_preset_downloads_create_nested_paths_once_and_reuse_them(self):
        # Load the launch function without running its installer or starting Gradio.
        path = Path(__file__).resolve().parents[1] / 'launch.py'
        tree = ast.parse(path.read_bytes())
        download = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == 'download_models')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = SimpleNamespace(paths_checkpoints=[str(root / 'checkpoints')],
                                     paths_loras=[str(root / 'loras')], path_fooocus_expansion=root / 'expansion')
            scope = dict(os=os, root=root, config=config, model_downloads_disabled=False,
                         args=SimpleNamespace(disable_preset_download=False, always_download_new_model=True),
                         vae_approx_filenames=[], load_file_from_url=load_file_from_url)
            exec(compile(ast.Module(body=[download], type_ignores=[]), str(path), 'exec'), scope)
            base, lora = 'portraits/base.safetensors', 'styles/line/art.safetensors'
            args = (base, [], {base: 'fixture://base'}, {}, {lora: 'fixture://lora'}, {})
            with patch('torch.hub.download_url_to_file',
                       side_effect=lambda url, target, progress: Path(target).write_text(url)) as transfer:
                scope['download_models'](*args)
                self.assertEqual((root / 'checkpoints' / base).read_text(), 'fixture://base')
                self.assertEqual((root / 'loras' / lora).read_text(), 'fixture://lora')
                transfer.reset_mock()
                scope['download_models'](*args)
                transfer.assert_not_called()

    def test_disabled_downloads_still_allow_existing_files(self):
        with tempfile.TemporaryDirectory() as folder:
            expected = os.path.join(folder, 'model.bin')
            with open(expected, 'wb') as model_file:
                model_file.write(b'model')
            set_model_downloads_enabled(False)

            actual = load_file_from_url('https://example.invalid/model.bin', model_dir=folder)

            self.assertEqual(actual, os.path.abspath(expected))

    def test_disabled_downloads_fail_before_network_access(self):
        with tempfile.TemporaryDirectory() as folder:
            set_model_downloads_enabled(False)

            with self.assertRaisesRegex(FileNotFoundError, 'Automatic model downloads are disabled'):
                load_file_from_url('https://example.invalid/model.bin', model_dir=folder)


if __name__ == '__main__':
    unittest.main()
