import ast
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from modules import flags, hash_cache
from modules.util import file_signature, get_file_from_folder_list, sha256


def load_functions(module, names, context):
    # Importing the complete pipeline eagerly loads the user's default checkpoint.
    path = Path(__file__).resolve().parents[1] / 'modules' / module
    tree = ast.parse(path.read_bytes())
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    for function in functions:
        function.decorator_list = []
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), context)


class TestModelCache(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = self.root / 'model.safetensors'
        self.model.write_bytes(b'AAAA')
        self.cache = self.root / 'cache.txt'
        settings = patch.multiple(hash_cache, hash_cache_filename=str(self.cache), hash_cache={})
        settings.start()
        self.addCleanup(settings.stop)

    def replace(self, path, data=b'BBBB'):
        replacement = self.root / 'replacement.tmp'
        replacement.write_bytes(data)
        replacement.replace(path)

    def test_hash_revalidated_in_memory_and_after_restart(self):
        old = hash_cache.sha256_from_cache(self.model)
        self.replace(self.model)
        self.assertNotEqual(hash_cache.sha256_from_cache(self.model), old)
        self.assertEqual(hash_cache.sha256_from_cache(self.model), sha256(self.model))
        hash_cache.save_cache_to_file()
        hash_cache.hash_cache.clear()
        self.replace(self.model, b'CCCC')
        hash_cache.load_cache_from_file()
        hash_cache.rebuild_cache([], [self.model.name], [str(self.root)], [], max_workers=1)
        with patch.object(hash_cache, 'sha256') as calculate:
            self.assertEqual(hash_cache.sha256_from_cache(self.model), sha256(self.model))
            calculate.assert_not_called()

    def test_damaged_and_legacy_rows_do_not_hide_later_valid_entries(self):
        valid = self.root / 'valid.safetensors'
        valid.write_bytes(b'valid')
        expected = hash_cache.sha256_from_cache(valid)
        row = self.cache.read_bytes()
        invalid = [None, '0123456789', {'signature': file_signature(self.model), 'sha256': 'x' * 10},
                   {'signature': file_signature(self.model), 'sha256': 'bad'}]
        with self.cache.open('wb') as output:
            output.write(b'{\n\xff\n[]\n')
            for record in invalid:
                output.write(json.dumps({str(self.model): record}).encode() + b'\n')
            output.write(row)
        hash_cache.hash_cache.clear()
        hash_cache.load_cache_from_file()
        self.assertNotIn(os.path.realpath(self.model), hash_cache.hash_cache)
        with patch.object(hash_cache, 'sha256') as calculate:
            self.assertEqual(hash_cache.sha256_from_cache(valid), expected)
            calculate.assert_not_called()

    def test_replacement_during_hash_is_retried(self):
        def calculate(path):
            digest = sha256(path)
            if self.model.read_bytes() == b'AAAA':
                self.replace(self.model)
            return digest

        with patch.object(hash_cache, 'sha256', side_effect=calculate):
            result = hash_cache.sha256_from_cache(self.model)
        self.assertEqual(result, sha256(self.model))

    def test_checkpoint_refiner_and_custom_vae_reload_only_on_change(self):
        vae = self.root / 'custom.vae'
        vae.write_bytes(b'AAAA')
        config = SimpleNamespace(paths_checkpoints=[str(self.root)], path_vae=str(self.root))

        def load(filename, vae_filename=None):
            return SimpleNamespace(filename=filename, vae_filename=vae_filename,
                                   unet=SimpleNamespace(model=None), weights=Path(filename).read_bytes(),
                                   vae_weights=Path(vae_filename).read_bytes() if vae_filename else None)

        loader = Mock(side_effect=load)
        core = SimpleNamespace(load_model=loader, StableDiffusionModel=lambda: SimpleNamespace(loaded_files=None))
        context = dict(modules=SimpleNamespace(config=config, flags=flags), core=core,
                       model_base=SimpleNamespace(loaded_files=None), model_refiner=SimpleNamespace(loaded_files=None),
                       SDXL=int, SDXLRefiner=int, file_signature=file_signature,
                       get_file_from_folder_list=get_file_from_folder_list)
        load_functions('default_pipeline.py', ('refresh_base_model', 'refresh_refiner_model'), context)

        def refresh():
            context['refresh_base_model'](self.model.name, vae.name)
            context['refresh_refiner_model'](self.model.name)

        refresh()
        refresh()
        self.assertEqual(loader.call_count, 2)
        self.replace(vae)
        refresh()
        self.assertEqual(loader.call_count, 3)
        self.assertEqual(context['model_base'].vae_weights, b'BBBB')
        self.replace(self.model)
        refresh()
        self.assertEqual(loader.call_count, 5)
        self.assertEqual(context['model_base'].weights, b'BBBB')
        self.assertEqual(context['model_refiner'].weights, b'BBBB')

    def test_refiner_past_last_step_uses_only_base_vae(self):
        context = dict(final_vae='base', final_refiner_vae='other', final_refiner_unet=object())
        load_functions('default_pipeline.py', ('get_candidate_vae',), context)
        candidate = context['get_candidate_vae']
        self.assertEqual(candidate(12, 24, denoise=.5), ('base', None))
        self.assertEqual(candidate(12, 12, denoise=1), ('base', None))
        self.assertEqual(candidate(12, 10, denoise=1), ('base', 'other'))
        self.assertEqual(candidate(1, 0), ('base', None))
        self.assertEqual(candidate(4, 0, denoise=.85), candidate(4, 1, denoise=.85))

    def test_lora_reloads_and_failed_load_does_not_replace_working_clone(self):
        loader = Mock(side_effect=[{}, OSError('busy'), {}])
        context = dict(os=os, file_signature=file_signature, match_lora=lambda state, keys: ({}, {}),
                       ldm_patched=SimpleNamespace(modules=SimpleNamespace(
                           utils=SimpleNamespace(load_torch_file=loader))))
        load_functions('core.py', ('refresh_loras',), context)
        model = SimpleNamespace(unet=SimpleNamespace(clone=object), clip=None, filename='base',
                                visited_loras=None, lora_key_map_unet={}, lora_key_map_clip={})
        loras = [(str(self.model), 0.6)]
        refresh = context['refresh_loras']
        refresh(model, loras)
        original = model.unet_with_lora
        refresh(model, loras)
        self.assertEqual(loader.call_count, 1)
        self.replace(self.model)
        with self.assertRaises(OSError):
            refresh(model, loras)
        self.assertIs(model.unet_with_lora, original)
        refresh(model, loras)
        self.assertEqual(loader.call_count, 3)
        self.assertIsNot(model.unet_with_lora, original)
