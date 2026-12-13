import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from modules import config, external_api, flags, hash_cache, meta_parser, model_families, private_logger


class TestMetadataImport(unittest.TestCase):
    def test_unknown_styles_are_skipped_without_losing_valid_styles(self):
        for names, expected in (
            (['Random Style', 'missing-style', 'Fooocus V2'], ['Random Style', 'Fooocus V2']),
            (['missing-style'], []),
        ):
            with self.subTest(names=names), patch.object(meta_parser.gr, 'Warning') as warn:
                controls = meta_parser.load_parameter_button_click(dict(styles=str(names)), False, '')
                self.assertEqual(controls[4], expected)
                warn.assert_called_once()
                self.assertIn('missing-style', warn.call_args.args[0])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.names = [str(Path(folder) / 'model.safetensors') for folder in ('A', 'B')]
        for group in ('checkpoints', 'loras'):
            for name in self.names:
                path = self.root / group / name
                path.parent.mkdir(parents=True)
                path.write_bytes((group + name).encode())
        patches = [
            patch.multiple(config, paths_checkpoints=[str(self.root / 'checkpoints')],
                           paths_loras=[str(self.root / 'loras')], model_filenames=self.names,
                           lora_filenames=self.names, vae_filenames=[], temp_path=str(self.root),
                           default_max_lora_number=3),
            patch.multiple(hash_cache, hash_cache={}, hash_cache_filename=str(self.root / 'cache.txt')),
            patch.object(private_logger.args_manager.args, 'disable_image_log', True),
        ]
        for setting in patches:
            setting.start()
            self.addCleanup(setting.stop)

    def export(self, parser, fmt, refiner='None', prompt='Grüner Baum, 東京'):
        selected = self.names[1]
        parser.set_data(prompt, [prompt], 'fog', ['fog'], 30, selected, refiner,
                        [(selected, 0.6), (self.names[0], 0.3)], flags.default_vae)
        fields = dict(prompt=prompt, negative_prompt='fog', styles='[]', resolution='(1024, 1024)',
                      sampler='euler', scheduler='normal', seed='123', guidance_scale=5, sharpness=2,
                      adm_guidance='(1, 1, 0.3)', performance='Speed', vae=flags.default_vae,
                      version='test', refiner_model=refiner, refiner_switch=0.63, base_model=selected,
                      lora_combined_1=f'{selected} : 0.6', lora_combined_2=f'{self.names[0]} : 0.3')
        metadata = [(key, key, value) for key, value in fields.items()]
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        return private_logger.log(image, metadata, parser, fmt)

    def test_round_trip_unicode_hashes_and_refiner_in_all_formats(self):
        for scheme in flags.MetadataScheme:
            for fmt in flags.OutputFormat.list():
                with self.subTest(scheme=scheme, fmt=fmt):
                    path = self.export(meta_parser.get_metadata_parser(scheme), fmt, self.names[0])
                    with Image.open(path) as image:
                        raw, detected = meta_parser.read_info_from_image(image)
                    self.assertEqual(detected, scheme)
                    data = meta_parser.get_metadata_parser(detected).to_json(raw)
                    self.assertEqual(data['prompt'], 'Grüner Baum, 東京')
                    self.assertEqual(data['base_model'], self.names[1])
                    self.assertEqual(data['refiner_model'], self.names[0])
                    self.assertEqual(float(data['refiner_switch']), .63)
                    self.assertEqual(data['lora_combined_1'], f'{self.names[1]} : 0.6')
                    self.assertEqual(data['lora_combined_2'], f'{self.names[0]} : 0.3')
                    if scheme == flags.MetadataScheme.FOOOCUS:
                        controls = meta_parser.load_parameter_button_click(json.dumps(raw), False, '')
                        self.assertEqual(controls[23:26], [self.names[1], self.names[0], .63])

    def test_api_history_load_and_follow_up_callbacks_preserve_provider_model_and_refiner(self):
        source = Path(__file__).resolve().parents[1] / 'webui.py'
        tree = ast.parse(source.read_bytes())
        callbacks = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in (
            'api_provider_changed', 'update_model_controls', 'base_model_changed')]
        scope = dict(gr=meta_parser.gr, modules=meta_parser.modules, external_api=external_api,
                     model_families=model_families, render_api_key_status=Mock(),
                     get_aspect_ratio_state=Mock(return_value=([], 'square')),
                     get_performance_state=Mock(return_value=([], 'Speed')))
        exec(compile(ast.Module(body=callbacks, type_ignores=[]), str(source), 'exec'), scope)
        outputs = next(node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                       and getattr(node.targets[0], 'id', '') == 'load_data_outputs')
        self.assertEqual([node.id for node in outputs.right.elts], [
            'api_provider', 'api_model', 'api_refine_strength', 'api_enhance_prompt', 'api_creativity', 'composition_data'])
        for provider, key, refiner, strength in (
                (external_api.PROVIDER_REPLICATE, 'replicate:dreamina-v3.1', self.names[1], .45),
                (external_api.PROVIDER_FAL, 'fal:krea-v2-large', 'None', .25)):
            fields = external_api.get_generation_metadata(provider, key, refiner, strength)
            data = {k: v for _, k, v in fields}
            data.update(base_model=external_api.API_BASE_MODEL, refiner_model=refiner, version='test',
                        api_creativity='high', api_enhance_prompt=False, fal_api_key='do not import')
            controls = meta_parser.load_parameter_button_click(json.dumps(data), False, '')
            self.assertNotIn('do not import', str(controls))
            self.assertEqual(controls[23:25], [external_api.API_BASE_MODEL, refiner])
            self.assertEqual(controls[-6], provider)
            model = controls[-5]
            self.assertEqual(model['value'], external_api.get_model(key).label)
            self.assertEqual(model['choices'], external_api.get_model_choices(provider))
            self.assertEqual(controls[-4:-1], [strength, False, 'high'])
            self.assertEqual(scope['api_provider_changed'](provider, model['value'])[0]['value'], model['value'])
            updated = scope['base_model_changed'](*controls[23:25], 'square', 'Speed')
            self.assertEqual(updated[1]['value'], refiner)
            self.assertEqual(updated[3]['visible'], refiner != 'None')
            manual = scope['base_model_changed'](*controls[23:25], 'square', 'Speed', reset_api_refiner=True)
            self.assertEqual(manual[1]['value'], 'None')

    def test_local_import_preserves_api_controls_and_unknown_provider_model_is_rejected(self):
        updates = meta_parser.load_parameter_button_click(dict(base_model=self.names[0]), False, '')
        self.assertEqual(updates[-6:-1], [meta_parser.gr.update()] * 5)
        with self.assertRaises(meta_parser.gr.Error):
            meta_parser.load_parameter_button_click(dict(
                base_model=external_api.API_BASE_MODEL, api_provider=external_api.PROVIDER_REPLICATE,
                api_model='Krea 2 Large'), False, '')

    def test_refined_api_image_recovers_hashed_local_checkpoint(self):
        data = dict(generation_source='External API', base_model='model',
                    base_model_hash=hash_cache.sha256_from_cache(self.root / 'checkpoints' / self.names[1]),
                    api_provider=external_api.PROVIDER_FAL, api_model='Krea 2 Large', api_refine_strength=.55)
        controls = meta_parser.load_parameter_button_click(json.dumps(data), False, '')
        self.assertEqual(controls[23:25], [external_api.API_BASE_MODEL, self.names[1]])
        self.assertEqual(controls[-4], .55)

    def test_ambiguous_names_warn_and_never_pick_first_match(self):
        data = dict(base_model='model', refiner_model='model', refiner_model_hash='0123456789',
                    lora_combined_1='model : 0.5')
        with patch.object(meta_parser.gr, 'Warning') as warning:
            parsed = meta_parser.FooocusMetadataParser().to_json(data)
        self.assertTrue(warning.called)
        self.assertIsNone(parsed['base_model'])
        self.assertEqual(parsed['refiner_model'], 'None')
        self.assertNotIn('lora_combined_1', parsed)

    def test_inactive_options_clear_previous_image_settings(self):
        for scheme in flags.MetadataScheme:
            path = self.export(meta_parser.get_metadata_parser(scheme), 'png', prompt='tree')
            with Image.open(path) as image:
                raw, _ = meta_parser.read_info_from_image(image)
            data = meta_parser.get_metadata_parser(scheme).to_json(raw)
            controls = meta_parser.load_parameter_button_click(data, False, '')
            self.assertEqual(controls[7], -1)
            self.assertEqual(controls[13:17], ['Standard', config.default_pag_scale, 'off', 'off'])
            self.assertEqual(controls[22:25], [1, self.names[1], 'None'])
            self.assertEqual(controls[28], flags.default_vae)

    def test_a1111_steps_and_explicit_profiles(self):
        for steps, explicit, expected, override in (
            (60, '', 'Quality', -1), (10, '', 'Quality 10 (AYS)', -1), (4, '', 'Speed', 4),
            (4, ', Performance: Hyper-SD', 'Hyper-SD', -1), (27, '', 'Speed', 27),
            (60, ', Performance: Speed', 'Speed', 60),
        ):
            with self.subTest(steps=steps, explicit=explicit):
                raw = f'tree\nSteps: {steps}, Sampler: Euler, Seed: 42, Size: 1024x1024{explicit}'
                data = meta_parser.A1111MetadataParser().to_json(raw)
                controls = meta_parser.load_parameter_button_click(data, False, '')
                self.assertEqual(controls[5:7], [expected, override])

    def test_only_literal_structures_and_valid_field_types_are_accepted(self):
        for value in ('sum([1, 2])', '1 + 1', '[] * 3', '[True, 2]', '[-1, 256]', '[0, 256]'):
            with self.subTest(value=value), self.assertRaises((ValueError, SyntaxError)):
                meta_parser._resolution(value)
        with patch('builtins.eval', side_effect=AssertionError) as evaluate:
            controls = meta_parser.load_parameter_button_click(
                dict(styles='list()', resolution='tuple()', adm_guidance='(1, 2, "nan")',
                     freeu='(1, 2, 3, "invalid")'), False, '')
            evaluate.assert_not_called()
        self.assertNotEqual(controls[4], [])
        self.assertEqual(len(controls), len(meta_parser.load_parameter_button_click({}, False, '')))
        controls = meta_parser.load_parameter_button_click(
            dict(styles=['Fooocus V2'], resolution="('768', '768')", adm_guidance='(1, .5, .3)',
                 freeu=[1, 2, .5, .8]), False, '')
        self.assertEqual(controls[4], ['Fooocus V2'])
        self.assertEqual(controls[17:20], [1, .5, .3])
        self.assertEqual(meta_parser._resolution("('768', '768')"), (768, 768))

    def test_missing_exif_and_png_text_with_unrelated_exif(self):
        for fmt in flags.OutputFormat.list():
            path = private_logger.log(np.zeros((8, 8, 3), dtype=np.uint8), [], output_format=fmt)
            with Image.open(path) as image:
                self.assertEqual(meta_parser.read_info_from_image(image), (None, None))
        png = PngInfo()
        prompt = 'tree\nSteps: 30, Sampler: Euler, Seed: 42'
        png.add_text('parameters', prompt)
        exif = Image.Exif()
        exif[0x0131] = 'test'
        path = self.root / 'mixed.png'
        Image.new('RGB', (8, 8)).save(path, pnginfo=png, exif=exif)
        with Image.open(path) as image:
            self.assertEqual(meta_parser.read_info_from_image(image), (prompt, flags.MetadataScheme.A1111))

    def test_legacy_and_unicode_exif_comments(self):
        self.assertEqual(meta_parser._decode_comment('legacy'), 'legacy')
        self.assertEqual(meta_parser._decode_comment(b'ASCII\0\0\0legacy\0'), 'legacy')
        self.assertEqual(meta_parser._decode_comment(b'UNICODE\0' + '東京'.encode('utf-16')), '東京')
