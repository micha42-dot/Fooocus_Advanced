import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from modules import config, flags, hash_cache, meta_parser, private_logger


class TestMetadataImport(unittest.TestCase):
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
