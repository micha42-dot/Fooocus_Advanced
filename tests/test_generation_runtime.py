"""Exercise generation helpers on CPU without loading checkpoints or starting the UI."""

import ast
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from ldm_patched.k_diffusion import sampling
from modules.unet_cache import DeepCache, reset_unet_cache


ROOT = Path(__file__).resolve().parents[1]


def load_function(path, name, **scope):
    tree = ast.parse((ROOT / path).read_bytes())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    scope.update(torch=torch, np=np)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), scope)
    return scope[name]


class TestGenerationRuntime(unittest.TestCase):
    def run_joint_sampler(self, sampler, steps, switch):
        base, refiner, manager = Mock(), Mock(), Mock()
        base.memory_required.return_value = 0
        base.process_latent_out.side_effect = lambda x: x
        empty = Mock(return_value=[])
        sample = load_function(
            'modules/sample_hijack.py', 'sample_hacked', current_refiner=refiner,
            refiner_switch_step=switch, wrap_model=lambda m: SimpleNamespace(inner_model=m),
            resolve_areas_and_cond_masks=empty, calculate_start_end_timesteps=empty,
            pre_run_control=empty, apply_empty_x_to_equal_area=empty, encode_model_conds=empty,
            clip_separate_after_preparation=empty, cleanup_additional_models=empty,
            get_models_from_cond=empty, get_additional_models=Mock(return_value=([], 0)),
            ldm_patched=SimpleNamespace(modules=SimpleNamespace(model_management=manager)))
        calls, progress = [], []

        def run(wrapper, sigmas, args, callback, noise, *_):
            def predict(x, sigma, **kwargs):
                calls.append('B' if wrapper.inner_model is base else 'R')
                return x * .25

            def report(info):
                progress.append(info['i'])
                callback(info['i'], info['denoised'], info['x'], steps)

            if sampler is sampling.sample_dpm_fast:
                return sampler(predict, noise, sigmas[-2], sigmas[0], steps,
                               extra_args=args, callback=report, disable=True)
            opts = {'noise_sampler': lambda *_: 0.} if sampler is sampling.sample_dpmpp_sde else {}
            return sampler(predict, noise, sigmas, extra_args=args, callback=report, disable=True, **opts)

        with patch.dict('sys.modules', {'modules.patch': Mock()}), torch.random.fork_rng(devices=[]):
            sample(base, torch.ones(1, 4, 8, 8), [], [], 7., 'cpu',
                   SimpleNamespace(sample=run), torch.linspace(1., 0., steps + 1))
        self.assertEqual(manager.load_models_gpu.call_count, int('R' in calls))
        if sampler is not sampling.sample_dpm_fast:
            self.assertEqual(progress, list(range(steps)))
        self.assertEqual(progress[-1], steps - 1)
        return ''.join(calls)

    def test_joint_refiner_switch_counts_completed_steps(self):
        for steps, switch in ((30, 24), (10, 9), (10, 8), (4, 1), (10, 10), (1, 1)):
            with self.subTest(steps=steps, switch=switch):
                self.assertEqual(self.run_joint_sampler(sampling.sample_euler, steps, switch),
                                 'B' * switch + 'R' * (steps - switch))

    def test_joint_refiner_keeps_solver_stages_together(self):
        for sampler in (sampling.sample_heun, sampling.sample_dpm_2, sampling.sample_dpm_2_ancestral,
                        sampling.sample_dpmpp_2s_ancestral, sampling.sample_dpmpp_sde, sampling.sample_restart):
            with self.subTest(sampler=sampler.__name__):
                self.assertEqual(self.run_joint_sampler(sampler, 4, 2), 'BBBBRRR')
        self.assertEqual(self.run_joint_sampler(sampling.sample_heunpp2, 4, 2), 'BBBBBBRRR')
        self.assertEqual(self.run_joint_sampler(sampling.sample_dpm_fast, 10, 8), 'BBBBBBBBBR')

    def test_filter_blacks_out_whole_images_in_single_and_batch_inputs(self):
        censor = load_function('extras/censor.py', 'censor', model_management=Mock())
        checker = Mock()

        def filter_first(images, clip_input):
            self.assertEqual(images[0].shape, (6, 8, 3))
            images[0] = np.zeros_like(images[0])
            return images, [True] + [False] * (len(images) - 1)

        checker.safety_checker_model.model.side_effect = filter_first
        image = np.full((6, 8, 3), 255, dtype=np.uint8)
        image.setflags(write=False)
        result = censor(checker, image)
        self.assertEqual(Image.fromarray(result).size, (8, 6))
        self.assertFalse(result.any())
        for batch in ([image, image], np.stack([image, image])):
            result = censor(checker, batch)
            self.assertEqual(len(result), 2)
            self.assertFalse(result[0].any())
            np.testing.assert_array_equal(result[1], image)

    def test_translation_retries_after_failure_and_caches_success(self):
        service = Mock()
        service.translate_text.side_effect = [RuntimeError('offline'), 'hello']
        with patch.dict('sys.modules', translators=service):
            translate = runpy.run_path(str(ROOT / 'modules/translator.py'))['translate2en']
            self.assertEqual(translate('hallo', 'prompt'), 'hallo')
            self.assertEqual(translate('hallo', 'prompt'), 'hello')
            self.assertEqual(translate('hallo', 'prompt'), 'hello')
            self.assertEqual(service.translate_text.call_count, 2)
            self.assertEqual(translate('', 'prompt'), '')

    def test_image_conversion_is_pixel_exact_and_does_not_mutate_views(self):
        encode = load_function('modules/core.py', 'numpy_to_pytorch')
        decode = load_function('modules/core.py', 'pytorch_to_numpy')
        original = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
        for source in (original, original[::-1], original.astype(np.float32)):
            source.setflags(write=False)
            converted = encode(source)
            self.assertTrue(converted.is_contiguous())
            self.assertEqual(converted.dtype, torch.float32)
            np.testing.assert_array_equal(converted.numpy(), source.astype(np.float32)[None] / 255.)
            self.assertFalse(np.shares_memory(source, converted.numpy()))
        batch = torch.linspace(-.2, 1.2, 2 * 5 * 7 * 3).reshape(2, 5, 7, 3).transpose(1, 2)
        saved = batch.clone()
        result = decode(batch)
        np.testing.assert_array_equal(result, np.clip(saved.numpy() * 255., 0, 255).astype(np.uint8))
        self.assertTrue(torch.equal(saved, batch))

    def test_upscale_releases_model_after_retry_failure_or_interrupt(self):
        utils = Mock()
        manager = SimpleNamespace(get_torch_device=lambda: 'cpu', OOM_EXCEPTION=torch.cuda.OutOfMemoryError)
        upscale = load_function('ldm_patched/contrib/external_upscale_model.py', 'upscale',
                                model_management=manager, ldm_patched=SimpleNamespace(
                                    modules=SimpleNamespace(utils=utils)))
        image = torch.ones(1, 4, 4, 3)
        utils.get_tiled_scale_steps.return_value = 1
        for error, sizes in ((None, [512, 256]), (InterruptedError, [512]),
                             (torch.cuda.OutOfMemoryError, [512, 256, 128])):
            with self.subTest(error=error):
                model = Mock(scale=2)
                utils.tiled_scale.reset_mock()
                utils.tiled_scale.side_effect = error or [torch.cuda.OutOfMemoryError(), torch.zeros(1, 3, 8, 8)]
                if error:
                    with self.assertRaises(error):
                        upscale(None, model, image)
                else:
                    self.assertEqual(upscale(None, model, image)[0].shape, (1, 8, 8, 3))
                self.assertEqual([c.kwargs['tile_x'] for c in utils.tiled_scale.call_args_list], sizes)
                model.cpu.assert_called_once_with()
        model = Mock()
        model.to.side_effect = torch.cuda.OutOfMemoryError()
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            upscale(None, model, image)
        model.cpu.assert_called_once_with()

    def test_sampling_releases_features_and_keeps_progress_without_previews(self):
        sampler = Mock()
        preview = Mock(side_effect=FileNotFoundError('preview checkpoint unavailable'))
        ldm = SimpleNamespace(modules=SimpleNamespace(sample=sampler, samplers=Mock(), model_management=Mock()))
        ksampler = load_function('modules/core.py', 'ksampler', modules=Mock(), ldm_patched=ldm,
                                 reset_unet_cache=reset_unet_cache, get_previewer=preview)
        latent = torch.zeros(1, 4, 8, 8)
        caches = [DeepCache(), DeepCache()]
        models = [SimpleNamespace(model=SimpleNamespace(diffusion_model=SimpleNamespace(
            _fooocus_deep_cache=cache))) for cache in caches]
        for interrupt in (False, True):
            progress = Mock()

            def sample(*args, callback, **kwargs):
                for cache in caches:
                    step = torch.tensor([500])
                    plan = cache.begin(latent, step, None, None, None, {}, 9, 9)
                    cache.store(plan, step, latent, 1)
                    self.assertTrue(cache.states)
                callback(0, latent, latent, 30)
                if interrupt:
                    raise InterruptedError()
                return latent

            sampler.sample.side_effect = sample
            with patch.dict('sys.modules', {'modules.patch': Mock()}):
                def run():
                    return ksampler(models[0], [], [], {'samples': latent}, refiner=models[1], disable_noise=True,
                                    disable_preview=True, callback_function=progress, deep_cache_profile='balanced')
                if interrupt:
                    with self.assertRaises(InterruptedError):
                        run()
                else:
                    run()
            progress.assert_called_once_with(0, latent, latent, 30, None)
            preview.assert_not_called()
            for cache in caches:
                self.assertFalse(cache.states)
                self.assertEqual(cache.stats()['misses'], 1)
