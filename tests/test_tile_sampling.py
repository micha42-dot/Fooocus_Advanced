import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from ldm_patched.k_diffusion import sampling
from modules import constants, tiled_upscale


def load_function(path, name, **scope):
    source = Path(__file__).resolve().parents[1] / path
    tree = ast.parse(source.read_bytes())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    scope.update(torch=torch, os=os, np=np)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), scope)
    return scope[name]


class TestTileSampling(unittest.TestCase):
    def test_tile_encoding_uses_posterior_mode_and_separate_cache_entries(self):
        from ldm_patched.ldm.models.autoencoder import DiagonalGaussianRegularizer, use_posterior_mode
        from modules.latent_cache import LatentCache

        cache = LatentCache(4096)
        regularizer = DiagonalGaussianRegularizer()
        encoder = Mock()
        encoder.encode.side_effect = lambda pixels, vae: ({'samples': regularizer(pixels)[0]},)
        encode = load_function('modules/core.py', 'encode_vae', get_latent_cache=lambda: cache,
                               opVAEEncode=encoder, use_posterior_mode=use_posterior_mode)
        pixels = torch.zeros(2, 8, 4, 4)
        vae = Mock()
        ordinary = encode(vae, pixels)['samples']
        together = encode(vae, pixels, detail_tile=True)['samples']
        separate = torch.cat([encode(vae, tile, detail_tile=True)['samples'] for tile in pixels.split(1)])
        self.assertTrue(torch.equal(together, separate))
        self.assertEqual(torch.count_nonzero(together).item(), 0)
        self.assertFalse(torch.equal(ordinary, together))
        self.assertTrue(torch.equal(ordinary, encode(vae, pixels)['samples']))
        self.assertFalse(torch.equal(regularizer(pixels)[0], together))

    def test_batch_and_singleton_retries_draw_the_same_noise(self):
        prepare = load_function('ldm_patched/modules/sample.py', 'prepare_noise')
        seeds = [tiled_upscale.get_tile_seed(42, 0, x, constants.MAX_SEED) for x in (0, 768)]
        latent = torch.empty(2, 4, 8, 8)
        sigmas = torch.tensor([2., 1., .5, .25, 0.])
        initial = prepare(latent, seeds)
        self.assertTrue(torch.equal(initial, torch.cat([prepare(latent[:1], s) for s in seeds])))
        self.assertFalse(torch.equal(initial[0], initial[1]))
        for sampler, options in (
            (sampling.sample_euler_ancestral, {}), (sampling.sample_dpm_2_ancestral, {}),
            (sampling.sample_dpmpp_2s_ancestral, {}), (sampling.sample_lcm, {}),
            (sampling.sample_ddpm, {}), (sampling.sample_heun, dict(s_churn=.1)),
            (sampling.sample_restart, dict(restart_list={.5: [3, 1, 2.]})),
            (sampling.sample_dpmpp_2m_sde, {}),
        ):
            with self.subTest(sampler=sampler.__name__):
                def render(batch):
                    noise = prepare(latent[:len(batch)], batch)
                    return sampler(lambda x, sigma, **kw: x * .25, noise, sigmas,
                                   extra_args={'seed': batch}, disable=True, **options)

                together = render(seeds)
                torch.randn(32)  # Simulate unrelated work before a retry.
                separate = torch.cat([render([seed]) for seed in seeds])
                self.assertTrue(torch.equal(together, separate))
                self.assertTrue(torch.isfinite(together).all())

    def test_scalar_sampling_preserves_the_global_stream(self):
        with torch.random.fork_rng(devices=[]):
            x = torch.zeros(1, 4, 8, 8)
            torch.manual_seed(10)
            expected = torch.randn_like(x)
            torch.manual_seed(10)
            draw = sampling.default_noise_sampler(x, [42])
            self.assertFalse(torch.equal(draw(2, 1), draw(1, .5)))
            self.assertTrue(torch.equal(expected, sampling.default_noise_sampler(x, 42)(2, 1)))
            with self.assertRaises(ValueError):
                sampling.default_noise_sampler(x, [1, 2])

    def test_vae_refiner_increments_each_seed(self):
        settings = SimpleNamespace(eps_record=None)
        module = SimpleNamespace(
            patch=SimpleNamespace(patch_settings={os.getpid(): settings}, BrownianTreeNoiseSamplerPatched=Mock()),
            inpaint_worker=SimpleNamespace(current_task=None))
        manager = SimpleNamespace(get_torch_device=lambda: 'cpu')
        core = Mock()

        def sample(latent, start_step, last_step, **kwargs):
            if last_step > start_step and settings.eps_record is not None:
                settings.eps_record = latent['samples']
            return latent

        core.ksampler.side_effect = sample
        process = load_function(
            'modules/default_pipeline.py', 'process_diffusion', modules=module, core=core,
            ldm_patched=SimpleNamespace(modules=SimpleNamespace(model_management=manager)),
            final_unet=Mock(), final_vae=Mock(), final_refiner_unet=Mock(), final_refiner_vae=None,
            final_clip=Mock(), clip_separate=Mock(), vae_parse=lambda latent: latent,
            calculate_sigmas=lambda steps, **kw: torch.linspace(2., 0., steps + 1))
        for seeds, expected in ((7, 8), ([7], [8]), ([7, 30], [8, 31]), ((7, 30), [8, 31])):
            with self.subTest(seeds=seeds):
                core.reset_mock()
                count = 1 if isinstance(seeds, int) else len(seeds)
                process([], [], 3, 1, 64, 64, seeds, None, 'euler', 'normal',
                        latent={'samples': torch.zeros(count, 4, 8, 8)}, refiner_swap_method='vae')
                self.assertEqual([call.kwargs['seed'] for call in core.ksampler.call_args_list],
                                 [seeds, expected])

        for steps, expected in ((4, [1, 3]), (1, [1])):
            with self.subTest(steps=steps, switch=0):
                core.reset_mock()
                process([], [], steps, 0, 64, 64, 7, None, 'euler', 'normal',
                        latent={'samples': torch.zeros(1, 4, 8, 8)}, refiner_swap_method='vae')
                self.assertEqual([call.kwargs['last_step'] for call in core.ksampler.call_args_list], expected)
                self.assertIsNone(settings.eps_record)

    def test_oom_retries_with_the_original_coordinate_seeds(self):
        manager = SimpleNamespace(total_vram=24000)
        job = SimpleNamespace(last_stop=False, refiner_swap_method='joint', sampler_name='euler',
                              cfg_scale=4, disable_preview=True, deep_cache_profile='off')
        pipeline = Mock()
        pipeline.get_candidate_vae.return_value = (None, None)
        calls = []

        def diffuse(image_seed, **kwargs):
            calls.append(image_seed)
            if len(calls) == 1:
                raise torch.cuda.OutOfMemoryError()
            return [np.full((32, 32, 3), 100, np.uint8)]

        pipeline.process_diffusion.side_effect = diffuse
        scope = {k: v for k, v in vars(tiled_upscale).items() if not k.startswith('_')}
        scope.update(DEFAULT_TILE_SIZE=32, DEFAULT_TILE_OVERLAP=8, pipeline=pipeline, core=Mock(),
                     constants=constants, performance_metrics=Mock(), progressbar=Mock(),
                     args_manager=SimpleNamespace(args=SimpleNamespace(tiled_upscale_batch_size=2)),
                     ldm_patched=SimpleNamespace(modules=SimpleNamespace(model_management=manager)))
        render = load_function('modules/async_worker.py', 'process_tiled_detail_upscale', **scope)
        image = np.full((32, 56, 3), 100, np.uint8)
        with patch.object(torch.cuda, 'empty_cache'):
            images, progress = render(10, job, 0, 0, .28, 'normal',
                                      {tiled_upscale.TILED_DETAIL_LATENT_KEY: image},
                                      5, 3, [], [], {'task_seed': 42}, 0, 1)
        self.assertEqual([len(batch) for batch in calls], [2, 1, 1])
        self.assertTrue(all(call.kwargs['detail_tile'] for call in scope['core'].encode_vae.call_args_list))
        self.assertEqual(calls[0], calls[1] + calls[2])
        self.assertEqual(images[0].shape, image.shape)
        self.assertEqual(progress, 100)

    def test_in_place_blend_is_pixel_identical(self):
        rng = np.random.default_rng(42)
        accumulator = rng.uniform(-5, 320, size=(128, 256, 3)).astype(np.float32)
        weights = rng.random((128, 256, 1), dtype=np.float32)
        weights[0] = 0
        expected = np.clip(accumulator / np.maximum(weights, 1e-6), 0, 255).astype(np.uint8)
        np.testing.assert_array_equal(tiled_upscale.finish_tile_blend(accumulator, weights), expected)
