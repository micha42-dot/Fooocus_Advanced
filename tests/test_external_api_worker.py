import ast
from pathlib import Path
import random
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from modules import external_api


class TestExternalAPIWorker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the shipped worker without importing the GPU worker thread.
        path = Path(__file__).resolve().parents[1] / 'modules' / 'async_worker.py'
        worker = next(node for node in ast.parse(path.read_bytes()).body
                      if isinstance(node, ast.FunctionDef) and node.name == 'worker')
        functions = [node for node in worker.body if isinstance(node, ast.FunctionDef)
                     and node.name in ('generate_external_source_image', 'generate_direct_api_images')]
        handler = next(node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == 'handler')
        loop = next(node for node in handler.body if isinstance(node, ast.For) and isinstance(node.target, ast.Tuple)
                    and node.target.elts[0].id == 'current_task_id')
        cls.functions = compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec')
        cls.refinement = compile(ast.Module(body=[loop], type_ignores=[]), str(path), 'exec')

    def prompt_worker(self):
        from modules import config, constants, sdxl_styles, util

        root = Path(__file__).resolve().parents[1]
        path = root / 'modules' / 'async_worker.py'
        functions = [node for node in ast.walk(ast.parse(path.read_bytes()))
                     if isinstance(node, ast.FunctionDef) and node.name in (
                         'prepare_prompt_tasks', 'process_prompt', 'prepare_enhance_prompt', 'process_enhance')]
        functions.append(next(node for node in ast.parse((root / 'extras/expansion.py').read_bytes()).body
                              if isinstance(node, ast.FunctionDef) and node.name == 'safe_str'))
        pipeline = Mock()
        pipeline.final_expansion.side_effect = lambda text, seed: f'local {seed}'
        pipeline.clip_encode.side_effect = lambda texts, pool_top_k: list(texts)
        env = dict(random=random, pipeline=pipeline, constants=constants, external_api=external_api,
                   modules=SimpleNamespace(config=config, util=util), progressbar=Mock(),
                   remove_empty_str=util.remove_empty_str, apply_wildcards=util.apply_wildcards,
                   parse_lora_references_from_prompt=util.parse_lora_references_from_prompt,
                   apply_arrays=sdxl_styles.apply_arrays, apply_style=sdxl_styles.apply_style,
                   get_random_style=sdxl_styles.get_random_style, random_style_name=sdxl_styles.random_style_name)
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), env)
        task = SimpleNamespace(base_model_name=external_api.API_BASE_MODEL, refiner_model_name='local.safetensors',
                               seed=42, style_selections=[sdxl_styles.random_style_name], performance_selection=None,
                               performance_loras=[], loras=[], read_wildcards_in_order=False, vae_name='Default',
                               clip_skip=2, cfg_scale=4, warn=Mock())
        return env, task

    def test_enhance_uses_source_seed_array_position_and_style_after_skip(self):
        import inspect

        env, task = self.prompt_worker()
        task.prompt, task.negative_prompt = '[[fox,owl,cat]]', 'fog\nblur'
        task.freeu_enabled = task.translate_prompts = False
        render = Mock(return_value=([None], [], 1))
        env.update(process_task=render, apply_tomesd=Mock(), patch_samplers=Mock())
        enhance = env['process_enhance']
        args = dict.fromkeys(inspect.signature(enhance).parameters)
        args.update(async_task=task, prompt='', negative_prompt='', goals=[], current_progress=0,
                    use_expansion=False, use_style=True, inpaint_engine='None')
        for fixed_seed in (False, True):
            sources, _, _ = env['prepare_prompt_tasks'](task, task.prompt, task.negative_prompt, 3, fixed_seed, True)
            for index in (0, 2):
                source = sources[index]
                enhance(**dict(args, source_task=source))
                result = render.call_args.args[14]
                self.assertEqual(result['task_seed'], 42 if fixed_seed else 42 + index)
                self.assertEqual(result['task_prompt'].strip(), ['fox', 'owl', 'cat'][index])
                self.assertEqual(result['styles'], source['styles'])
                self.assertEqual(result['negative'], source['negative'])
                self.assertEqual(result['positive'], source['positive'])
            enhance(**dict(args, source_task=sources[2], prompt='[[white,black,gold]]'))
            result = render.call_args.args[14]
            self.assertEqual(result['task_prompt'].strip(), 'gold')
            self.assertEqual(result['styles'], sources[2]['styles'])
            self.assertEqual(result['negative'], sources[2]['negative'])
        enhance(**args)  # Standalone Enhance input.
        self.assertEqual(render.call_args.args[14]['task_prompt'], 'fox')

    def test_api_and_refiner_share_multiline_wildcards_styles_and_seeds(self):
        from modules import config, sdxl_styles

        env, task = self.prompt_worker()
        colors = 'red blue green gold black white orange pink'.split()
        with tempfile.TemporaryDirectory() as root, patch.multiple(
                config, path_wildcards=root, wildcard_filenames=['color.txt'], lora_filenames=['fine.safetensors']):
            (Path(root) / 'color.txt').write_text('\n'.join(colors), encoding='utf-8')
            prompt = 'mountain, <lora:fine:0.6>\n__color__ sky'
            negative = 'fog\nblur'
            direct, _, _ = env['prepare_prompt_tasks'](task, prompt, negative, 3, False, True)
            refined, expansion, loras, _ = env['process_prompt'](
                task, prompt, negative, [], 3, False, True, True, False, 0)
        self.assertTrue(expansion)
        self.assertEqual(loras, [('fine.safetensors', .6)])
        self.assertEqual([item['task_seed'] for item in refined], [42, 43, 44])
        for source, item in zip(direct, refined):
            rng = random.Random(item['task_seed'])
            self.assertEqual(item['positive'][-2], rng.choice(colors) + ' sky')
            self.assertEqual(item['styles'], [sdxl_styles.get_random_style(rng)])
            self.assertEqual(source['api_prompt'], item['api_prompt'])
            self.assertEqual(item['api_prompt'], '\n'.join(item['c'][:-1]))
            self.assertNotIn('<lora:', item['api_prompt'])
            self.assertEqual(item['c'][-1], f"local {item['task_seed']}")
            self.assertEqual(item['uc'][-2:], ['fog', 'blur'])

    def exercise(self, outcome, refine):
        events = []
        task = SimpleNamespace(api_model='fixture', output_format='png', api_enhance_prompt=True,
                               api_creativity='medium', api_do_not_store=True, last_stop=False,
                               black_out_nsfw=True, disable_intermediate_results=False, image_number=3,
                               should_enhance=False, composition=None, steps=1)
        prompts = [dict(api_prompt=str(i), task_seed=i) for i in range(3)]
        manager = SimpleNamespace(interrupt_processing_mutex=threading.RLock(),
                                  interrupt_current_processing=Mock(), InterruptProcessingException=InterruptedError)

        def provider(seed, cancel_requested, **kwargs):
            events.append(('request', seed))
            if seed == 1 and outcome in ('stop', 'skip', 'late-skip', 'late-stop'):
                task.last_stop = outcome.removeprefix('late-')
                if not outcome.startswith('late-') and cancel_requested():
                    raise external_api.ExternalAPICancelled(outcome)
            if seed == 1 and outcome == 'error':
                raise external_api.ExternalAPIError('provider unavailable')
            return [np.full((64, 80, 3), seed, dtype=np.uint8)]

        def save(job, height, images, prompt, expansion, width, loras):
            seed = prompt['task_seed']
            self.assertEqual((height, width), (64, 80))
            self.assertEqual(images[0][0, 0, 0], seed + 10)  # Censor ran before saving.
            events.append(('save', seed))
            return [str(seed)]

        def diffuse(*args):
            seed = args[14]['task_seed']
            self.assertEqual(args[9][0, 0, 0], seed)  # Encoded source matches the local conditioning.
            events.append(('save', seed))
            return [], [], 1

        env = dict(async_task=task, time=time, external_api=external_api, performance_metrics=Mock(),
                   modules=SimpleNamespace(config=SimpleNamespace(default_black_out_nsfw=False)),
                   ldm_patched=SimpleNamespace(modules=SimpleNamespace(model_management=manager)),
                   default_censor=lambda images: [images[0] + 10], save_and_log=save, yield_result=Mock(),
                   progressbar=Mock(), width=80, height=64, current_progress=1, api_key='fixture',
                   api_mode=True, tasks=[dict(c=1, uc=2, **p) for p in prompts],
                   initial_latent=None, HWC3=lambda img: img, active_boxes=lambda _: False,
                   core=SimpleNamespace(encode_vae=lambda vae, pixels: pixels, numpy_to_pytorch=lambda img: img),
                   pipeline=SimpleNamespace(final_vae=None), process_task=diffuse, all_steps=3,
                   callback=None, controlnet_canny_path=None, controlnet_cpds_path=None, denoising_strength=.3,
                   final_scheduler_name='test', goals=[], switch=0, loras=[], tiled=False,
                   use_expansion=False, preparation_steps=0, show_intermediate_results=True, persist_image=True,
                   get_sampling_step_count=lambda *args: 1)
        exec(self.functions, env)

        def run():
            if refine:
                exec(self.refinement, env)
            else:
                env['generate_direct_api_images'](task, prompts, 'fixture', 80, 64)

        with patch.object(external_api, 'generate_images', side_effect=provider):
            if outcome in ('error', 'stop', 'late-stop'):
                error = external_api.ExternalAPIError if outcome == 'error' else external_api.ExternalAPICancelled
                with self.assertRaises(error):
                    run()
            else:
                run()
        return events, manager

    def test_completed_results_are_saved_before_any_subsequent_request(self):
        for refine in (False, True):
            for outcome in ('error', 'stop', 'skip', 'late-skip', 'late-stop', 'complete'):
                with self.subTest(outcome=outcome, refine=refine):
                    events, manager = self.exercise(outcome, refine)
                    expected = [('request', 0), ('save', 0), ('request', 1)]
                    if outcome == 'complete':
                        expected.append(('save', 1))
                    if outcome not in ('error', 'stop', 'late-stop'):
                        expected.extend([('request', 2), ('save', 2)])
                    self.assertEqual(events, expected)
                    if outcome in ('skip', 'late-skip'):
                        manager.interrupt_current_processing.assert_called_once_with(False)
