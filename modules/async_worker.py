from modules.worker_queue import WorkerQueue

from extras.inpaint_mask import generate_mask_from_image, SAMOptions
from modules.enhance_masks import object_context_field, prepare_enhance_masks
from modules.composition import (EMPTY_COMPOSITION, COMPOSITION_METHOD, CompositionError, parse_composition,
                                 serialize_composition, active_boxes, validate_composition_mode,
                                 compose_conditioning, verify_composition_applied)
from modules.patch import PatchSettings, patch_settings, patch_all
from modules.guidance import (
    GUIDANCE_CFGPP,
    GUIDANCE_PAG,
    GUIDANCE_STANDARD,
    normalize_guidance_mode,
    supports_cfgpp_sampler,
)
import modules.config
import modules.model_families as model_families

patch_all()


class AsyncTask:
    def __init__(self, args):
        from modules.flags import (
            Performance,
            MetadataScheme,
            disabled,
            ip_list,
            normalize_inpaint_mask_model,
        )
        from modules.util import get_enabled_loras
        from modules.sdxl_styles import filter_styles
        from modules.config import default_max_lora_number
        import args_manager

        self.args = args.copy()
        self.yields = []
        self.warnings = set()
        self.results = []
        self.last_stop = False
        self.interrupted = False
        self.processing = False

        self.performance_loras = []
        self.tiled_upscale_tile_count = 1
        self.composition = EMPTY_COMPOSITION
        self.composition_metadata = None
        self.pending_enhanced_images = {}
        self.enhance_image_index = None

        if len(args) == 0:
            return

        args.reverse()
        self.generate_image_grid = args.pop()
        self.prompt = args.pop()
        self.negative_prompt = args.pop()
        self.translate_prompts = args.pop()
        self.style_selections = filter_styles(args.pop(), self.warn)

        self.performance_selection = Performance(args.pop())
        self.steps = self.performance_selection.steps()
        self.original_steps = self.steps

        self.aspect_ratios_selection = args.pop()
        self.image_number = args.pop()
        self.output_format = args.pop()
        self.seed = int(args.pop())
        self.read_wildcards_in_order = args.pop()
        self.sharpness = args.pop()
        self.cfg_scale = args.pop()
        self.guidance_mode = args.pop()
        self.pag_scale = args.pop()
        self.deep_cache_profile = args.pop()
        self.tomesd_profile = args.pop()
        self.base_model_name = args.pop()
        self.refiner_model_name = args.pop()
        self.refiner_switch = args.pop()
        self.api_provider = args.pop()
        self.api_model = args.pop()
        self.fal_api_key = args.pop()
        self.replicate_api_key = args.pop()
        self.api_refine_strength = float(args.pop())
        self.api_enhance_prompt = args.pop()
        self.api_creativity = args.pop()
        self.api_do_not_store = args.pop()
        self.loras = get_enabled_loras([(bool(args.pop()), str(args.pop()), float(args.pop())) for _ in
                                        range(default_max_lora_number)])
        self.input_image_checkbox = args.pop()
        self.current_tab = args.pop()
        self.uov_method = args.pop()
        self.uov_input_image = args.pop()
        self.outpaint_selections = args.pop()
        self.inpaint_input_image = args.pop()
        self.inpaint_additional_prompt = args.pop()
        self.inpaint_mask_image_upload = args.pop()

        self.disable_preview = args.pop()
        self.disable_intermediate_results = args.pop()
        self.disable_seed_increment = args.pop()
        self.black_out_nsfw = args.pop()
        self.adm_scaler_positive = args.pop()
        self.adm_scaler_negative = args.pop()
        self.adm_scaler_end = args.pop()
        self.adaptive_cfg = args.pop()
        self.clip_skip = args.pop()
        self.sampler_name = args.pop()
        self.scheduler_name = args.pop()
        performance_sampler_name = self.performance_selection.sampler_name()
        performance_scheduler_name = self.performance_selection.scheduler_name()
        if performance_sampler_name is not None:
            self.sampler_name = performance_sampler_name
        if performance_scheduler_name is not None:
            self.scheduler_name = performance_scheduler_name
        self.vae_name = args.pop()
        self.overwrite_step = args.pop()
        self.overwrite_switch = args.pop()
        self.overwrite_width = args.pop()
        self.overwrite_height = args.pop()
        self.overwrite_vary_strength = args.pop()
        self.overwrite_upscale_strength = args.pop()
        self.mixing_image_prompt_and_vary_upscale = args.pop()
        self.mixing_image_prompt_and_inpaint = args.pop()
        self.debugging_cn_preprocessor = args.pop()
        self.skipping_cn_preprocessor = args.pop()
        self.canny_low_threshold = args.pop()
        self.canny_high_threshold = args.pop()
        self.refiner_swap_method = args.pop()
        self.controlnet_softness = args.pop()
        self.freeu_enabled = args.pop()
        self.freeu_b1 = args.pop()
        self.freeu_b2 = args.pop()
        self.freeu_s1 = args.pop()
        self.freeu_s2 = args.pop()
        self.debugging_inpaint_preprocessor = args.pop()
        self.inpaint_disable_initial_latent = args.pop()
        self.inpaint_engine = args.pop()
        self.inpaint_strength = args.pop()
        self.inpaint_respective_field = args.pop()
        self.inpaint_advanced_masking_checkbox = args.pop()
        self.invert_mask_checkbox = args.pop()
        self.inpaint_erode_or_dilate = args.pop()
        self.save_final_enhanced_image_only = args.pop() if not args_manager.args.disable_image_log else False
        self.save_metadata_to_images = args.pop() if not args_manager.args.disable_metadata else False
        self.metadata_scheme = MetadataScheme(
            args.pop()) if not args_manager.args.disable_metadata else MetadataScheme.FOOOCUS

        self.cn_tasks = {x: [] for x in ip_list}
        for _ in range(modules.config.default_controlnet_image_count):
            cn_img = args.pop()
            cn_stop = args.pop()
            cn_weight = args.pop()
            cn_type = args.pop()
            if cn_img is not None:
                self.cn_tasks[cn_type].append([cn_img, cn_stop, cn_weight])

        self.debugging_dino = args.pop()
        self.dino_erode_or_dilate = args.pop()
        self.debugging_enhance_masks_checkbox = args.pop()

        self.enhance_input_image = args.pop()
        self.enhance_checkbox = args.pop()
        self.enhance_uov_method = args.pop()
        self.enhance_uov_processing_order = args.pop()
        self.enhance_uov_prompt_type = args.pop()
        self.enhance_ctrls = []
        for _ in range(modules.config.default_enhance_tabs):
            enhance_enabled = args.pop()
            enhance_mask_dino_prompt_text = args.pop()
            enhance_prompt = args.pop()
            enhance_negative_prompt = args.pop()
            enhance_mask_model = normalize_inpaint_mask_model(args.pop())
            enhance_mask_cloth_category = args.pop()
            enhance_mask_sam_model = args.pop()
            enhance_mask_text_threshold = args.pop()
            enhance_mask_box_threshold = args.pop()
            enhance_mask_sam_max_detections = args.pop()
            enhance_inpaint_disable_initial_latent = args.pop()
            enhance_inpaint_engine = args.pop()
            enhance_inpaint_strength = args.pop()
            enhance_inpaint_respective_field = args.pop()
            enhance_inpaint_erode_or_dilate = args.pop()
            enhance_mask_invert = args.pop()
            enhance_separate_objects = args.pop()
            if enhance_enabled:
                self.enhance_ctrls.append([
                    enhance_mask_dino_prompt_text,
                    enhance_prompt,
                    enhance_negative_prompt,
                    enhance_mask_model,
                    enhance_mask_cloth_category,
                    enhance_mask_sam_model,
                    enhance_mask_text_threshold,
                    enhance_mask_box_threshold,
                    enhance_mask_sam_max_detections,
                    enhance_inpaint_disable_initial_latent,
                    enhance_inpaint_engine,
                    enhance_inpaint_strength,
                    enhance_inpaint_respective_field,
                    enhance_inpaint_erode_or_dilate,
                    enhance_mask_invert,
                    enhance_separate_objects
                ])
        self.composition = args.pop() if args else EMPTY_COMPOSITION
        self.should_enhance = self.enhance_checkbox and (self.enhance_uov_method != disabled.casefold() or len(self.enhance_ctrls) > 0)
        self.images_to_enhance_count = 0
        self.enhance_stats = {}
        # Keep only the non-empty marker used by webui.generate_clicked, not the copied API keys.
        self.args = [True]

    def warn(self, message):
        # Enhance may parse the same prompt for every mask and image.
        if message not in self.warnings:
            self.warnings.add(message)
            print(f'[Fooocus] {message}')
            self.yields.append(['warning', message])


class EarlyReturnException(BaseException):
    pass


def worker(queue):
    import os
    import traceback
    import math
    import numpy as np
    import torch
    import time
    import shared
    import random
    from PIL import Image
    import modules.default_pipeline as pipeline
    import modules.core as core
    import modules.flags as flags
    import modules.patch
    import ldm_patched.modules.model_management
    import extras.preprocessors as preprocessors
    import modules.inpaint_worker as inpaint_worker
    import modules.constants as constants
    import extras.ip_adapter as ip_adapter
    import extras.face_crop
    import fooocus_version
    import args_manager
    import modules.performance_metrics as performance_metrics
    import modules.external_api as external_api

    from extras.censor import default_censor
    from modules.sdxl_styles import apply_style, get_random_style, fooocus_expansion, apply_arrays, random_style_name
    from modules.private_logger import log, persist_image_copy
    from extras.expansion import safe_str
    from modules.util import (remove_empty_str, HWC3, resize_image, get_image_shape_ceil, set_image_shape_ceil,
                              get_shape_ceil, resample_image, erode_or_dilate, parse_lora_references_from_prompt,
                              apply_wildcards)
    from modules.tiled_upscale import (
        BLEND_CONFIDENCE_POWER,
        DEFAULT_TILE_OVERLAP,
        DEFAULT_TILE_SIZE,
        TILED_DETAIL_LATENT_KEY,
        TILED_DETAIL_VERSION,
        anchor_tile_low_frequency,
        estimate_tiled_detail_tile_count,
        finish_tile_blend,
        get_padded_tile,
        get_tile_positions,
        get_tile_seed,
        get_tiled_detail_batch_size,
        get_tiled_detail_tile_count,
        get_upscale_factor,
        is_tiled_detail_upscale,
        make_blend_mask,
    )
    from modules.upscaler import perform_upscale
    from modules.flags import Performance
    from modules.meta_parser import get_metadata_parser

    pid = os.getpid()
    print(f'Started worker with PID {pid}')

    try:
        async_gradio_app = shared.gradio_root
        flag = f'''App started successful. Use the app with {str(async_gradio_app.local_url)} or {str(async_gradio_app.server_name)}:{str(async_gradio_app.server_port)}'''
        if async_gradio_app.share:
            flag += f''' or {async_gradio_app.share_url}'''
        print(flag)
    except Exception as e:
        print(e)

    def progressbar(async_task, number, text):
        print(f'[Fooocus] {text}')
        async_task.yields.append(['preview', (number, text, None)])

    def yield_result(async_task, imgs, progressbar_index, black_out_nsfw, censor=True, do_not_show_finished_images=False):
        if not isinstance(imgs, list):
            imgs = [imgs]

        if censor and (modules.config.default_black_out_nsfw or black_out_nsfw):
            progressbar(async_task, progressbar_index, 'Checking for NSFW content ...')
            imgs = default_censor(imgs)

        async_task.results = async_task.results + imgs

        if do_not_show_finished_images:
            return

        async_task.yields.append(['results', async_task.results])
        return

    def build_image_wall(async_task):
        results = []

        if len(async_task.results) < 2:
            return

        for img in async_task.results:
            if isinstance(img, (str, os.PathLike)):
                try:
                    with Image.open(img) as source:
                        img = np.asarray(source.convert('RGB'))
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    print(f'[Image grid] Skipping grid: {exc}')
                    return
            if not isinstance(img, np.ndarray):
                return
            if img.ndim != 3:
                return
            results.append(img)

        H, W, C = results[0].shape

        for img in results:
            Hn, Wn, Cn = img.shape
            if H != Hn:
                return
            if W != Wn:
                return
            if C != Cn:
                return

        cols = float(len(results)) ** 0.5
        cols = int(math.ceil(cols))
        rows = float(len(results)) / float(cols)
        rows = int(math.ceil(rows))

        wall = np.zeros(shape=(H * rows, W * cols, C), dtype=np.uint8)

        for y in range(rows):
            for x in range(cols):
                if y * cols + x < len(results):
                    img = results[y * cols + x]
                    wall[y * H:y * H + H, x * W:x * W + W, :] = img

        # must use deep copy otherwise gradio is super laggy. Do not use list.append() .
        async_task.results = async_task.results + [wall]
        return

    def is_tiled_detail_latent(latent):
        return isinstance(latent, dict) and TILED_DETAIL_LATENT_KEY in latent

    def get_sampling_step_count(steps, latent):
        if is_tiled_detail_latent(latent):
            image = latent[TILED_DETAIL_LATENT_KEY]
            height, width = image.shape[:2]
            return steps * get_tiled_detail_tile_count(height, width)
        return steps

    def process_tiled_detail_upscale(all_steps, async_task, base_progress, current_task_id, denoising_strength,
                                     final_scheduler_name, initial_latent, steps, switch, positive_cond,
                                     negative_cond, task, preparation_steps, total_count):
        image = initial_latent[TILED_DETAIL_LATENT_KEY]
        image_height, image_width = image.shape[:2]
        y_positions = get_tile_positions(image_height, DEFAULT_TILE_SIZE, DEFAULT_TILE_OVERLAP)
        x_positions = get_tile_positions(image_width, DEFAULT_TILE_SIZE, DEFAULT_TILE_OVERLAP)
        tile_positions = [(y, x) for y in y_positions for x in x_positions]
        total_tiles = len(tile_positions)
        tile_batch_size = get_tiled_detail_batch_size(
            total_vram_mb=ldm_patched.modules.model_management.total_vram,
            requested=max(0, getattr(args_manager.args, 'tiled_upscale_batch_size', 0)),
            total_tiles=total_tiles
        )

        print(f'[Tiled Detail Upscale {TILED_DETAIL_VERSION}] Processing {total_tiles} tiles at {DEFAULT_TILE_SIZE}px '
              f'with {DEFAULT_TILE_OVERLAP}px overlap. Batch size: {tile_batch_size}.')
        performance_metrics.record_counter('tiled_detail_tiles', total_tiles)

        accumulator = np.zeros((image_height, image_width, 3), dtype=np.float32)
        weights = np.zeros((image_height, image_width, 1), dtype=np.float32)
        completed_steps = 0
        tile_index = 0
        progress_scale = (100 - preparation_steps) / float(all_steps)

        candidate_vae, _ = pipeline.get_candidate_vae(
            steps=steps,
            switch=switch,
            denoise=denoising_strength,
            refiner_swap_method=async_task.refiner_swap_method
        )

        while tile_index < total_tiles:
            if async_task.last_stop is not False:
                ldm_patched.modules.model_management.interrupt_current_processing()

            current_batch = tile_positions[tile_index:tile_index + tile_batch_size]
            batch_end = tile_index + len(current_batch)
            progressbar(async_task, int(base_progress + progress_scale * completed_steps),
                        f'Tiled detail tiles {tile_index + 1}-{batch_end}/{total_tiles} ...')

            tiles = []
            tile_dimensions = []
            for y, x in current_batch:
                tile, tile_height, tile_width = get_padded_tile(image, y, x, DEFAULT_TILE_SIZE)
                tiles.append(tile)
                tile_dimensions.append((tile_height, tile_width))

            initial_pixels = torch.from_numpy(np.stack(tiles)).float().div_(255.0)
            tile_seeds = [
                get_tile_seed(task['task_seed'], y, x, constants.MAX_SEED)
                for y, x in current_batch
            ]

            def tile_callback(step, x0, latent_x, total_steps, preview):
                batch_progress = completed_steps + (step + 1) * len(current_batch)
                preview_progress = int(base_progress + progress_scale * batch_progress)
                async_task.yields.append(['preview', (
                    preview_progress,
                    f'Tiled detail tiles {tile_index + 1}-{batch_end}/{total_tiles}, '
                    f'step {step + 1}/{total_steps}, image {current_task_id + 1}/{total_count} ...',
                    preview
                )])

            tile_latent = None
            try:
                tile_latent = core.encode_vae(vae=candidate_vae, pixels=initial_pixels, detail_tile=True)
                tile_results = pipeline.process_diffusion(
                    positive_cond=positive_cond,
                    negative_cond=negative_cond,
                    steps=steps,
                    switch=switch,
                    width=DEFAULT_TILE_SIZE,
                    height=DEFAULT_TILE_SIZE,
                    # Keep one-element batches on the same per-tile noise path after a VRAM retry.
                    image_seed=tile_seeds,
                    callback=tile_callback,
                    sampler_name=async_task.sampler_name,
                    scheduler_name=final_scheduler_name,
                    latent=tile_latent,
                    denoise=denoising_strength,
                    tiled=False,
                    cfg_scale=async_task.cfg_scale,
                    refiner_swap_method=async_task.refiner_swap_method,
                    disable_preview=async_task.disable_preview,
                    deep_cache_profile=async_task.deep_cache_profile
                )
            except torch.cuda.OutOfMemoryError:
                if tile_batch_size == 1:
                    if ldm_patched.modules.model_management.downgrade_vram_policy(
                            'tiled detail upscale memory pressure'):
                        ldm_patched.modules.model_management.unload_all_models()
                        ldm_patched.modules.model_management.soft_empty_cache(force=True)
                        print('[Tiled Detail Upscale] Retrying after VRAM policy downgrade.')
                        performance_metrics.record_counter('tiled_detail_vram_retries')
                        continue
                    raise
                tile_batch_size = max(1, tile_batch_size // 2)
                print(f'[Tiled Detail Upscale] VRAM limit reached. Retrying with batch size {tile_batch_size}.')
                performance_metrics.record_counter('tiled_detail_vram_retries')
                del initial_pixels, tiles
                if tile_latent is not None:
                    del tile_latent
                torch.cuda.empty_cache()
                continue

            if len(tile_results) != len(current_batch):
                raise RuntimeError('Tiled detail upscale returned an unexpected image batch size.')

            for (y, x), (tile_height, tile_width), tile_result, reference_tile in zip(
                    current_batch, tile_dimensions, tile_results, tiles):
                tile_result = anchor_tile_low_frequency(tile_result, reference_tile)
                tile_result = tile_result[:tile_height, :tile_width]
                blend_mask = make_blend_mask(
                    tile_height=tile_height,
                    tile_width=tile_width,
                    y=y,
                    x=x,
                    image_height=image_height,
                    image_width=image_width,
                    overlap=DEFAULT_TILE_OVERLAP,
                    y_positions=y_positions,
                    x_positions=x_positions,
                    confidence_power=BLEND_CONFIDENCE_POWER,
                )[:, :, None]

                accumulator[y:y + tile_height, x:x + tile_width] += tile_result * blend_mask
                weights[y:y + tile_height, x:x + tile_width] += blend_mask

            completed_steps += steps * len(current_batch)
            tile_index = batch_end
            del initial_pixels, tiles, tile_latent, tile_results

        result = finish_tile_blend(accumulator, weights)
        return [result], int(base_progress + progress_scale * completed_steps)

    def process_task(all_steps, async_task, callback, controlnet_canny_path, controlnet_cpds_path, current_task_id,
                     denoising_strength, final_scheduler_name, goals, initial_latent, steps, switch, positive_cond,
                     negative_cond, task, loras, tiled, use_expansion, width, height, base_progress, preparation_steps,
                     total_count, show_intermediate_results, persist_image=True, deferred_output=None):
        if async_task.last_stop is not False:
            ldm_patched.modules.model_management.interrupt_current_processing()

        if is_tiled_detail_latent(initial_latent):
            if 'cn' in goals:
                print('[Tiled Detail Upscale] ControlNet inputs are skipped for tiled detail upscale.')
            imgs, current_progress = process_tiled_detail_upscale(
                all_steps, async_task, base_progress, current_task_id, denoising_strength, final_scheduler_name,
                initial_latent, steps, switch, positive_cond, negative_cond, task, preparation_steps, total_count)
        else:
            if 'cn' in goals:
                for cn_flag, cn_path in [
                    (flags.cn_canny, controlnet_canny_path),
                    (flags.cn_cpds, controlnet_cpds_path)
                ]:
                    for cn_img, cn_stop, cn_weight in async_task.cn_tasks[cn_flag]:
                        positive_cond, negative_cond = core.apply_controlnet(
                            positive_cond, negative_cond,
                            pipeline.loaded_ControlNets[cn_path], cn_img, cn_weight, 0, cn_stop)
            imgs = pipeline.process_diffusion(
                positive_cond=positive_cond,
                negative_cond=negative_cond,
                steps=steps,
                switch=switch,
                width=width,
                height=height,
                image_seed=task['task_seed'],
                callback=callback,
                sampler_name=async_task.sampler_name,
                scheduler_name=final_scheduler_name,
                latent=initial_latent,
                denoise=denoising_strength,
                tiled=tiled,
                cfg_scale=async_task.cfg_scale,
                refiner_swap_method=async_task.refiner_swap_method,
                disable_preview=async_task.disable_preview,
                deep_cache_profile=async_task.deep_cache_profile
            )

        verify_composition_applied(positive_cond)
        del positive_cond, negative_cond  # Save memory
        if inpaint_worker.current_task is not None:
            imgs = [inpaint_worker.current_task.post_process(x) for x in imgs]
        current_progress = int(base_progress + (100 - preparation_steps) / float(all_steps) *
                               get_sampling_step_count(steps, initial_latent))
        if modules.config.default_black_out_nsfw or async_task.black_out_nsfw:
            progressbar(async_task, current_progress, 'Checking for NSFW content ...')
            imgs = default_censor(imgs)
        task['sampling_steps'] = steps
        img_paths = []
        if deferred_output is not None:
            # Keep only the latest completed composite, including on Skip/Stop.
            deferred_output.update(height=height, imgs=imgs, task=task, use_expansion=use_expansion,
                                   width=width, loras=loras)
        else:
            progressbar(async_task, current_progress, f'Saving image {current_task_id + 1}/{total_count} to system ...')
            img_paths = save_and_log(async_task, height, imgs, task, use_expansion, width, loras, persist_image)
            yield_result(async_task, img_paths, current_progress, async_task.black_out_nsfw, False,
                         do_not_show_finished_images=not show_intermediate_results or async_task.disable_intermediate_results)

        return imgs, img_paths, current_progress

    def apply_patch_settings(async_task):
        async_task.guidance_mode = normalize_guidance_mode(async_task.guidance_mode)
        if async_task.deep_cache_profile not in flags.deep_cache_profiles:
            async_task.deep_cache_profile = 'off'
        if async_task.tomesd_profile not in flags.tomesd_profiles:
            async_task.tomesd_profile = 'off'
        if (async_task.cfg_scale <= 1.0
                and async_task.guidance_mode not in (GUIDANCE_STANDARD, GUIDANCE_PAG)):
            print('[Guidance] Guidance variant disabled because CFG is 1.0.')
            async_task.guidance_mode = GUIDANCE_STANDARD
        elif (async_task.guidance_mode == GUIDANCE_CFGPP
              and not supports_cfgpp_sampler(async_task.sampler_name)):
            print(f'[Guidance] CFG++ does not support {async_task.sampler_name}; using Standard guidance.')
            async_task.guidance_mode = GUIDANCE_STANDARD

        if getattr(args_manager.args, 'torch_compile', False):
            if async_task.guidance_mode == GUIDANCE_PAG:
                print('[Guidance] PAG is disabled while torch.compile is active.')
                async_task.guidance_mode = GUIDANCE_STANDARD
            if async_task.tomesd_profile != 'off':
                print('[ToMeSD] Disabled while torch.compile is active.')
                async_task.tomesd_profile = 'off'
        if async_task.guidance_mode == GUIDANCE_PAG and async_task.tomesd_profile != 'off':
            print('[ToMeSD] Disabled because PAG owns the self-attention patch path.')
            async_task.tomesd_profile = 'off'
        if async_task.tomesd_profile != 'off' and async_task.deep_cache_profile != 'off':
            print('[DeepCache] Disabled because ToMeSD changes transformer token layouts.')
            async_task.deep_cache_profile = 'off'

        patch_settings[pid] = PatchSettings(
            async_task.sharpness,
            async_task.adm_scaler_end,
            async_task.adm_scaler_positive,
            async_task.adm_scaler_negative,
            async_task.controlnet_softness,
            async_task.adaptive_cfg,
            async_task.guidance_mode,
            async_task.pag_scale
        )

    def log_image(async_task, image, metadata, metadata_parser=None, task=None, persist_image=True):
        path = log(image, metadata, metadata_parser, async_task.output_format, task, persist_image)
        if async_task.save_final_enhanced_image_only:
            pending = async_task.pending_enhanced_images
            index = async_task.enhance_image_index
            if persist_image:
                pending.pop(index, None)
            else:
                # All base images are generated before the first Enhance tab runs.
                if index is None:
                    index = len(pending)
                prompts = {k: task[k] for k in ('positive', 'negative') if k in task} if task else None
                pending[index] = (path, metadata, prompts)
        return path

    def persist_last_enhancement(async_task, image_index=None):
        indices = list(async_task.pending_enhanced_images) if image_index is None else (image_index,)
        for index in indices:
            pending = async_task.pending_enhanced_images.get(index)
            if pending is None:
                continue
            source, metadata, prompts = pending
            target = persist_image_copy(source, async_task.output_format, metadata, prompts)
            async_task.results = [target if isinstance(item, str) and item == source else item
                                  for item in async_task.results]
            del async_task.pending_enhanced_images[index]

    def save_and_log(async_task, height, imgs, task, use_expansion, width, loras, persist_image=True) -> list:
        img_paths = []
        sampling_steps = task.get('sampling_steps', async_task.steps)
        for x in imgs:
            d = [('Prompt', 'prompt', task['log_positive_prompt']),
                 ('Negative Prompt', 'negative_prompt', task['log_negative_prompt']),
                 ('Fooocus V2 Expansion', 'prompt_expansion', task['expansion']),
                 ('Styles', 'styles',
                  str(task['styles'] if not use_expansion else [fooocus_expansion] + task['styles'])),
                 ('Performance', 'performance', async_task.performance_selection.value),
                 ('Steps', 'steps', sampling_steps),
                 ('Resolution', 'resolution', str((width, height))),
                 ('Guidance Scale', 'guidance_scale', async_task.cfg_scale),
                 ('Sharpness', 'sharpness', async_task.sharpness),
                 ('ADM Guidance', 'adm_guidance', str((
                     modules.patch.patch_settings[pid].positive_adm_scale,
                     modules.patch.patch_settings[pid].negative_adm_scale,
                     modules.patch.patch_settings[pid].adm_scaler_end))),
                 ('Base Model', 'base_model', async_task.base_model_name),
                 ('Refiner Model', 'refiner_model', async_task.refiner_model_name),
                 ('Refiner Switch', 'refiner_switch', async_task.refiner_switch)]

            if async_task.base_model_name == external_api.API_BASE_MODEL:
                d.extend(external_api.get_generation_metadata(
                    async_task.api_provider,
                    async_task.api_model,
                    async_task.refiner_model_name,
                    async_task.api_refine_strength))
                d.extend([
                    ('Provider Prompt Enhancement', 'api_enhance_prompt', async_task.api_enhance_prompt),
                    ('Krea Creativity', 'api_creativity', async_task.api_creativity),
                ])

            if 'enhance_object_count' in task:
                d.extend([
                    ('Enhance Separate Objects', 'enhance_separate_objects', task['enhance_separate_objects']),
                    ('Enhanced Objects', 'enhance_object_count', task['enhance_object_count']),
                ])

            composition_metadata = getattr(async_task, 'composition_metadata', None)
            if composition_metadata:
                d.append(('Compose with boxes', 'composition', composition_metadata))
                d.append(('Composition Method', 'composition_method', COMPOSITION_METHOD))

            if async_task.refiner_model_name != 'None':
                if async_task.overwrite_switch > 0:
                    d.append(('Overwrite Switch', 'overwrite_switch', async_task.overwrite_switch))
                if async_task.refiner_swap_method != flags.refiner_swap_method:
                    d.append(('Refiner Swap Method', 'refiner_swap_method', async_task.refiner_swap_method))
            if modules.patch.patch_settings[pid].adaptive_cfg != modules.config.default_cfg_tsnr:
                d.append(
                    ('CFG Mimicking from TSNR', 'adaptive_cfg', modules.patch.patch_settings[pid].adaptive_cfg))
            if async_task.guidance_mode != GUIDANCE_STANDARD:
                d.append(('Guidance', 'guidance_mode', async_task.guidance_mode))
            if async_task.guidance_mode == GUIDANCE_PAG:
                d.append(('PAG Scale', 'pag_scale', async_task.pag_scale))
            if async_task.deep_cache_profile != 'off':
                d.append(('DeepCache', 'deep_cache_profile', async_task.deep_cache_profile))
            if async_task.tomesd_profile != 'off':
                d.append(('ToMeSD', 'tomesd_profile', async_task.tomesd_profile))
            if (is_tiled_detail_upscale(async_task.uov_method)
                    or is_tiled_detail_upscale(async_task.enhance_uov_method)):
                d.append(('Tiled Detail Upscale', 'tiled_detail_upscale', TILED_DETAIL_VERSION))

            if async_task.clip_skip > 1:
                d.append(('CLIP Skip', 'clip_skip', async_task.clip_skip))
            d.append(('Sampler', 'sampler', async_task.sampler_name))
            d.append(('Scheduler', 'scheduler', async_task.scheduler_name))
            d.append(('VAE', 'vae', async_task.vae_name))
            d.append(('Seed', 'seed', str(task['task_seed'])))

            if async_task.freeu_enabled:
                d.append(('FreeU', 'freeu',
                          str((async_task.freeu_b1, async_task.freeu_b2, async_task.freeu_s1, async_task.freeu_s2))))

            for li, (n, w) in enumerate(loras):
                if n != 'None':
                    d.append((f'LoRA {li + 1}', f'lora_combined_{li + 1}', f'{n} : {w}'))

            metadata_parser = None
            if async_task.save_metadata_to_images:
                if (async_task.base_model_name != external_api.API_BASE_MODEL
                        or async_task.refiner_model_name != 'None'):
                    metadata_parser = modules.meta_parser.get_metadata_parser(async_task.metadata_scheme)
                    metadata_base_model = async_task.refiner_model_name \
                        if async_task.base_model_name == external_api.API_BASE_MODEL \
                        else async_task.base_model_name
                    metadata_refiner_model = 'None' \
                        if async_task.base_model_name == external_api.API_BASE_MODEL \
                        else async_task.refiner_model_name
                    metadata_parser.set_data(
                        task['log_positive_prompt'], task['positive'],
                        task['log_negative_prompt'], task['negative'],
                        sampling_steps, metadata_base_model, metadata_refiner_model,
                        loras, async_task.vae_name)
            d.append(('Metadata Scheme', 'metadata_scheme',
                      async_task.metadata_scheme.value if metadata_parser is not None else False))
            d.append(('Version', 'version', fooocus_version.full_version))
            image_path = log_image(async_task, x, d, metadata_parser, task, persist_image)
            img_paths.append(image_path)
            performance_metrics.record_image(image_path, x)

        return img_paths

    def apply_control_nets(async_task, height, ip_adapter_face_path, ip_adapter_path, width, current_progress):
        for task in async_task.cn_tasks[flags.cn_canny]:
            cn_img, cn_stop, cn_weight = task
            cn_img = resize_image(HWC3(cn_img), width=width, height=height)

            if not async_task.skipping_cn_preprocessor:
                cn_img = preprocessors.canny_pyramid(cn_img, async_task.canny_low_threshold,
                                                     async_task.canny_high_threshold)

            cn_img = HWC3(cn_img)
            task[0] = core.numpy_to_pytorch(cn_img)
            if async_task.debugging_cn_preprocessor:
                yield_result(async_task, cn_img, current_progress, async_task.black_out_nsfw, do_not_show_finished_images=True)
        for task in async_task.cn_tasks[flags.cn_cpds]:
            cn_img, cn_stop, cn_weight = task
            cn_img = resize_image(HWC3(cn_img), width=width, height=height)

            if not async_task.skipping_cn_preprocessor:
                cn_img = preprocessors.cpds(cn_img)

            cn_img = HWC3(cn_img)
            task[0] = core.numpy_to_pytorch(cn_img)
            if async_task.debugging_cn_preprocessor:
                yield_result(async_task, cn_img, current_progress, async_task.black_out_nsfw, do_not_show_finished_images=True)
        for task in async_task.cn_tasks[flags.cn_ip]:
            cn_img, cn_stop, cn_weight = task
            cn_img = HWC3(cn_img)

            # https://github.com/tencent-ailab/IP-Adapter/blob/d580c50a291566bbf9fc7ac0f760506607297e6d/README.md?plain=1#L75
            cn_img = resize_image(cn_img, width=224, height=224, resize_mode=0)

            task[0] = ip_adapter.preprocess(cn_img, ip_adapter_path=ip_adapter_path)
            if async_task.debugging_cn_preprocessor:
                yield_result(async_task, cn_img, current_progress, async_task.black_out_nsfw, do_not_show_finished_images=True)
        for task in async_task.cn_tasks[flags.cn_ip_face]:
            cn_img, cn_stop, cn_weight = task
            cn_img = HWC3(cn_img)

            if not async_task.skipping_cn_preprocessor:
                cn_img = extras.face_crop.crop_image(cn_img)

            # https://github.com/tencent-ailab/IP-Adapter/blob/d580c50a291566bbf9fc7ac0f760506607297e6d/README.md?plain=1#L75
            cn_img = resize_image(cn_img, width=224, height=224, resize_mode=0)

            task[0] = ip_adapter.preprocess(cn_img, ip_adapter_path=ip_adapter_face_path)
            if async_task.debugging_cn_preprocessor:
                yield_result(async_task, cn_img, current_progress, async_task.black_out_nsfw, do_not_show_finished_images=True)
        all_ip_tasks = async_task.cn_tasks[flags.cn_ip] + async_task.cn_tasks[flags.cn_ip_face]
        if len(all_ip_tasks) > 0:
            pipeline.final_unet = ip_adapter.patch_model(pipeline.final_unet, all_ip_tasks)

    def apply_vary(async_task, uov_method, denoising_strength, uov_input_image, steps, switch, current_progress, advance_progress=False):
        if 'subtle' in uov_method:
            denoising_strength = 0.5
        if 'strong' in uov_method:
            denoising_strength = 0.85
        if async_task.overwrite_vary_strength > 0:
            denoising_strength = async_task.overwrite_vary_strength
        shape_ceil = get_image_shape_ceil(uov_input_image)
        if shape_ceil < 1024:
            print(f'[Vary] Image is resized because it is too small.')
            shape_ceil = 1024
        elif shape_ceil > 2048:
            print(f'[Vary] Image is resized because it is too big.')
            shape_ceil = 2048
        uov_input_image = set_image_shape_ceil(uov_input_image, shape_ceil)
        initial_pixels = core.numpy_to_pytorch(uov_input_image)
        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, 'VAE encoding ...')
        candidate_vae, _ = pipeline.get_candidate_vae(
            steps=steps,
            switch=switch,
            denoise=denoising_strength,
            refiner_swap_method=async_task.refiner_swap_method
        )
        initial_latent = core.encode_vae(vae=candidate_vae, pixels=initial_pixels)
        B, C, H, W = initial_latent['samples'].shape
        width = W * 8
        height = H * 8
        print(f'Final resolution is {str((width, height))}.')
        return uov_input_image, denoising_strength, initial_latent, width, height, current_progress

    def apply_inpaint(async_task, initial_latent, inpaint_head_model_path, inpaint_image,
                      inpaint_mask, inpaint_parameterized, denoising_strength, inpaint_respective_field, steps, switch,
                      inpaint_disable_initial_latent, current_progress, skip_apply_outpaint=False,
                      advance_progress=False):
        if not skip_apply_outpaint:
            inpaint_image, inpaint_mask = apply_outpaint(async_task, inpaint_image, inpaint_mask)

        inpaint_worker.current_task = inpaint_worker.InpaintWorker(
            image=inpaint_image,
            mask=inpaint_mask,
            use_fill=denoising_strength > 0.99,
            k=inpaint_respective_field
        )
        if async_task.debugging_inpaint_preprocessor:
            yield_result(async_task, inpaint_worker.current_task.visualize_mask_processing(), 100,
                         async_task.black_out_nsfw, do_not_show_finished_images=True)
            raise EarlyReturnException

        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, 'VAE Inpaint encoding ...')
        inpaint_pixel_fill = core.numpy_to_pytorch(inpaint_worker.current_task.interested_fill)
        inpaint_pixel_image = core.numpy_to_pytorch(inpaint_worker.current_task.interested_image)
        inpaint_pixel_mask = core.numpy_to_pytorch(inpaint_worker.current_task.interested_mask)
        candidate_vae, candidate_vae_swap = pipeline.get_candidate_vae(
            steps=steps,
            switch=switch,
            denoise=denoising_strength,
            refiner_swap_method=async_task.refiner_swap_method
        )
        latent_inpaint, latent_mask = core.encode_vae_inpaint(
            mask=inpaint_pixel_mask,
            vae=candidate_vae,
            pixels=inpaint_pixel_image)
        latent_swap = None
        if candidate_vae_swap is not None:
            if advance_progress:
                current_progress += 1
            progressbar(async_task, current_progress, 'VAE SD15 encoding ...')
            latent_swap = core.encode_vae(
                vae=candidate_vae_swap,
                pixels=inpaint_pixel_fill)['samples']
        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, 'VAE encoding ...')
        latent_fill = core.encode_vae(
            vae=candidate_vae,
            pixels=inpaint_pixel_fill)['samples']
        inpaint_worker.current_task.load_latent(
            latent_fill=latent_fill, latent_mask=latent_mask, latent_swap=latent_swap)
        if inpaint_parameterized:
            pipeline.final_unet = inpaint_worker.current_task.patch(
                inpaint_head_model_path=inpaint_head_model_path,
                inpaint_latent=latent_inpaint,
                inpaint_latent_mask=latent_mask,
                model=pipeline.final_unet
            )
        if not inpaint_disable_initial_latent:
            initial_latent = {'samples': latent_fill}
        B, C, H, W = latent_fill.shape
        height, width = H * 8, W * 8
        final_height, final_width = inpaint_worker.current_task.image.shape[:2]
        print(f'Final resolution is {str((final_width, final_height))}, latent is {str((width, height))}.')

        return denoising_strength, initial_latent, width, height, current_progress

    def apply_outpaint(async_task, inpaint_image, inpaint_mask):
        if len(async_task.outpaint_selections) > 0:
            H, W, C = inpaint_image.shape
            if 'top' in async_task.outpaint_selections:
                inpaint_image = np.pad(inpaint_image, [[int(H * 0.3), 0], [0, 0], [0, 0]], mode='edge')
                inpaint_mask = np.pad(inpaint_mask, [[int(H * 0.3), 0], [0, 0]], mode='constant',
                                      constant_values=255)
            if 'bottom' in async_task.outpaint_selections:
                inpaint_image = np.pad(inpaint_image, [[0, int(H * 0.3)], [0, 0], [0, 0]], mode='edge')
                inpaint_mask = np.pad(inpaint_mask, [[0, int(H * 0.3)], [0, 0]], mode='constant',
                                      constant_values=255)

            H, W, C = inpaint_image.shape
            if 'left' in async_task.outpaint_selections:
                inpaint_image = np.pad(inpaint_image, [[0, 0], [int(W * 0.3), 0], [0, 0]], mode='edge')
                inpaint_mask = np.pad(inpaint_mask, [[0, 0], [int(W * 0.3), 0]], mode='constant',
                                      constant_values=255)
            if 'right' in async_task.outpaint_selections:
                inpaint_image = np.pad(inpaint_image, [[0, 0], [0, int(W * 0.3)], [0, 0]], mode='edge')
                inpaint_mask = np.pad(inpaint_mask, [[0, 0], [0, int(W * 0.3)]], mode='constant',
                                      constant_values=255)

            inpaint_image = np.ascontiguousarray(inpaint_image.copy())
            inpaint_mask = np.ascontiguousarray(inpaint_mask.copy())
            async_task.inpaint_strength = 1.0
            async_task.inpaint_respective_field = 1.0
        return inpaint_image, inpaint_mask

    def apply_upscale(async_task, uov_input_image, uov_method, steps, switch, current_progress, advance_progress=False):
        H, W, C = uov_input_image.shape
        async_task.tiled_upscale_tile_count = 1
        use_tiled_detail = is_tiled_detail_upscale(uov_method)
        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, f'Upscaling image from {str((W, H))} ...')
        uov_input_image = perform_upscale(uov_input_image)
        print(f'Image upscaled.')
        f = get_upscale_factor(uov_method)
        shape_ceil = get_shape_ceil(H * f, W * f)
        if shape_ceil < 1024:
            print(f'[Upscale] Image is resized because it is too small.')
            uov_input_image = set_image_shape_ceil(uov_input_image, 1024)
            shape_ceil = 1024
        else:
            uov_input_image = resample_image(uov_input_image, width=W * f, height=H * f)
        image_is_super_large = shape_ceil > 2800
        if 'fast' in uov_method:
            direct_return = True
        elif image_is_super_large and not use_tiled_detail:
            print('Image is too large. Directly returned the SR image. '
                  'Usually directly return SR image at 4K resolution '
                  'yields better results than SDXL diffusion.')
            direct_return = True
        else:
            direct_return = False
        if direct_return:
            return direct_return, uov_input_image, None, None, None, None, None, current_progress

        tiled = True
        denoising_strength = 0.28 if use_tiled_detail else 0.382
        if async_task.overwrite_upscale_strength > 0:
            denoising_strength = async_task.overwrite_upscale_strength

        if use_tiled_detail:
            height, width = uov_input_image.shape[:2]
            async_task.tiled_upscale_tile_count = get_tiled_detail_tile_count(height, width)
            print(f'[Tiled Detail Upscale {TILED_DETAIL_VERSION}] Final resolution is {str((width, height))}. '
                  f'Tiles: {async_task.tiled_upscale_tile_count}.')
            return direct_return, uov_input_image, denoising_strength, {
                TILED_DETAIL_LATENT_KEY: uov_input_image
            }, tiled, width, height, current_progress

        initial_pixels = core.numpy_to_pytorch(uov_input_image)
        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, 'VAE encoding ...')
        candidate_vae, _ = pipeline.get_candidate_vae(
            steps=steps,
            switch=switch,
            denoise=denoising_strength,
            refiner_swap_method=async_task.refiner_swap_method
        )
        initial_latent = core.encode_vae(
            vae=candidate_vae,
            pixels=initial_pixels, tiled=True)
        B, C, H, W = initial_latent['samples'].shape
        width = W * 8
        height = H * 8
        print(f'Final resolution is {str((width, height))}.')
        return direct_return, uov_input_image, denoising_strength, initial_latent, tiled, width, height, current_progress

    def apply_overrides(async_task, steps, height, width):
        if async_task.overwrite_step > 0:
            steps = async_task.overwrite_step
        # A VAE swap needs a noise estimate from at least one base step.
        switch = max(1, round(steps * async_task.refiner_switch))
        if async_task.overwrite_switch > 0:
            switch = min(steps, int(async_task.overwrite_switch))
        if async_task.overwrite_width > 0:
            width = async_task.overwrite_width
        if async_task.overwrite_height > 0:
            height = async_task.overwrite_height
        return steps, switch, width, height

    def prepare_prompt_tasks(async_task, prompt, negative_prompt, image_number, disable_seed_increment, use_style,
                             source_task=None):
        """Resolve arrays, wildcards and styles once, in the local pipeline's seeded order."""
        inherit_positive = source_task is not None and prompt == async_task.prompt
        inherit_negative = source_task is not None and negative_prompt == async_task.negative_prompt
        prompts = remove_empty_str([safe_str(p) for p in prompt.splitlines()], default='')
        negative_prompts = remove_empty_str([safe_str(p) for p in negative_prompt.splitlines()], default='')
        prompt = prompts[0]
        negative_prompt = negative_prompts[0]
        has_prompt = bool(prompt)
        extra_positive_prompts = prompts[1:] if len(prompts) > 1 else []
        extra_negative_prompts = negative_prompts[1:] if len(negative_prompts) > 1 else []
        lora_filenames = modules.util.remove_performance_lora(modules.config.lora_filenames,
                                                              async_task.performance_selection)
        loras, prompt = parse_lora_references_from_prompt(prompt, async_task.loras,
                                                          modules.config.default_max_lora_number,
                                                          lora_filenames=lora_filenames, warn=async_task.warn)
        loras += async_task.performance_loras
        tasks = []
        indices = [source_task['image_index']] if source_task is not None else range(image_number)
        for i in indices:
            if source_task is not None:
                task_seed = source_task['task_seed']
            else:
                task_seed = (async_task.seed + (0 if disable_seed_increment else i)) % (constants.MAX_SEED + 1)
            task_rng = random.Random(task_seed)

            def resolve(text):
                return apply_wildcards(text, task_rng, i, async_task.read_wildcards_in_order)

            # Preserve the base RNG order. Enhance overrides must not re-roll inherited fields.
            task_prompt = source_task['task_prompt'] if inherit_positive else apply_arrays(resolve(prompt), i)
            task_negative_prompt = source_task['task_negative_prompt'] if inherit_negative else resolve(negative_prompt)
            task_extra_positive_prompts = (source_task['log_positive_prompt'].split('\n')[1:] if inherit_positive
                                           else [resolve(p) for p in extra_positive_prompts])
            task_extra_negative_prompts = (source_task['log_negative_prompt'].split('\n')[1:] if inherit_negative
                                           else [resolve(p) for p in extra_negative_prompts])

            positive_basic_workloads = []
            negative_basic_workloads = []

            task_styles = (source_task['styles'] if source_task is not None else async_task.style_selections).copy()
            if use_style:
                placeholder_replaced = False

                for j, s in enumerate(task_styles):
                    if s == random_style_name:
                        s = get_random_style(task_rng)
                        task_styles[j] = s
                    p, n, style_has_placeholder = apply_style(s, positive=task_prompt)
                    if style_has_placeholder:
                        placeholder_replaced = True
                    positive_basic_workloads = positive_basic_workloads + p
                    negative_basic_workloads = negative_basic_workloads + n

                if not placeholder_replaced:
                    positive_basic_workloads = [task_prompt] + positive_basic_workloads
            else:
                positive_basic_workloads.append(task_prompt)

            negative_basic_workloads.append(task_negative_prompt)  # Always use independent workload for negative.

            positive_basic_workloads = positive_basic_workloads + task_extra_positive_prompts
            negative_basic_workloads = negative_basic_workloads + task_extra_negative_prompts

            positive_basic_workloads = remove_empty_str(positive_basic_workloads, default=task_prompt)
            negative_basic_workloads = remove_empty_str(negative_basic_workloads, default=task_negative_prompt)

            tasks.append(dict(
                image_index=i, task_seed=task_seed,
                task_prompt=task_prompt,
                task_negative_prompt=task_negative_prompt,
                positive=positive_basic_workloads,
                negative=negative_basic_workloads,
                # Freeze the provider prompt before optional local Fooocus expansion.
                api_prompt='\n'.join(positive_basic_workloads),
                expansion='',
                c=None,
                uc=None,
                positive_top_k=len(positive_basic_workloads),
                negative_top_k=len(negative_basic_workloads),
                log_positive_prompt='\n'.join([task_prompt] + task_extra_positive_prompts),
                log_negative_prompt='\n'.join([task_negative_prompt] + task_extra_negative_prompts),
                styles=task_styles
            ))
        return tasks, loras, has_prompt

    def process_prompt(async_task, prompt, negative_prompt, base_model_additional_loras, image_number, disable_seed_increment, use_expansion, use_style,
                       use_synthetic_refiner, current_progress, advance_progress=False,
                       base_model_name=None, refiner_model_name=None, source_task=None):
        if async_task.base_model_name == external_api.API_BASE_MODEL and base_model_name is None:
            base_model_name = async_task.refiner_model_name
            refiner_model_name = 'None'
        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, 'Loading models ...')
        tasks, loras, has_prompt = prepare_prompt_tasks(
            async_task, prompt, negative_prompt, image_number, disable_seed_increment, use_style, source_task)
        use_expansion = use_expansion and has_prompt
        pipeline.refresh_everything(refiner_model_name=refiner_model_name or async_task.refiner_model_name,
                                    base_model_name=base_model_name or async_task.base_model_name,
                                    loras=loras, base_model_additional_loras=base_model_additional_loras,
                                    use_synthetic_refiner=use_synthetic_refiner, vae_name=async_task.vae_name)
        if use_expansion and not pipeline.supports_prompt_expansion():
            print('[SD1] Fooocus V2 prompt expansion is SDXL-only and has been disabled.')
            use_expansion = False
        pipeline.set_clip_skip(async_task.clip_skip)
        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, 'Processing prompts ...')
        if use_expansion:
            if advance_progress:
                current_progress += 1
            for i, t in enumerate(tasks):

                progressbar(async_task, current_progress, f'Preparing Fooocus text #{i + 1} ...')
                expansion = pipeline.final_expansion(t['task_prompt'], t['task_seed'])
                print(f'[Prompt Expansion] {expansion}')
                t['expansion'] = expansion
                t['positive'].append(expansion)
        if advance_progress:
            current_progress += 1
        for i, t in enumerate(tasks):
            progressbar(async_task, current_progress, f'Encoding positive #{i + 1} ...')
            t['c'] = pipeline.clip_encode(texts=t['positive'], pool_top_k=t['positive_top_k'])
        if advance_progress:
            current_progress += 1
        for i, t in enumerate(tasks):
            if abs(float(async_task.cfg_scale) - 1.0) < 1e-4:
                t['uc'] = pipeline.clone_cond(t['c'])
            else:
                progressbar(async_task, current_progress, f'Encoding negative #{i + 1} ...')
                t['uc'] = pipeline.clip_encode(texts=t['negative'], pool_top_k=t['negative_top_k'])
        return tasks, use_expansion, loras, current_progress

    def apply_freeu(async_task):
        print(f'FreeU is enabled!')
        pipeline.final_unet = core.apply_freeu(
            pipeline.final_unet,
            async_task.freeu_b1,
            async_task.freeu_b2,
            async_task.freeu_s1,
            async_task.freeu_s2
        )

    def apply_tomesd(async_task):
        if async_task.tomesd_profile == 'off':
            return
        print(f'[ToMeSD] Applying {async_task.tomesd_profile} token-merging profile.')
        pipeline.final_unet = core.apply_tomesd(pipeline.final_unet, async_task.tomesd_profile)
        if pipeline.final_refiner_unet is not None:
            pipeline.final_refiner_unet = core.apply_tomesd(
                pipeline.final_refiner_unet, async_task.tomesd_profile)

    def patch_discrete(unet, scheduler_name):
        return core.opModelSamplingDiscrete.patch(unet, scheduler_name, False)[0]

    def patch_edm(unet, scheduler_name):
        return core.opModelSamplingContinuousEDM.patch(unet, scheduler_name, 120.0, 0.002)[0]

    def patch_samplers(async_task):
        final_scheduler_name = async_task.scheduler_name

        if async_task.scheduler_name in ['lcm', 'tcd']:
            final_scheduler_name = 'sgm_uniform'
            if pipeline.final_unet is not None:
                pipeline.final_unet = patch_discrete(pipeline.final_unet, async_task.scheduler_name)
            if pipeline.final_refiner_unet is not None:
                pipeline.final_refiner_unet = patch_discrete(pipeline.final_refiner_unet, async_task.scheduler_name)

        elif async_task.scheduler_name == 'edm_playground_v2.5':
            final_scheduler_name = 'karras'
            if pipeline.final_unet is not None:
                pipeline.final_unet = patch_edm(pipeline.final_unet, async_task.scheduler_name)
            if pipeline.final_refiner_unet is not None:
                pipeline.final_refiner_unet = patch_edm(pipeline.final_refiner_unet, async_task.scheduler_name)

        return final_scheduler_name

    def set_hyper_sd_defaults(async_task, current_progress, advance_progress=False):
        print('Enter Hyper-SD mode.')
        if advance_progress:
            current_progress += 1
        progressbar(async_task, current_progress, 'Downloading Hyper-SD components ...')
        async_task.performance_loras += [(modules.config.downloading_sdxl_hyper_sd_lora(), 0.8)]
        if async_task.refiner_model_name != 'None':
            print(f'Refiner disabled in Hyper-SD mode.')
        async_task.refiner_model_name = 'None'
        async_task.sampler_name = 'dpmpp_sde_gpu'
        async_task.scheduler_name = 'karras'
        async_task.sharpness = 0.0
        async_task.cfg_scale = 1.0
        async_task.adaptive_cfg = 1.0
        async_task.refiner_switch = 1.0
        async_task.adm_scaler_positive = 1.0
        async_task.adm_scaler_negative = 1.0
        async_task.adm_scaler_end = 0.0
        return current_progress

    def set_lightning_defaults(async_task, current_progress, advance_progress=False):
        print('Enter Lightning mode.')
        if advance_progress:
            current_progress += 1
        progressbar(async_task, 1, 'Downloading Lightning components ...')
        async_task.performance_loras += [(modules.config.downloading_sdxl_lightning_lora(), 1.0)]
        if async_task.refiner_model_name != 'None':
            print(f'Refiner disabled in Lightning mode.')
        async_task.refiner_model_name = 'None'
        async_task.sampler_name = 'euler'
        async_task.scheduler_name = 'sgm_uniform'
        async_task.sharpness = 0.0
        async_task.cfg_scale = 1.0
        async_task.adaptive_cfg = 1.0
        async_task.refiner_switch = 1.0
        async_task.adm_scaler_positive = 1.0
        async_task.adm_scaler_negative = 1.0
        async_task.adm_scaler_end = 0.0
        return current_progress

    def set_lcm_defaults(async_task, current_progress, advance_progress=False):
        print('Enter LCM mode.')
        if advance_progress:
            current_progress += 1
        progressbar(async_task, 1, 'Downloading LCM components ...')
        async_task.performance_loras += [(modules.config.downloading_sdxl_lcm_lora(), 1.0)]
        if async_task.refiner_model_name != 'None':
            print(f'Refiner disabled in LCM mode.')
        async_task.refiner_model_name = 'None'
        async_task.sampler_name = 'lcm'
        async_task.scheduler_name = 'lcm'
        async_task.sharpness = 0.0
        async_task.cfg_scale = 1.0
        async_task.adaptive_cfg = 1.0
        async_task.refiner_switch = 1.0
        async_task.adm_scaler_positive = 1.0
        async_task.adm_scaler_negative = 1.0
        async_task.adm_scaler_end = 0.0
        return current_progress

    def apply_image_input(async_task, base_model_additional_loras, clip_vision_path, controlnet_canny_path,
                          controlnet_cpds_path, goals, inpaint_head_model_path, inpaint_image, inpaint_mask,
                          inpaint_parameterized,  ip_adapter_face_path, ip_adapter_path, ip_negative_path,
                          skip_prompt_processing, use_synthetic_refiner):
        if (async_task.current_tab == 'uov' or (
                async_task.current_tab == 'ip' and async_task.mixing_image_prompt_and_vary_upscale)) \
                and async_task.uov_method != flags.disabled.casefold() and async_task.uov_input_image is not None:
            async_task.uov_input_image, skip_prompt_processing, async_task.steps = prepare_upscale(
                async_task, goals, async_task.uov_input_image, async_task.uov_method, async_task.performance_selection,
                async_task.steps, 1, skip_prompt_processing=skip_prompt_processing)
        if (async_task.current_tab == 'inpaint' or (
                async_task.current_tab == 'ip' and async_task.mixing_image_prompt_and_inpaint)) \
                and isinstance(async_task.inpaint_input_image, dict):
            inpaint_image = async_task.inpaint_input_image['image']
            inpaint_mask = async_task.inpaint_input_image['mask'][:, :, 0]

            if async_task.inpaint_advanced_masking_checkbox:
                if isinstance(async_task.inpaint_mask_image_upload, dict):
                    if (isinstance(async_task.inpaint_mask_image_upload['image'], np.ndarray)
                            and isinstance(async_task.inpaint_mask_image_upload['mask'], np.ndarray)
                            and async_task.inpaint_mask_image_upload['image'].ndim == 3):
                        async_task.inpaint_mask_image_upload = np.maximum(
                            async_task.inpaint_mask_image_upload['image'],
                            async_task.inpaint_mask_image_upload['mask'])
                if isinstance(async_task.inpaint_mask_image_upload,
                              np.ndarray) and async_task.inpaint_mask_image_upload.ndim == 3:
                    H, W, C = inpaint_image.shape
                    async_task.inpaint_mask_image_upload = resample_image(async_task.inpaint_mask_image_upload,
                                                                          width=W, height=H)
                    async_task.inpaint_mask_image_upload = np.mean(async_task.inpaint_mask_image_upload, axis=2)
                    async_task.inpaint_mask_image_upload = (async_task.inpaint_mask_image_upload > 127).astype(
                        np.uint8) * 255
                    inpaint_mask = np.maximum(inpaint_mask, async_task.inpaint_mask_image_upload)

            if int(async_task.inpaint_erode_or_dilate) != 0:
                inpaint_mask = erode_or_dilate(inpaint_mask, async_task.inpaint_erode_or_dilate)

            if async_task.invert_mask_checkbox:
                inpaint_mask = 255 - inpaint_mask

            inpaint_image = HWC3(inpaint_image)
            if isinstance(inpaint_image, np.ndarray) and isinstance(inpaint_mask, np.ndarray) \
                    and (np.any(inpaint_mask > 127) or len(async_task.outpaint_selections) > 0):
                progressbar(async_task, 1, 'Downloading upscale models ...')
                modules.config.downloading_upscale_model()
                if inpaint_parameterized:
                    progressbar(async_task, 1, 'Downloading inpainter ...')
                    inpaint_head_model_path, inpaint_patch_model_path = modules.config.downloading_inpaint_models(
                        async_task.inpaint_engine)
                    base_model_additional_loras += [(inpaint_patch_model_path, 1.0)]
                    print(f'[Inpaint] Current inpaint model is {inpaint_patch_model_path}')
                    if async_task.refiner_model_name == 'None':
                        use_synthetic_refiner = True
                        async_task.refiner_switch = 0.8
                else:
                    inpaint_head_model_path, inpaint_patch_model_path = None, None
                    print(f'[Inpaint] Parameterized inpaint is disabled.')
                if async_task.inpaint_additional_prompt != '':
                    if async_task.prompt == '':
                        async_task.prompt = async_task.inpaint_additional_prompt
                    else:
                        async_task.prompt = async_task.inpaint_additional_prompt + '\n' + async_task.prompt
                goals.append('inpaint')
        if async_task.current_tab == 'ip' or \
                async_task.mixing_image_prompt_and_vary_upscale or \
                async_task.mixing_image_prompt_and_inpaint:
            goals.append('cn')
            progressbar(async_task, 1, 'Downloading control models ...')
            if len(async_task.cn_tasks[flags.cn_canny]) > 0:
                controlnet_canny_path = modules.config.downloading_controlnet_canny()
            if len(async_task.cn_tasks[flags.cn_cpds]) > 0:
                controlnet_cpds_path = modules.config.downloading_controlnet_cpds()
            if len(async_task.cn_tasks[flags.cn_ip]) > 0:
                clip_vision_path, ip_negative_path, ip_adapter_path = modules.config.downloading_ip_adapters('ip')
            if len(async_task.cn_tasks[flags.cn_ip_face]) > 0:
                clip_vision_path, ip_negative_path, ip_adapter_face_path = modules.config.downloading_ip_adapters(
                    'face')
        if async_task.current_tab == 'enhance' and async_task.enhance_input_image is not None:
            goals.append('enhance')
            skip_prompt_processing = True
            async_task.enhance_input_image = HWC3(async_task.enhance_input_image)
        return base_model_additional_loras, clip_vision_path, controlnet_canny_path, controlnet_cpds_path, inpaint_head_model_path, inpaint_image, inpaint_mask, ip_adapter_face_path, ip_adapter_path, ip_negative_path, skip_prompt_processing, use_synthetic_refiner

    def prepare_upscale(async_task, goals, uov_input_image, uov_method, performance, steps, current_progress,
                        advance_progress=False, skip_prompt_processing=False):
        uov_input_image = HWC3(uov_input_image)
        if 'vary' in uov_method:
            goals.append('vary')
        elif 'upscale' in uov_method:
            goals.append('upscale')
            if 'fast' in uov_method:
                skip_prompt_processing = True
                steps = 0
            else:
                steps = performance.steps_uov()

            if advance_progress:
                current_progress += 1
            progressbar(async_task, current_progress, 'Downloading upscale models ...')
            modules.config.downloading_upscale_model()
        return uov_input_image, skip_prompt_processing, steps

    def prepare_enhance_prompt(prompt: str, fallback_prompt: str, translate: bool, prompt_type: str):
        if prompt == fallback_prompt or not any(safe_str(p) for p in prompt.splitlines()):
            prompt = fallback_prompt
        else:
            if translate:
                # only initialize when needed, requires an internet connection
                from modules.translator import translate2en
                prompt = translate2en(prompt, prompt_type)
        return prompt

    def stop_processing(async_task, processing_start_time):
        async_task.processing = False
        processing_time = time.perf_counter() - processing_start_time
        performance_metrics.record_stage('processing', processing_time)
        print(f'Processing time (total): {processing_time:.2f} seconds')

    def process_enhance(all_steps, async_task, callback, controlnet_canny_path, controlnet_cpds_path,
                        current_progress, current_task_id, denoising_strength, inpaint_disable_initial_latent,
                        inpaint_engine, inpaint_respective_field, inpaint_strength,
                        prompt, negative_prompt, final_scheduler_name, goals, height, img, mask,
                        preparation_steps, steps, switch, tiled, total_count, use_expansion, use_style,
                        use_synthetic_refiner, width, show_intermediate_results=True, persist_image=True,
                        deferred_output=None, source_task=None):
        base_model_additional_loras = []
        inpaint_head_model_path = None
        inpaint_parameterized = inpaint_engine != 'None'  # inpaint_engine = None, improve detail
        initial_latent = None

        prompt = prepare_enhance_prompt(prompt, async_task.prompt, async_task.translate_prompts, 'prompt')
        negative_prompt = prepare_enhance_prompt(negative_prompt, async_task.negative_prompt,
                                                 async_task.translate_prompts, 'negative prompt')

        if 'vary' in goals:
            img, denoising_strength, initial_latent, width, height, current_progress = apply_vary(
                async_task, async_task.enhance_uov_method, denoising_strength, img, steps, switch, current_progress)
        if 'upscale' in goals:
            direct_return, img, denoising_strength, initial_latent, tiled, width, height, current_progress = apply_upscale(
                async_task, img, async_task.enhance_uov_method, steps, switch, current_progress)
            if direct_return:
                d = [('Upscale (Fast)', 'upscale_fast', '2x')]
                if modules.config.default_black_out_nsfw or async_task.black_out_nsfw:
                    progressbar(async_task, current_progress, 'Checking for NSFW content ...')
                    img = default_censor(img)
                progressbar(async_task, current_progress, f'Saving image {current_task_id + 1}/{total_count} to system ...')
                uov_image_path = log_image(async_task, img, d, persist_image=persist_image)
                yield_result(async_task, uov_image_path, current_progress, async_task.black_out_nsfw, False,
                             do_not_show_finished_images=not show_intermediate_results or async_task.disable_intermediate_results)
                return current_progress, img, prompt, negative_prompt

        if 'inpaint' in goals and inpaint_parameterized:
            progressbar(async_task, current_progress, 'Downloading inpainter ...')
            inpaint_head_model_path, inpaint_patch_model_path = modules.config.downloading_inpaint_models(
                inpaint_engine)
            if inpaint_patch_model_path not in base_model_additional_loras:
                base_model_additional_loras += [(inpaint_patch_model_path, 1.0)]
        progressbar(async_task, current_progress, 'Preparing enhance prompts ...')
        # positive and negative conditioning aren't available here anymore, process prompt again
        tasks_enhance, use_expansion, loras, current_progress = process_prompt(
            async_task, prompt, negative_prompt, base_model_additional_loras, 1, True,
            use_expansion, use_style, use_synthetic_refiner, current_progress, source_task=source_task)
        task_enhance = tasks_enhance[0]
        # TODO could support vary, upscale and CN in the future
        # if 'cn' in goals:
        #     apply_control_nets(async_task, height, ip_adapter_face_path, ip_adapter_path, width)
        if async_task.freeu_enabled:
            apply_freeu(async_task)
        apply_tomesd(async_task)
        patch_samplers(async_task)
        if 'inpaint' in goals:
            denoising_strength, initial_latent, width, height, current_progress = apply_inpaint(
                async_task, None, inpaint_head_model_path, img, mask,
                inpaint_parameterized, inpaint_strength,
                inpaint_respective_field, steps, switch, inpaint_disable_initial_latent,
                current_progress, True)
        imgs, img_paths, current_progress = process_task(all_steps, async_task, callback, controlnet_canny_path,
                                                         controlnet_cpds_path, current_task_id, denoising_strength,
                                                         final_scheduler_name, goals, initial_latent, steps, switch,
                                                         task_enhance['c'], task_enhance['uc'], task_enhance, loras,
                                                         tiled, use_expansion, width, height, current_progress,
                                                         preparation_steps, total_count, show_intermediate_results,
                                                         persist_image, deferred_output=deferred_output)

        del task_enhance['c'], task_enhance['uc']  # Save memory
        return current_progress, imgs[0], prompt, negative_prompt

    def enhance_upscale(all_steps, async_task, base_progress, callback, controlnet_canny_path, controlnet_cpds_path,
                        current_task_id, denoising_strength, done_steps_inpainting, done_steps_upscaling, enhance_steps,
                        prompt, negative_prompt, final_scheduler_name, height, img, preparation_steps, tiled,
                        total_count, use_expansion, use_style, use_synthetic_refiner, width, persist_image=True,
                        source_task=None):
        # reset inpaint worker to prevent tensor size issues and not mix upscale and inpainting
        inpaint_worker.current_task = None

        current_progress = int(base_progress + (100 - preparation_steps) / float(all_steps) * (done_steps_upscaling + done_steps_inpainting))
        goals_enhance = []
        img, skip_prompt_processing, steps = prepare_upscale(
            async_task, goals_enhance, img, async_task.enhance_uov_method, async_task.performance_selection,
            enhance_steps, current_progress)
        steps, switch, _, _ = apply_overrides(async_task, steps, height, width)
        exception_result = ''
        if len(goals_enhance) > 0:
            try:
                current_progress, img, prompt, negative_prompt = process_enhance(
                    all_steps, async_task, callback, controlnet_canny_path,
                    controlnet_cpds_path, current_progress, current_task_id, denoising_strength, False,
                    'None', 0.0, 0.0, prompt, negative_prompt, final_scheduler_name,
                    goals_enhance, height, img, None, preparation_steps, steps, switch, tiled, total_count,
                    use_expansion, use_style, use_synthetic_refiner, width, persist_image=persist_image,
                    source_task=source_task)

            except ldm_patched.modules.model_management.InterruptProcessingException:
                async_task.interrupted = True
                if async_task.last_stop == 'skip':
                    print('User skipped')
                    async_task.last_stop = False
                    # also skip all enhance steps for this image, but add the steps to the progress bar
                    if async_task.enhance_uov_processing_order == flags.enhancement_uov_before:
                        done_steps_inpainting += len(async_task.enhance_ctrls) * enhance_steps
                    exception_result = 'continue'
                else:
                    print('User stopped')
                    exception_result = 'break'
            finally:
                step_multiplier = async_task.tiled_upscale_tile_count \
                    if is_tiled_detail_upscale(async_task.enhance_uov_method) else 1
                done_steps_upscaling += steps * step_multiplier
        return current_task_id, done_steps_inpainting, done_steps_upscaling, img, exception_result

    def generate_external_source_image(async_task, api_task, api_key, width, height, index, current_progress):
        api_started = time.perf_counter()
        try:
            progressbar(
                async_task, current_progress,
                f'Generating API image {index + 1}/{async_task.image_number} ...')
            generated = external_api.generate_images(
                model_key=async_task.api_model,
                api_key=api_key,
                prompt=api_task['api_prompt'],
                width=width,
                height=height,
                num_images=1,
                seed=api_task['task_seed'],
                output_format=async_task.output_format,
                enhance_prompt=async_task.api_enhance_prompt,
                creativity=async_task.api_creativity,
                store_io=not async_task.api_do_not_store,
                cancel_requested=lambda: async_task.last_stop is not False,
                status_callback=lambda message: progressbar(async_task, current_progress, message),
            )
            # Stop/Skip can arrive just as the provider returns the decoded image.
            if async_task.last_stop is not False:
                raise external_api.ExternalAPICancelled('API image cancelled.')
            return generated[0]
        except external_api.ExternalAPICancelled:
            manager = ldm_patched.modules.model_management
            with manager.interrupt_processing_mutex:
                if async_task.last_stop != 'skip':
                    raise
                async_task.interrupted = True
                async_task.last_stop = False
                manager.interrupt_current_processing(False)
            return None
        finally:
            performance_metrics.record_stage('external_api', time.perf_counter() - api_started)

    def generate_direct_api_images(async_task, api_tasks, api_key, width, height):
        for index, task in enumerate(api_tasks):
            progress = int(100 * index / len(api_tasks))
            image = generate_external_source_image(async_task, task, api_key, width, height, index, progress)
            if image is None:
                continue
            if modules.config.default_black_out_nsfw or async_task.black_out_nsfw:
                progressbar(async_task, progress, 'Checking for NSFW content ...')
                image = default_censor([image])[0]
            image_height, image_width = image.shape[:2]
            paths = save_and_log(async_task, image_height, [image], task, False, image_width, [])
            yield_result(async_task, paths, int(100 * (index + 1) / len(api_tasks)),
                         async_task.black_out_nsfw, False, async_task.disable_intermediate_results)

    @torch.no_grad()
    @torch.inference_mode()
    def handler(async_task: AsyncTask):
        preparation_start_time = time.perf_counter()
        manager = ldm_patched.modules.model_management
        with manager.interrupt_processing_mutex:
            if async_task.last_stop == 'stop':
                return
            manager.interrupt_current_processing(False)
            async_task.processing = True

        async_task.outpaint_selections = [o.lower() for o in async_task.outpaint_selections]
        base_model_additional_loras = []
        async_task.uov_method = async_task.uov_method.casefold()
        async_task.enhance_uov_method = async_task.enhance_uov_method.casefold()

        if fooocus_expansion in async_task.style_selections:
            use_expansion = True
            async_task.style_selections.remove(fooocus_expansion)
        else:
            use_expansion = False

        use_style = len(async_task.style_selections) > 0
        api_mode = async_task.base_model_name == external_api.API_BASE_MODEL
        async_task.composition = parse_composition(async_task.composition)
        validate_composition_mode(async_task.composition, api_mode=api_mode)
        base_model_family = model_families.FAMILY_UNKNOWN
        if not api_mode:
            base_model_family = model_families.detect_model_family(
                async_task.base_model_name,
                modules.config.paths_checkpoints,
            )
        sd1_base_mode = base_model_family == model_families.FAMILY_SD1

        if sd1_base_mode:
            if use_expansion:
                print('[SD1] Fooocus V2 prompt expansion is SDXL-only and has been disabled.')
                use_expansion = False
            if async_task.refiner_model_name != 'None':
                print('[SD1] Refiner disabled for SD 1.4/1.5 base generation.')
                async_task.refiner_model_name = 'None'
            if async_task.input_image_checkbox:
                print('[SD1] Image Input is not part of the initial SD 1.4/1.5 implementation; using text-to-image.')
                async_task.input_image_checkbox = False
            if flags.Performance.has_restricted_features(async_task.performance_selection):
                print(
                    f'[SD1] {async_task.performance_selection.value} uses an SDXL LoRA; '
                    f'falling back to {Performance.SPEED.value}.'
                )
                async_task.performance_selection = Performance.SPEED
                async_task.steps = async_task.performance_selection.steps()
                async_task.original_steps = async_task.steps

        api_local_model_name = None
        entered_api_key = ''
        if api_mode:
            entered_api_key = async_task.fal_api_key \
                if async_task.api_provider == external_api.PROVIDER_FAL \
                else async_task.replicate_api_key
        async_task.fal_api_key = ''
        async_task.replicate_api_key = ''

        if not api_mode and async_task.base_model_name == async_task.refiner_model_name:
            print(f'Refiner disabled because base model and refiner are same.')
            async_task.refiner_model_name = 'None'

        current_progress = 0
        if async_task.performance_selection == Performance.EXTREME_SPEED:
            set_lcm_defaults(async_task, current_progress, advance_progress=True)
        elif async_task.performance_selection == Performance.LIGHTNING:
            set_lightning_defaults(async_task, current_progress, advance_progress=True)
        elif async_task.performance_selection == Performance.HYPER_SD:
            set_hyper_sd_defaults(async_task, current_progress, advance_progress=True)

        if async_task.translate_prompts:
            # only initialize when needed, requires an internet connection
            from modules.translator import translate2en
            async_task.prompt = translate2en(async_task.prompt, 'prompt')
            async_task.negative_prompt = translate2en(async_task.negative_prompt, 'negative prompt')
            if active_boxes(async_task.composition):
                for box in async_task.composition['boxes']:
                    if box['prompt']:
                        box['prompt'] = translate2en(box['prompt'], 'box prompt')

        apply_patch_settings(async_task)

        print(f'[Parameters] Adaptive CFG = {async_task.adaptive_cfg}')
        print(f'[Parameters] Guidance = {async_task.guidance_mode}')
        if async_task.guidance_mode == GUIDANCE_PAG:
            print(f'[Parameters] PAG Scale = {async_task.pag_scale}')
        print(f'[Parameters] DeepCache = {async_task.deep_cache_profile}')
        print(f'[Parameters] ToMeSD = {async_task.tomesd_profile}')
        print(f'[Parameters] CLIP Skip = {async_task.clip_skip}')
        print(f'[Parameters] Sharpness = {async_task.sharpness}')
        print(f'[Parameters] ControlNet Softness = {async_task.controlnet_softness}')
        print(f'[Parameters] ADM Scale = '
              f'{async_task.adm_scaler_positive} : '
              f'{async_task.adm_scaler_negative} : '
              f'{async_task.adm_scaler_end}')
        print(f'[Parameters] Seed = {async_task.seed}')

        print(f'[Parameters] CFG = {async_task.cfg_scale}')

        initial_latent = None
        denoising_strength = 1.0
        tiled = False

        width, height = async_task.aspect_ratios_selection.replace('×', ' ').split(' ')[:2]
        width, height = int(width), int(height)

        skip_prompt_processing = False

        inpaint_worker.current_task = None
        inpaint_parameterized = async_task.inpaint_engine != 'None'
        inpaint_image = None
        inpaint_mask = None
        inpaint_head_model_path = None

        use_synthetic_refiner = False

        controlnet_canny_path = None
        controlnet_cpds_path = None
        clip_vision_path, ip_negative_path, ip_adapter_path, ip_adapter_face_path = None, None, None, None

        goals = []
        tasks = []
        current_progress = 1

        if async_task.input_image_checkbox and api_mode:
            print('[External API] Input Image controls are ignored for API text-to-image generation.')
        elif async_task.input_image_checkbox:
            base_model_additional_loras, clip_vision_path, controlnet_canny_path, controlnet_cpds_path, inpaint_head_model_path, inpaint_image, inpaint_mask, ip_adapter_face_path, ip_adapter_path, ip_negative_path, skip_prompt_processing, use_synthetic_refiner = apply_image_input(
                async_task, base_model_additional_loras, clip_vision_path, controlnet_canny_path, controlnet_cpds_path,
                goals, inpaint_head_model_path, inpaint_image, inpaint_mask, inpaint_parameterized, ip_adapter_face_path,
                ip_adapter_path, ip_negative_path, skip_prompt_processing, use_synthetic_refiner)

        validate_composition_mode(async_task.composition, api_mode=api_mode, goals=goals)

        # Load or unload CNs
        progressbar(async_task, current_progress, 'Loading control models ...')
        pipeline.refresh_controlnets([controlnet_canny_path, controlnet_cpds_path])
        ip_adapter.load_ip_adapter(clip_vision_path, ip_negative_path, ip_adapter_path)
        ip_adapter.load_ip_adapter(clip_vision_path, ip_negative_path, ip_adapter_face_path)

        async_task.steps, switch, width, height = apply_overrides(async_task, async_task.steps, height, width)
        performance_metrics.update_workload(
            resolution=f'{width}x{height}',
            steps=async_task.steps,
            switch=switch,
            refiner=async_task.refiner_model_name,
            sampler=async_task.sampler_name,
            scheduler=async_task.scheduler_name,
        )

        print(f'[Parameters] Sampler = {async_task.sampler_name} - {async_task.scheduler_name}')
        print(f'[Parameters] Steps = {async_task.steps} - {switch}')

        if api_mode:
            api_model = external_api.resolve_model(
                async_task.api_provider, async_task.api_model)
            async_task.api_model = api_model.key
            performance_metrics.update_workload(api_model=api_model.key)
            if async_task.should_enhance and async_task.refiner_model_name == 'None':
                message = (
                    'Enhance skipped because no local SDXL refiner is selected. '
                    'The API image will still be generated and saved.')
                print(f'[External API] {message}')
                progressbar(async_task, current_progress, message)
                async_task.enhance_checkbox = False
                async_task.should_enhance = False
                async_task.enhance_uov_method = flags.disabled.casefold()
                async_task.enhance_ctrls = []

            api_key = external_api.resolve_api_key(async_task.api_provider, entered_api_key)
            entered_api_key = ''

            if async_task.refiner_model_name == 'None':
                tasks, _, _ = prepare_prompt_tasks(
                    async_task, async_task.prompt, async_task.negative_prompt,
                    async_task.image_number, async_task.disable_seed_increment, use_style)
                performance_metrics.record_prompts(tasks)
                generate_direct_api_images(async_task, tasks, api_key, width, height)
                async_task.processing = False
                return

            api_local_model_name = async_task.refiner_model_name
            denoising_strength = async_task.api_refine_strength

        progressbar(async_task, current_progress, 'Initializing ...')

        loras = async_task.loras
        if not skip_prompt_processing:
            try:
                tasks, use_expansion, loras, current_progress = process_prompt(
                    async_task, async_task.prompt, async_task.negative_prompt,
                    base_model_additional_loras, async_task.image_number,
                    async_task.disable_seed_increment, use_expansion, use_style,
                    use_synthetic_refiner, current_progress, advance_progress=True,
                    base_model_name=api_local_model_name,
                    refiner_model_name='None' if api_mode else None)
            except Exception as exc:
                if api_mode:
                    traceback.print_exc()
                    raise external_api.ExternalAPIError(
                        'Could not prepare local API refinement. Select a full SDXL '
                        'checkpoint and compatible LoRAs; SDXL Refiner-only and SD 1.5 '
                        'models are not supported here.') from exc
                raise
            performance_metrics.record_prompts(tasks)
            performance_metrics.update_workload(
                loras=[[str(name), float(weight)] for name, weight in loras],
            )

        if len(goals) > 0:
            current_progress += 1
            progressbar(async_task, current_progress, 'Image processing ...')

        should_enhance = async_task.enhance_checkbox and (async_task.enhance_uov_method != flags.disabled.casefold() or len(async_task.enhance_ctrls) > 0)

        if 'vary' in goals:
            async_task.uov_input_image, denoising_strength, initial_latent, width, height, current_progress = apply_vary(
                async_task, async_task.uov_method, denoising_strength, async_task.uov_input_image, async_task.steps, switch,
                current_progress)

        if 'upscale' in goals:
            direct_return, async_task.uov_input_image, denoising_strength, initial_latent, tiled, width, height, current_progress = apply_upscale(
                async_task, async_task.uov_input_image, async_task.uov_method, async_task.steps, switch, current_progress,
                advance_progress=True)
            if direct_return:
                d = [('Upscale (Fast)', 'upscale_fast', '2x')]
                if modules.config.default_black_out_nsfw or async_task.black_out_nsfw:
                    progressbar(async_task, 100, 'Checking for NSFW content ...')
                    async_task.uov_input_image = default_censor(async_task.uov_input_image)
                progressbar(async_task, 100, 'Saving image to system ...')
                uov_input_image_path = log(async_task.uov_input_image, d, output_format=async_task.output_format)
                yield_result(async_task, uov_input_image_path, 100, async_task.black_out_nsfw, False,
                             do_not_show_finished_images=True)
                return

        if 'inpaint' in goals:
            try:
                denoising_strength, initial_latent, width, height, current_progress = apply_inpaint(async_task,
                                                                                                    initial_latent,
                                                                                                    inpaint_head_model_path,
                                                                                                    inpaint_image,
                                                                                                    inpaint_mask,
                                                                                                    inpaint_parameterized,
                                                                                                    async_task.inpaint_strength,
                                                                                                    async_task.inpaint_respective_field,
                                                                                                    async_task.steps,
                                                                                                    switch,
                                                                                                    async_task.inpaint_disable_initial_latent,
                                                                                                    current_progress,
                                                                                                    advance_progress=True)
            except EarlyReturnException:
                return

        if 'cn' in goals:
            apply_control_nets(async_task, height, ip_adapter_face_path, ip_adapter_path, width, current_progress)
            if async_task.debugging_cn_preprocessor:
                return

        if async_task.freeu_enabled:
            apply_freeu(async_task)
        apply_tomesd(async_task)

        # async_task.steps can have value of uov steps here when upscale has been applied
        steps, _, _, _ = apply_overrides(async_task, async_task.steps, height, width)

        images_to_enhance = []
        enhance_sources = []
        if 'enhance' in goals:
            async_task.image_number = 1
            images_to_enhance += [async_task.enhance_input_image]
            height, width, _ = async_task.enhance_input_image.shape
            # input image already provided, processing is skipped
            steps = 0
            yield_result(async_task, async_task.enhance_input_image, current_progress, async_task.black_out_nsfw, False,
                         async_task.disable_intermediate_results)

        all_steps = get_sampling_step_count(steps, initial_latent) * async_task.image_number

        if async_task.enhance_checkbox and async_task.enhance_uov_method != flags.disabled.casefold():
            enhance_upscale_steps = async_task.performance_selection.steps()
            enhance_upscale_step_multiplier = 1
            if 'upscale' in async_task.enhance_uov_method:
                if 'fast' in async_task.enhance_uov_method:
                    enhance_upscale_steps = 0
                else:
                    enhance_upscale_steps = async_task.performance_selection.steps_uov()
                    if is_tiled_detail_upscale(async_task.enhance_uov_method):
                        enhance_upscale_step_multiplier = estimate_tiled_detail_tile_count(
                            height, width, get_upscale_factor(async_task.enhance_uov_method))
            enhance_upscale_steps, _, _, _ = apply_overrides(async_task, enhance_upscale_steps, height, width)
            enhance_upscale_steps_total = async_task.image_number * enhance_upscale_steps * enhance_upscale_step_multiplier
            all_steps += enhance_upscale_steps_total

        if async_task.enhance_checkbox and len(async_task.enhance_ctrls) != 0:
            enhance_steps, _, _, _ = apply_overrides(async_task, async_task.original_steps, height, width)
            all_steps += async_task.image_number * len(async_task.enhance_ctrls) * enhance_steps

        all_steps = max(all_steps, 1)

        print(f'[Parameters] Denoising Strength = {denoising_strength}')

        if isinstance(initial_latent, dict) and 'samples' in initial_latent:
            log_shape = initial_latent['samples'].shape
        else:
            log_shape = f'Image Space {(height, width)}'

        print(f'[Parameters] Initial Latent shape: {log_shape}')

        preparation_time = time.perf_counter() - preparation_start_time
        performance_metrics.record_stage('preparation', preparation_time)
        print(f'Preparation time: {preparation_time:.2f} seconds')

        final_scheduler_name = patch_samplers(async_task)
        performance_metrics.update_workload(
            sampler=async_task.sampler_name,
            scheduler=final_scheduler_name,
        )
        print(f'Using {final_scheduler_name} scheduler.')

        async_task.yields.append(['preview', (current_progress, 'Moving model to GPU ...', None)])

        processing_start_time = time.perf_counter()

        preparation_steps = current_progress
        total_count = async_task.image_number

        def callback(step, x0, x, total_steps, y):
            if step == 0:
                async_task.callback_steps = 0
            async_task.callback_steps += (100 - preparation_steps) / float(all_steps)
            async_task.yields.append(['preview', (
                int(current_progress + async_task.callback_steps),
                f'Sampling step {step + 1}/{total_steps}, image {current_task_id + 1}/{total_count} ...', y)])

        show_intermediate_results = len(tasks) > 1 or async_task.should_enhance
        persist_image = not async_task.should_enhance or not async_task.save_final_enhanced_image_only

        for current_task_id, task in enumerate(tasks):
            progressbar(async_task, current_progress, f'Preparing task {current_task_id + 1}/{async_task.image_number} ...')
            execution_start_time = time.perf_counter()

            try:
                task_initial_latent = initial_latent
                task_width = width
                task_height = height
                if api_mode:
                    source_image = generate_external_source_image(
                        async_task, task, api_key, width, height,
                        current_task_id, current_progress)
                    if source_image is None:
                        continue
                    source_image = HWC3(source_image)
                    source_height, source_width = source_image.shape[:2]
                    aligned_width = max(64, int(round(source_width / 8.0)) * 8)
                    aligned_height = max(64, int(round(source_height / 8.0)) * 8)
                    if (aligned_width, aligned_height) != (source_width, source_height):
                        source_image = resize_image(
                            source_image, aligned_width, aligned_height, resize_mode=0)
                    progressbar(
                        async_task, current_progress,
                        f'Encoding API image {current_task_id + 1}/{async_task.image_number} ...')
                    task_initial_latent = core.encode_vae(
                        vae=pipeline.final_vae,
                        pixels=core.numpy_to_pytorch(source_image))
                    task_height, task_width = source_image.shape[:2]

                if active_boxes(async_task.composition):
                    composition = parse_composition(async_task.composition)
                    box_rng = random.Random(task['task_seed'])
                    for box in composition['boxes']:
                        box['prompt'] = apply_arrays(apply_wildcards(
                            box['prompt'], box_rng, current_task_id, async_task.read_wildcards_in_order), current_task_id)
                    progressbar(async_task, current_progress, 'Encoding composition boxes ...')
                    print(f'[Composition] {COMPOSITION_METHOD}: {len(active_boxes(composition))} active boxes, '
                          f'{task_width} x {task_height}')
                    task['c'] = compose_conditioning(
                        task['c'], composition, task_width, task_height, pipeline.clip_encode,
                        task['positive'], task['positive_top_k'])
                    performance_metrics.record_composition(composition)
                    async_task.composition_metadata = serialize_composition(composition)

                imgs, img_paths, current_progress = process_task(all_steps, async_task, callback, controlnet_canny_path,
                                                                 controlnet_cpds_path, current_task_id,
                                                                 denoising_strength, final_scheduler_name, goals,
                                                                 task_initial_latent, async_task.steps, switch, task['c'],
                                                                 task['uc'], task, loras, tiled, use_expansion, task_width,
                                                                 task_height, current_progress, preparation_steps,
                                                                 async_task.image_number, show_intermediate_results,
                                                                 persist_image)

                current_progress = int(preparation_steps + (100 - preparation_steps) / float(all_steps) *
                                       get_sampling_step_count(async_task.steps, task_initial_latent) *
                                       (current_task_id + 1))
                if async_task.should_enhance:
                    images_to_enhance.extend(imgs)
                    # Pair successful images with their source even after Skip. The finally
                    # block releases conditioning before Enhance starts.
                    enhance_sources.extend([(task, async_task.composition_metadata)] * len(imgs))
                del imgs

            except ldm_patched.modules.model_management.InterruptProcessingException:
                async_task.interrupted = True
                if async_task.last_stop == 'skip':
                    print('User skipped')
                    async_task.last_stop = False
                    continue
                else:
                    print('User stopped')
                    break
            finally:
                # Skip/Stop bypass the normal end of this iteration. Release
                # conditioning and its box device caches on every exit path.
                task.pop('c', None)
                task.pop('uc', None)

            execution_time = time.perf_counter() - execution_start_time
            performance_metrics.record_stage('generation_and_save', execution_time)
            print(f'Generating and saving time: {execution_time:.2f} seconds')

        if not async_task.should_enhance:
            print(f'[Enhance] Skipping, preconditions aren\'t met')
            stop_processing(async_task, processing_start_time)
            return

        progressbar(async_task, current_progress, 'Processing enhance ...')

        active_enhance_tabs = len(async_task.enhance_ctrls)
        should_process_enhance_uov = async_task.enhance_uov_method != flags.disabled.casefold()
        enhance_uov_before = False
        enhance_uov_after = False
        if should_process_enhance_uov:
            active_enhance_tabs += 1
            enhance_uov_before = async_task.enhance_uov_processing_order == flags.enhancement_uov_before
            enhance_uov_after = async_task.enhance_uov_processing_order == flags.enhancement_uov_after
        total_count = len(images_to_enhance) * active_enhance_tabs
        async_task.images_to_enhance_count = len(images_to_enhance)

        base_progress = current_progress
        current_task_id = -1
        done_steps_upscaling = 0
        done_steps_inpainting = 0
        enhance_steps, switch, _, _ = apply_overrides(async_task, async_task.original_steps, height, width)
        exception_result = None
        for index, img in enumerate(images_to_enhance):
            if async_task.last_stop == 'stop':
                break
            if index:
                persist_last_enhancement(async_task, index - 1)
            if api_mode:
                height, width = img.shape[:2]
            async_task.enhance_image_index = index
            # A standalone Enhance upload has no generated source.
            source_task, async_task.composition_metadata = enhance_sources[index] if enhance_sources else (None, None)
            async_task.enhance_stats[index] = 0
            enhancement_image_start_time = time.perf_counter()

            last_enhance_prompt = async_task.prompt
            last_enhance_negative_prompt = async_task.negative_prompt

            if enhance_uov_before:
                current_task_id += 1
                results_before = len(async_task.results)
                persist_image = not async_task.save_final_enhanced_image_only or not async_task.enhance_ctrls
                current_task_id, done_steps_inpainting, done_steps_upscaling, img, exception_result = enhance_upscale(
                    all_steps, async_task, base_progress, callback, controlnet_canny_path, controlnet_cpds_path,
                    current_task_id, denoising_strength, done_steps_inpainting, done_steps_upscaling, enhance_steps,
                    async_task.prompt, async_task.negative_prompt, final_scheduler_name, height, img, preparation_steps,
                    tiled, total_count, use_expansion, use_style, use_synthetic_refiner, width, persist_image, source_task=source_task)
                async_task.enhance_stats[index] += len(async_task.results) - results_before

                if exception_result == 'continue':
                    continue
                elif exception_result == 'break':
                    break

            # inpaint for all other tabs
            for enhance_mask_dino_prompt_text, enhance_prompt, enhance_negative_prompt, enhance_mask_model, enhance_mask_cloth_category, enhance_mask_sam_model, enhance_mask_text_threshold, enhance_mask_box_threshold, enhance_mask_sam_max_detections, enhance_inpaint_disable_initial_latent, enhance_inpaint_engine, enhance_inpaint_strength, enhance_inpaint_respective_field, enhance_inpaint_erode_or_dilate, enhance_mask_invert, enhance_separate_objects in async_task.enhance_ctrls:
                current_task_id += 1
                current_progress = int(base_progress + (100 - preparation_steps) / float(all_steps) * (done_steps_upscaling + done_steps_inpainting))
                progressbar(async_task, current_progress, f'Preparing enhancement {current_task_id + 1}/{total_count} ...')
                enhancement_task_start_time = time.perf_counter()
                is_last_enhance_for_image = (current_task_id + 1) % active_enhance_tabs == 0 and not enhance_uov_after
                persist_image = not async_task.save_final_enhanced_image_only or is_last_enhance_for_image

                extras = {}
                if enhance_mask_model in ['sam', 'sam3']:
                    print(f'[Enhance] Searching for "{enhance_mask_dino_prompt_text}"')
                elif enhance_mask_model == 'u2net_cloth_seg':
                    extras['cloth_category'] = enhance_mask_cloth_category

                request_instances = (enhance_separate_objects and enhance_mask_model in ['sam', 'sam3']
                                     and not enhance_mask_invert and not async_task.debugging_dino)
                if async_task.last_stop == 'stop':
                    exception_result = 'break'
                    break
                mask_result = generate_mask_from_image(
                    img, mask_model=enhance_mask_model, extras=extras, sam_options=SAMOptions(
                        dino_prompt=enhance_mask_dino_prompt_text,
                        dino_box_threshold=enhance_mask_box_threshold,
                        dino_text_threshold=enhance_mask_text_threshold,
                        dino_erode_or_dilate=async_task.dino_erode_or_dilate,
                        dino_debug=async_task.debugging_dino,
                        max_detections=enhance_mask_sam_max_detections,
                        model_type=enhance_mask_sam_model,
                    ), return_instances=request_instances)
                mask, dino_detection_count, sam_detection_count, sam_detection_on_mask_count = mask_result[:4]
                instance_masks = mask_result[4] if len(mask_result) > 4 else []
                separate_objects = (enhance_separate_objects and bool(instance_masks)
                                    and not enhance_mask_invert and not async_task.debugging_dino)
                object_masks = prepare_enhance_masks(
                    mask, instance_masks, separate_objects, invert=enhance_mask_invert,
                    transform=lambda value: erode_or_dilate(value, enhance_inpaint_erode_or_dilate))

                if async_task.debugging_enhance_masks_checkbox:
                    for object_mask in object_masks:
                        yield_result(async_task, object_mask, current_progress, async_task.black_out_nsfw, False,
                                     async_task.disable_intermediate_results)
                        async_task.enhance_stats[index] += 1

                print(f'[Enhance] {dino_detection_count} boxes detected')
                print(f'[Enhance] {sam_detection_count} segments detected in boxes')
                print(f'[Enhance] {sam_detection_on_mask_count} segments applied to mask')

                if enhance_mask_model in ['sam', 'sam3'] and (dino_detection_count == 0 or not async_task.debugging_dino and sam_detection_on_mask_count == 0):
                    print(f'[Enhance] No "{enhance_mask_dino_prompt_text}" detected, skipping')
                    done_steps_inpainting += enhance_steps
                    continue

                if not object_masks:
                    print('[Enhance] Mask is empty after processing, skipping')
                    done_steps_inpainting += enhance_steps
                    continue

                goals_enhance = ['inpaint']
                deferred_output = {}
                tab_start_progress = current_progress
                tab_progress_span = (100 - preparation_steps) * enhance_steps / float(all_steps)

                try:
                    for object_index, object_mask in enumerate(object_masks):
                        if async_task.last_stop is not False:
                            raise ldm_patched.modules.model_management.InterruptProcessingException()
                        current_progress = tab_start_progress + tab_progress_span * object_index / len(object_masks)
                        progressbar(async_task, int(current_progress),
                                    f'Enhancing object {object_index + 1}/{len(object_masks)} ...')

                        def object_callback(step, x0, x, total_steps, preview):
                            fraction = (object_index + (step + 1) / max(1, total_steps)) / len(object_masks)
                            progress = min(100, int(tab_start_progress + tab_progress_span * fraction))
                            async_task.yields.append(['preview', (
                                progress, f'Object {object_index + 1}/{len(object_masks)}, '
                                          f'sampling step {step + 1}/{total_steps} ...', preview)])

                        respective_field = object_context_field(object_mask, enhance_inpaint_respective_field) \
                            if separate_objects else enhance_inpaint_respective_field
                        current_progress, img, enhance_prompt_processed, enhance_negative_prompt_processed = process_enhance(
                            all_steps * len(object_masks), async_task, object_callback,
                            controlnet_canny_path, controlnet_cpds_path,
                            current_progress, current_task_id, denoising_strength, enhance_inpaint_disable_initial_latent,
                            enhance_inpaint_engine, respective_field, enhance_inpaint_strength,
                            enhance_prompt, enhance_negative_prompt, final_scheduler_name, goals_enhance, height, img, object_mask,
                            preparation_steps, enhance_steps, switch, tiled, total_count, use_expansion, use_style,
                            use_synthetic_refiner, width, persist_image=persist_image, deferred_output=deferred_output,
                            source_task=source_task)
                        deferred_output['task']['enhance_separate_objects'] = bool(separate_objects)
                        deferred_output['task']['enhance_object_count'] = object_index + 1

                    if (should_process_enhance_uov and async_task.enhance_uov_processing_order == flags.enhancement_uov_after
                            and async_task.enhance_uov_prompt_type == flags.enhancement_uov_prompt_type_last_filled):
                        if enhance_prompt_processed != '':
                            last_enhance_prompt = enhance_prompt_processed
                        if enhance_negative_prompt_processed != '':
                            last_enhance_negative_prompt = enhance_negative_prompt_processed

                except ldm_patched.modules.model_management.InterruptProcessingException:
                    async_task.interrupted = True
                    if async_task.last_stop == 'skip':
                        print('User skipped')
                        async_task.last_stop = False
                        continue
                    else:
                        print('User stopped')
                        exception_result = 'break'
                        break
                finally:
                    if deferred_output:
                        progressbar(async_task, int(current_progress),
                                    f'Saving enhancement {current_task_id + 1}/{total_count} ...')
                        img_paths = save_and_log(async_task, **deferred_output, persist_image=persist_image)
                        yield_result(async_task, img_paths, int(current_progress), async_task.black_out_nsfw, False,
                                     do_not_show_finished_images=async_task.disable_intermediate_results)
                        async_task.enhance_stats[index] += 1
                    done_steps_inpainting += enhance_steps

                enhancement_task_time = time.perf_counter() - enhancement_task_start_time
                performance_metrics.record_stage('enhancement', enhancement_task_time)
                print(f'Enhancement time: {enhancement_task_time:.2f} seconds')

            if exception_result == 'break' or async_task.last_stop == 'stop':
                break

            if enhance_uov_after:
                current_task_id += 1
                results_before = len(async_task.results)
                # last step in enhance, always save
                persist_image = True
                current_task_id, done_steps_inpainting, done_steps_upscaling, img, exception_result = enhance_upscale(
                    all_steps, async_task, base_progress, callback, controlnet_canny_path, controlnet_cpds_path,
                    current_task_id, denoising_strength, done_steps_inpainting, done_steps_upscaling, enhance_steps,
                    last_enhance_prompt, last_enhance_negative_prompt, final_scheduler_name, height, img,
                    preparation_steps, tiled, total_count, use_expansion, use_style, use_synthetic_refiner,
                    width, persist_image, source_task=source_task)
                async_task.enhance_stats[index] += len(async_task.results) - results_before
                
                if exception_result == 'continue':
                    continue
                elif exception_result == 'break':
                    break

            enhancement_image_time = time.perf_counter() - enhancement_image_start_time
            performance_metrics.record_stage('enhancement_images', enhancement_image_time)
            print(f'Enhancement image time: {enhancement_image_time:.2f} seconds')

        stop_processing(async_task, processing_start_time)
        return

    while True:
        task = queue.take()
        status = 'complete'
        performance_metrics.begin_generation(task)
        try:
            try:
                handler(task)
            finally:
                persist_last_enhancement(task)
            if task.generate_image_grid:
                build_image_wall(task)
        except EarlyReturnException:
            pass  # An inpaint debug preview can also finish an Enhance job.
        except CompositionError as exc:
            status = 'error'
            print(f'[Composition] {exc}')
            task.yields.append(['error', str(exc)])
        except ldm_patched.modules.model_management.InterruptProcessingException:
            status = 'cancelled'
        except external_api.ExternalAPICancelled as exc:
            status = 'cancelled'
            print(f'[External API] {exc}')
        except external_api.ExternalAPIError as exc:
            status = 'error'
            print(f'[External API] {exc}')
            task.yields.append(['error', f'API error: {exc}'])
        except Exception:
            status = 'error'
            traceback.print_exc()
            task.yields.append(['error', 'Generation failed. See the Fooocus console for details.'])
        finally:
            if status == 'complete' and (task.interrupted or task.last_stop):
                status = 'cancelled'
            queue.finish(task)
            performance_metrics.finish_generation(status)
            if pid in modules.patch.patch_settings:
                del modules.patch.patch_settings[pid]
        if status == 'complete' and pipeline.final_clip is not None:
            try:
                pipeline.prepare_text_encoder(async_call=True)
            except Exception:
                traceback.print_exc()
        del task  # Release the previous job's images before blocking on the next one.


async_tasks = WorkerQueue(worker)
async_tasks.start()
