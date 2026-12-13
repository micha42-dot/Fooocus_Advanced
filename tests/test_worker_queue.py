import ast
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from modules.worker_queue import WorkerQueue


ROOT = Path(__file__).resolve().parents[1]


def load_function(path, name, **scope):
    tree = ast.parse((ROOT / path).read_bytes())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), scope)
    return scope[name]


class Task:
    def __init__(self):
        self.args = [True]
        self.yields = []
        self.results = []
        self.processing = False
        self.last_stop = False


class TestWorkerQueue(unittest.TestCase):
    def test_ui_finishes_after_startup_failure_and_retries_only_on_new_request(self):
        attempts = []

        def worker(queue):
            attempts.append(1)
            if len(attempts) == 1:
                raise FileNotFoundError('missing checkpoint')
            job = queue.take()
            job.results.append('success')
            queue.finish(job)

        queue = WorkerQueue(worker)
        ui = SimpleNamespace(Warning=Mock(), update=lambda **kwargs: kwargs)
        deadline = time.monotonic() + 5

        def sleep(seconds):
            self.assertLess(time.monotonic(), deadline, 'UI stuck waiting for worker')
            time.sleep(seconds)

        generate = load_function(
            'webui.py', 'generate_clicked', worker=SimpleNamespace(AsyncTask=Task, async_tasks=queue),
            modules=SimpleNamespace(html=Mock()), gr=ui,
            time=SimpleNamespace(sleep=sleep, perf_counter=time.perf_counter),
            args_manager=SimpleNamespace(args=SimpleNamespace(
                disable_enhance_output_sorting=True, disable_image_log=False)))
        with patch('threading.excepthook') as hook:
            self.assertEqual(list(generate(Task()))[-1][-1]['value'], [])
            ui.Warning.assert_called_once()
            self.assertIn('could not start', ui.Warning.call_args.args[0])
            self.assertEqual(queue.state, 'failed')
            self.assertEqual(len(attempts), 1)
            self.assertEqual(list(generate(Task()))[-1][-1]['value'], ['success'])
            self.assertEqual(len(attempts), 2)
            hook.assert_called_once()

    def test_pending_stop_and_worker_exit_finish_each_task_once(self):
        release = threading.Event()
        started = threading.Event()

        def worker(queue):
            active = queue.take()
            active.processing = True
            active.results.append('partial')
            started.set()
            release.wait(5)
            # Simulate an unexpected exit outside the task exception handler.

        queue = WorkerQueue(worker)
        active, queued, stopped = Task(), Task(), Task()
        queue.submit(active)
        self.assertTrue(started.wait(5))
        queue.submit(queued)
        queue.submit(stopped)
        queue.cancel_pending(stopped)
        self.assertEqual(stopped.yields, [['finish', []]])
        release.set()
        deadline = time.monotonic() + 5
        while not queued.yields or queued.yields[-1][0] != 'finish':
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.01)
        for task in (active, queued):
            self.assertFalse(task.processing)
            self.assertEqual([flag for flag, _ in task.yields], ['error', 'finish'])
        self.assertEqual(active.yields[-1][1], ['partial'])
        self.assertEqual(stopped.yields, [['finish', []]])

    def test_grid_reads_unicode_paths_as_rgb_and_skips_unreadable_files(self):
        grid = load_function('modules/async_worker.py', 'build_image_wall',
                             np=np, os=os, math=math, Image=Image)
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / 'Grüner Baum' / '東京'
            directory.mkdir(parents=True)
            first, second = directory / 'red.png', directory / 'blue.png'
            Image.new('RGBA', (4, 3), 'red').save(first)
            Image.new('RGB', (4, 3), 'blue').save(second)
            task = Task()
            task.results = [str(first), str(second)]
            grid(task)
            self.assertEqual(task.results[-1].shape, (3, 8, 3))
            self.assertEqual(task.results[-1][0, 0].tolist(), [255, 0, 0])
            self.assertEqual(task.results[-1][0, -1].tolist(), [0, 0, 255])
            second.write_bytes(b'broken')
            task.results = task.results[:2]
            grid(task)
            self.assertEqual(task.results, [str(first), str(second)])
