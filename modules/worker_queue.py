"""Single generation worker. Only a new submission can retry a failed startup."""

from collections import deque
import threading
import traceback


class WorkerQueue:
    def __init__(self, worker):
        self._worker = worker
        self._condition = threading.Condition()
        self._pending = deque()
        self._active = None
        self.state = 'idle'

    def start(self):
        with self._condition:
            if self.state in ('starting', 'ready'):
                return
            self.state = 'starting'
            try:
                threading.Thread(target=self._run, daemon=True, name='Fooocus worker').start()
            except Exception:
                self._fail()
                traceback.print_exc()

    def _run(self):
        try:
            self._worker(self)
        finally:
            # Also release callers on SystemExit or an unexpected return.
            with self._condition:
                self._fail()

    def _fail(self):
        reason = 'could not start' if self.state == 'starting' else 'stopped unexpectedly'
        self.state = 'failed'
        if self._active is not None:
            self._pending.appendleft(self._active)
            self._active = None
        while self._pending:
            task = self._pending.popleft()
            task.yields.append(['error', f'Generation worker {reason}. Check the Fooocus console and retry.'])
            self._finish(task)

    def submit(self, task):
        with self._condition:
            if task.last_stop == 'stop':
                self._finish(task)
                return
            self._pending.append(task)
            self.start()
            self._condition.notify()

    def cancel_pending(self, task):
        with self._condition:
            if task in self._pending:
                self._pending.remove(task)
                self._finish(task)

    def take(self):
        with self._condition:
            self.state = 'ready'
            self._condition.wait_for(lambda: self._pending)
            self._active = self._pending.popleft()
            return self._active

    @staticmethod
    def _finish(task):
        task.processing = False
        task.yields.append(['finish', task.results])

    def finish(self, task):
        with self._condition:
            self._active = None
            self._finish(task)
