"""Report model preparation once per demo process, including to visitors who arrive mid-load."""
import asyncio
from concurrent.futures import Future
from html import escape
import logging
from threading import Lock, Thread


class ModelWarmup:
    def __init__(self, name):
        self.name = name
        self._lock = Lock()
        self._future = None
        self._message = "Checking model files"
        self._done = self._total = 0
        self._start, self._end = 0, 0

    def start(self, loader):
        with self._lock:
            if self._future is not None and (not self._future.done() or self._future.exception() is None):
                return self._future
            future = self._future = Future()
            self._message = "Checking model files"
            self._done = self._total = 0
            self._start, self._end = 0, 0
            Thread(target=self._load, args=(loader, future), name=f"prepare-{self.name}", daemon=True).start()
            return future

    def _load(self, loader, future):
        try:
            result = loader()
        except Exception as error:
            logging.exception("Could not prepare %s", self.name)
            future.set_exception(error)
        else:
            self.phase("Model ready", 100)
            future.set_result(result)

    def phase(self, message, start, end=None, total=0):
        with self._lock:
            self._message = message
            self._start, self._end = start, start if end is None else end
            self._done, self._total = 0, total

    def advance(self, amount):
        with self._lock:
            self._done += amount

    def status_html(self):
        with self._lock:
            message = self._message
            fraction = min(1, self._done / self._total) if self._total else 0
            percent = int(self._start + (self._end - self._start) * fraction)
        progress = f' value="{percent}"'
        value = f"{percent}%"
        name = escape(self.name)
        return (
            '<div class="warmup-status"><div class="warmup-label">'
            f"<span>Preparing {name}. Please wait…</span><span>{value}</span></div>"
            f'<progress max="100"{progress} aria-label="Preparing {name}"></progress>'
            f"<small>{escape(message)}</small></div>"
        )

    async def watch(self, loader):
        future = self.start(loader)
        last = None
        while not future.done():
            markup = self.status_html()
            if markup != last:
                yield markup, False
                last = markup
            await asyncio.sleep(0.8)
        error = future.exception()
        if error is not None:
            yield (
                '<div class="warmup-status" role="alert">Model preparation failed. '
                f"{escape(str(error))} Select this model again to retry.</div>"
            ), False
        else:
            if last is not None:
                yield self.status_html(), True
                await asyncio.sleep(0.65)
            yield "", True
