"""Optional single-worker isolation for a camera or a single observation.

The parent owns capture, timeouts and confirmation. One worker owns all
models and receives at most one current frame. After an abnormal exit or
hard timeout, no result from the failed worker can enter the new session.
"""

from __future__ import annotations

import math
import multiprocessing as mp
from pathlib import Path
import queue
import threading
import time

import numpy as np

from .observation_deadline import remaining


def _discard(reason, detail="", *, error=False):
    out = dict(
        kind="unknown",
        status="error" if error else "unreadable",
        reason=reason,
        value=None,
        unit=None,
        text=None,
        measurements=[],
        scene_incomplete=True,
        instrument_count=0,
        instruments=[],
        alarm=None,
        acceptance_passed=False,
    )
    if detail:
        out["reader_error"] = detail[:250]
    return out


def _automatic(options):
    import cv2
    import torch
    from .auto_reader import AutoMeterReader

    threads = options.pop("cpu_threads")
    cv2.setNumThreads(threads)
    torch.set_num_threads(threads)
    return AutoMeterReader(**options)


def _worker(pipe, gen, factory, options):
    # Re-import backend libraries here, never inherit a live CUDA context.
    import contextlib

    try:
        reader = factory(options)
        if factory is _automatic:
            import torch

            infer = torch.inference_mode
        else:
            infer = contextlib.nullcontext
        pipe.send(("ready", gen, None))
        while True:
            job = pipe.recv()
            if job is None:
                break
            seq, image, kind, limit, all_instruments = job
            budget = limit - time.monotonic() if limit is not None else None
            if budget is not None and budget <= 0:
                result = _discard("scene_time_budget_exceeded")
            else:
                with infer():
                    result = reader.read_frame(
                        image, kind, time_budget_s=budget, all_instruments=all_instruments
                    )
                if not isinstance(result, dict):
                    raise TypeError("worker returned a non-object")
                if limit is not None and time.monotonic() >= limit:
                    result = _discard("scene_time_budget_exceeded")
            pipe.send(("result", seq, result))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as e:
        try:
            pipe.send(("failure", gen, type(e).__name__ + ": " + str(e)[:200]))
        except (OSError, EOFError):
            pass
    finally:
        pipe.close()


def _roundtrip(conn, message, out):
    # Reading a pipe after poll() is not a timeout: a crashed writer can leave
    # a partial packet. Bound both the image send and the complete reply.
    try:
        if message is not None:
            conn.send(message)
        out.put(conn.recv())
    except (EOFError, OSError, ValueError) as e:
        out.put(("closed", None, type(e).__name__))


class GuardedReader:
    """Run automatic recognition in a private spawned process, serially.

    The deadline for a valid observation and the worker kill timeout are
    independent. No late reading can be published. A healthy worker stays
    loaded after a cooperative timeout, even if initial model loading was slow.
    """

    def __init__(
        self,
        *,
        watchdog_s=30.0,
        startup_s=60.0,
        max_restarts=3,
        cpu_threads=1,
        factory=_automatic,
        **reader_options,
    ):
        for field, x in (("watchdog_s", watchdog_s), ("startup_s", startup_s)):
            if not math.isfinite(x) or x <= 0:
                raise ValueError(field + " must be finite and positive")
        if isinstance(max_restarts, bool) or not isinstance(max_restarts, int) or max_restarts < 0:
            raise ValueError("max_restarts must be a nonnegative integer")
        if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1:
            raise ValueError("cpu_threads must be a positive integer")
        self.options = dict(reader_options, cpu_threads=cpu_threads)
        self.factory = factory
        self.watchdog_s = float(watchdog_s)
        self.startup_s = float(startup_s)
        self.max_restarts = max_restarts
        self._ctx = mp.get_context("spawn")
        self._proc = self._pipe = None
        self._pending = None
        self._closed = False
        self._lock = threading.Lock()
        self._seq = 0
        self.generation = 0
        self.failures = 0

    def _stop(self, graceful=False):
        proc, pipe = self._proc, self._pipe
        self._pipe = self._proc = None
        graceful = graceful and self._pending is None
        self._pending = None
        if proc is None:
            return
        if graceful and proc.is_alive():
            try:
                pipe.send(None)
            except (EOFError, OSError, ValueError):
                pass
            proc.join(0.65)
        if proc.is_alive():
            proc.terminate()
            proc.join(0.8)
        if proc.is_alive():
            proc.kill()
            proc.join(0.8)
        pipe.close()
        if proc.is_alive():
            self._closed = True
            self._proc = proc
            self._pipe = pipe
            raise RuntimeError("The inference worker could not be stopped")
        proc.close()

    def _fail(self, reason, detail="", error=True):
        self._stop()
        self.failures += 1
        return _discard(reason, detail, error=error)

    def _request(self, job):
        output = queue.Queue(maxsize=1)
        tx = threading.Thread(target=_roundtrip, args=(self._pipe, job, output), daemon=True)
        tx.start()
        return output

    def _drain(self):
        # Do not hold up the camera or queue a second picture behind a late
        # result. A single pending reply is dropped when it arrives.
        if self._pending is None:
            return
        out, cap, request = self._pending
        try:
            tag, idx, reply = out.get_nowait()
        except queue.Empty:
            if time.monotonic() >= cap:
                return self._fail("reader_hard_timeout", error=False)
            return _discard("reader_busy")
        self._pending = None
        if tag == "closed":
            return self._fail("reader_worker_exited", str(reply))
        if tag == "failure":
            return self._fail("reader_exception", str(reply))
        if tag != "result" or idx != request or not isinstance(reply, dict):
            return self._fail("reader_protocol_error")
        if reply.get("status") == "error":
            return self._fail(
                "reader_backend_error", str(reply.get("error") or reply.get("reason") or "")
            )

    def _start(self):
        if self._closed:
            raise RuntimeError("This reader has been closed")
        if self._proc is not None:
            if self._proc.is_alive():
                return
            return self._fail("reader_worker_exited")
        if self.failures > self.max_restarts:
            return _discard("reader_restart_limit", error=True)
        parent, child = self._ctx.Pipe()
        self.generation += 1
        proc = self._ctx.Process(
            target=_worker, args=(child, self.generation, self.factory, self.options), name="meter-reader"
        )
        try:
            proc.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self._pipe, self._proc = parent, proc
        try:
            tag, generation, info = self._request(None).get(timeout=self.startup_s)
        except queue.Empty:
            return self._fail("reader_start_timeout")
        if tag != "ready" or generation != self.generation:
            return self._fail("reader_start_failed", str(info))

    def start(self):
        """Start before capture. No initial camera frame is used to load dependencies."""
        with self._lock:
            try:
                err = self._start()
            except BaseException:
                self._stop()
                raise
        if err:
            raise RuntimeError(err["reason"] + " " + err.get("reader_error", ""))
        return self

    def _read(self, image, kind, time_budget_s, all_instruments):
        if self._closed:
            raise RuntimeError("This reader has been closed")
        budget = time_budget_s if time_budget_s is not None else self.options.get("time_budget_s")
        if budget is not None and (not math.isfinite(budget) or budget < 0):
            raise ValueError("time_budget_s must be finite and nonnegative")
        parent_budget = remaining()
        if parent_budget is not None:
            budget = min(parent_budget, budget) if budget else parent_budget
            if budget <= 0:
                return _discard("scene_time_budget_exceeded")
        now = time.monotonic()
        deadline = now + budget if budget else None
        fail = self._drain() or self._start()
        if fail:
            return fail
        now = time.monotonic()
        if deadline is not None and now >= deadline:
            return _discard("scene_time_budget_exceeded")
        cap = now + self.watchdog_s
        job = self._seq, np.ascontiguousarray(image), kind, deadline, all_instruments
        inbox = self._request(job)
        self._pending = (inbox, cap, self._seq)
        limit = cap if deadline is None else min(cap, deadline)
        try:
            tag, idx, reply = inbox.get(timeout=max(0.0, limit - time.monotonic()))
        except queue.Empty:
            if time.monotonic() >= cap:
                return self._fail("reader_hard_timeout", error=False)
            return _discard("scene_time_budget_exceeded")
        self._pending = None
        if tag == "failure":
            return self._fail("reader_exception", str(reply))
        if tag == "closed":
            return self._fail("reader_worker_exited", str(reply))
        if tag != "result" or idx != self._seq or not isinstance(reply, dict):
            return self._fail("reader_protocol_error")
        if time.monotonic() > cap:
            return _discard("reader_hard_timeout")
        if deadline is not None and time.monotonic() >= deadline:
            return _discard("scene_time_budget_exceeded")
        if reply.get("status") == "error":
            return self._fail(
                "reader_backend_error", str(reply.get("error") or reply.get("reason") or "")
            )
        return reply

    def read_frame(self, image, kind="auto", time_budget_s=None, *, all_instruments=None):
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or not image.size
        ):
            raise ValueError("Expected a non-empty uint8 BGR frame")
        with self._lock:
            self._seq += 1
            try:
                result = self._read(image, kind, time_budget_s, all_instruments)
            except BaseException:
                self._stop()
                raise
            return dict(
                result,
                reader_generation=self.generation,
                reader_failures=self.failures,
                reader_request=self._seq,
            )

    def read(self, path, kind="auto"):
        import cv2

        image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Cannot decode meter image")
        return self.read_frame(image, kind)

    def close(self):
        with self._lock:
            self._closed = True
            self._stop(graceful=True)

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()
