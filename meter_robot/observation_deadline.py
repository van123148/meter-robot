"""An observation and all its sub-readers share the shortest active budget."""

from contextvars import ContextVar
import time

_DEADLINE: ContextVar = ContextVar("meter_frame_deadline", default=None)


def enter_deadline(budget_s):
    if budget_s is None or budget_s <= 0:
        return None
    target = time.monotonic() + float(budget_s)
    current = _DEADLINE.get()
    if current is not None:
        target = min(current, target)
    return _DEADLINE.set(target)


def exit_deadline(token):
    if token is not None:
        _DEADLINE.reset(token)


def over_deadline():
    dl = _DEADLINE.get()
    return dl is not None and time.monotonic() >= dl


def remaining():
    dl = _DEADLINE.get()
    return None if dl is None else max(0.0, dl - time.monotonic())
