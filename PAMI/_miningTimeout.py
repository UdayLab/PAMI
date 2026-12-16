"""Per-invocation wall-clock limits for PAMI miners."""

import inspect
import math
import os
import signal
import sys
import threading
from functools import wraps
from numbers import Real
from time import monotonic


DEFAULT_TIMEOUT = 45 * 60


class _UseInstanceTimeout:
    def __repr__(self):
        return "instance_timeout"


_USE_INSTANCE = _UseInstanceTimeout()
_state = threading.local()


def _configured_timeout():
    setting = os.environ.get("PAMI_MINING_TIMEOUT")
    if setting is None:
        return DEFAULT_TIMEOUT
    return None if setting.lower() == "none" else _seconds(float(setting))


def _seconds(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("timeout must be a number of seconds or None")
    if not math.isfinite(value) or value <= 0:
        raise ValueError("timeout must be positive and finite, or None to disable")
    return float(value)


class _Expired(BaseException):
    """Unwind through miners that handle ordinary exceptions internally."""


def _call_with_deadline(seconds, method, args, kwargs, token):
    end = monotonic() + seconds

    def expire(*_):
        raise _Expired(token)

    # Leave an application's existing timer alone. SIGALRM is only available
    # to the main thread on POSIX. Elsewhere check the executing Python thread.
    use_alarm = (threading.current_thread() is threading.main_thread()
                 and hasattr(signal, 'setitimer')
                 and signal.getitimer(signal.ITIMER_REAL) == (0, 0))
    if use_alarm:
        handler = signal.signal(signal.SIGALRM, expire)
        try:
            signal.setitimer(signal.ITIMER_REAL, seconds)
            result = method(*args, **kwargs)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, handler)
    else:
        previous = sys.gettrace()

        def trace(frame, event, arg):
            if monotonic() >= end:
                expire()
            local_trace = previous(frame, event, arg) if previous else None
            if local_trace is None:
                return check_line

            def traced_line(frame, event, arg):
                nonlocal local_trace
                if monotonic() >= end:
                    expire()
                if local_trace:
                    local_trace = local_trace(frame, event, arg)
                return traced_line

            return traced_line

        def check_line(frame, event, arg):
            if monotonic() >= end:
                expire()
            return check_line

        sys.settrace(trace)
        try:
            result = method(*args, **kwargs)
        finally:
            sys.settrace(previous)
    if monotonic() >= end:
        expire()
    return result


def _with_timeout_signature(wrapper, original, default):
    signature = inspect.signature(original)
    parameters = list(signature.parameters.values())
    position = next((i for i, p in enumerate(parameters) if p.kind == p.VAR_KEYWORD), len(parameters))
    parameters.insert(position, inspect.Parameter("timeout", inspect.Parameter.KEYWORD_ONLY, default=default))
    wrapper.__signature__ = signature.replace(parameters=parameters)
    return wrapper


def _timed(method):
    @wraps(method)
    def timed(self, *args, timeout=_USE_INSTANCE, **kwargs):
        # Several legacy entry points delegate to mine(). They share one clock,
        # including when the outer call explicitly disables the instance limit.
        active = getattr(_state, 'miner', None)
        if active is self:
            return method(self, *args, **kwargs)
        seconds = _seconds(self.timeout if timeout is _USE_INSTANCE else timeout)
        _state.miner = self
        try:
            if seconds is None:
                return method(self, *args, **kwargs)
            token = object()
            try:
                return _call_with_deadline(seconds, method, (self, *args), kwargs, token)
            except _Expired as error:
                if error.args[0] is not token:
                    raise
                raise TimeoutError(f"{type(self).__name__} exceeded its {seconds:g}-second timeout") from None
        finally:
            _state.miner = active

    return _with_timeout_signature(timed, method, _USE_INSTANCE)


class MiningTimeoutMixin:
    """Accept timeout in seconds at construction or on a mining call."""

    timeout = DEFAULT_TIMEOUT

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        entry_points = [name for name in ('mine', 'Mine', 'startMine', 'run') if name in cls.__dict__]
        if not entry_points:
            return
        original_init = cls.__init__

        @wraps(original_init)
        def init(self, *args, timeout=_USE_INSTANCE, **kwargs):
            seconds = _configured_timeout() if timeout is _USE_INSTANCE else _seconds(timeout)
            original_init(self, *args, **kwargs)
            self.timeout = seconds

        if "timeout" not in inspect.signature(original_init).parameters:
            cls.__init__ = _with_timeout_signature(init, original_init, DEFAULT_TIMEOUT)
        for name in entry_points:
            setattr(cls, name, _timed(cls.__dict__[name]))
