"""Per-invocation wall-clock and process RSS limits for PAMI miners."""

from PAMI._energy import EnergyMeter as _EnergyMeter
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
_MEMORY_INTERVAL = 0.05


class _UseInstanceTimeout:
    def __repr__(self):
        return "instance_setting"


_USE_INSTANCE = _UseInstanceTimeout()
_state = threading.local()


def _configured_timeout():
    setting = os.environ.get("PAMI_MINING_TIMEOUT")
    if setting is None:
        return DEFAULT_TIMEOUT
    return None if setting.lower() == "none" else _seconds(float(setting))


def _positive_limit(value, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        unit = "mebibytes" if name == "memoryLimitMB" else "seconds"
        raise TypeError(f"{name} must be a number of {unit} or None")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, or None to disable")
    return float(value)


def _seconds(value):
    return _positive_limit(value, "timeout")


def _memory_limit(value):
    return _positive_limit(value, "memoryLimitMB")


class _MemoryExceeded(BaseException):
    pass


class _Expired(BaseException):
    """Unwind through miners that handle ordinary exceptions internally."""


def _call_with_limits(seconds, memory, method, args, kwargs, token):
    end = monotonic() + seconds if seconds is not None else math.inf
    next_sample = 0
    if memory is not None:
        import psutil
        process = psutil.Process()
        limit_bytes = memory * 1024**2

    def check(force=False):
        nonlocal next_sample
        now = monotonic()
        if now >= end:
            expire()
        if memory is not None and (force or now >= next_sample):
            next_sample = now + _MEMORY_INTERVAL
            if process.memory_info().rss > limit_bytes:
                raise _MemoryExceeded(token)

    def expire(*_):
        raise _Expired(token)

    check()

    # Leave an application's existing timer alone. SIGALRM is only available
    # to the main thread on POSIX. Elsewhere check the executing Python thread.
    use_alarm = (threading.current_thread() is threading.main_thread()
                 and hasattr(signal, 'setitimer')
                 and signal.getitimer(signal.ITIMER_REAL) == (0, 0))
    if use_alarm:
        def sample(signum, frame):
            check(force=True)

        handler = signal.signal(signal.SIGALRM, expire if memory is None else sample)
        try:
            if memory is None:
                signal.setitimer(signal.ITIMER_REAL, seconds)
            else:
                first = min(_MEMORY_INTERVAL, seconds) if seconds is not None else _MEMORY_INTERVAL
                signal.setitimer(signal.ITIMER_REAL, first, _MEMORY_INTERVAL)
            result = method(*args, **kwargs)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, handler)
    else:
        previous = sys.gettrace()

        def trace(frame, event, arg):
            check()
            local_trace = previous(frame, event, arg) if previous else None
            if local_trace is None:
                return check_line

            def traced_line(frame, event, arg):
                nonlocal local_trace
                check()
                if local_trace:
                    local_trace = local_trace(frame, event, arg)
                return traced_line

            return traced_line

        def check_line(frame, event, arg):
            check()
            return check_line

        sys.settrace(trace)
        try:
            result = method(*args, **kwargs)
        finally:
            sys.settrace(previous)
    check(force=True)
    return result


def _with_limit_signature(wrapper, original, default, memory_default):
    signature = inspect.signature(original)
    parameters = list(signature.parameters.values())
    position = next((i for i, p in enumerate(parameters) if p.kind == p.VAR_KEYWORD), len(parameters))
    parameters.insert(position, inspect.Parameter("timeout", inspect.Parameter.KEYWORD_ONLY, default=default))
    parameters.insert(position + 1, inspect.Parameter("memoryLimitMB", inspect.Parameter.KEYWORD_ONLY, default=memory_default))
    wrapper.__signature__ = signature.replace(parameters=parameters)
    return wrapper


def _timed(method):
    @wraps(method)
    def timed(self, *args, timeout=_USE_INSTANCE, memoryLimitMB=_USE_INSTANCE, **kwargs):
        # Several legacy entry points delegate to mine(). They share one clock,
        # including when the outer call explicitly disables the instance limit.
        active = getattr(_state, 'miner', None)
        if active is self:
            return method(self, *args, **kwargs)
        seconds = _seconds(self.timeout if timeout is _USE_INSTANCE else timeout)
        memory = _memory_limit(self.memoryLimitMB if memoryLimitMB is _USE_INSTANCE else memoryLimitMB)
        _state.miner = self
        meter = _EnergyMeter().start()
        try:
            if seconds is None and memory is None:
                return method(self, *args, **kwargs)
            token = object()
            try:
                return _call_with_limits(seconds, memory, method, (self, *args), kwargs, token)
            except _MemoryExceeded as error:
                if error.args[0] is not token:
                    raise
                raise MemoryError(f"{type(self).__name__} exceeded its {memory:g} MiB RSS limit") from None
            except _Expired as error:
                if error.args[0] is not token:
                    raise
                raise TimeoutError(f"{type(self).__name__} exceeded its {seconds:g}-second timeout") from None
        finally:
            _state.miner = active
            self._energy, self._energyMethod = meter.stop()

    return _with_limit_signature(timed, method, _USE_INSTANCE, _USE_INSTANCE)


class MiningTimeoutMixin:
    """Accept timeout in seconds at construction or on a mining call, and report the energy of the last run."""

    timeout = DEFAULT_TIMEOUT
    memoryLimitMB = None
    _energy = None
    _energyMethod = None

    def getEnergyConsumed(self):
        """Return the energy consumed by the latest mining run, in joules (None before mining).

        The energy is measured with the RAPL counters of the processor where they can be read, and otherwise
        estimated from the processor time of the run; :meth:`getEnergyMethod` says which. See
        :mod:`PAMI._energy` for the details and for how to set the power of a core used by the estimate.

        :return: energy in joules
        :rtype: float or None
        """
        return self._energy

    def getEnergyMethod(self):
        """Return how :meth:`getEnergyConsumed` was obtained: 'measured', 'estimated', or None before mining.

        :rtype: str or None
        """
        return self._energyMethod

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # every constructor, also one inherited from a base class outside the mixin, checks the thresholds it is
        # given (minSup, maxPer, ...): see PAMI._thresholds. Mixins such as CandidatePatternsMixin, which define
        # neither, are skipped, so that they do not hide the constructor of a base class that follows them.
        from PAMI._thresholds import checkingThresholds
        algorithm = '__init__' in cls.__dict__ or any(name in cls.__dict__ for name in ('mine', 'Mine', 'startMine', 'run'))
        if algorithm and cls.__init__ is not object.__init__ and not getattr(cls.__init__, '_checksThresholds', False):
            cls.__init__ = checkingThresholds(cls.__init__)
        entry_points = [name for name in ('mine', 'Mine', 'startMine', 'run') if name in cls.__dict__]
        if not entry_points:
            return
        original_init = cls.__init__

        @wraps(original_init)
        def init(self, *args, timeout=_USE_INSTANCE, memoryLimitMB=None, **kwargs):
            seconds = _configured_timeout() if timeout is _USE_INSTANCE else _seconds(timeout)
            memory = _memory_limit(memoryLimitMB)
            original_init(self, *args, **kwargs)
            self.timeout = seconds
            self.memoryLimitMB = memory

        if "timeout" not in inspect.signature(original_init).parameters:
            cls.__init__ = _with_limit_signature(init, original_init, DEFAULT_TIMEOUT, None)
        for name in entry_points:
            setattr(cls, name, _timed(cls.__dict__[name]))
