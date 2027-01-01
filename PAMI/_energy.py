"""Energy consumed by a mining run.

Every miner reports, after ``mine()``, the energy of that run in joules through ``getEnergyConsumed()`` and how the
value was obtained through ``getEnergyMethod()``:

``'measured'``
    The counters of the Running Average Power Limit (RAPL) interface of Intel and AMD processors were read before
    and after the run, from ``/sys/class/powercap/intel-rapl:*``. The value is the energy of all processor packages
    and, where the processor reports it, of the DRAM. It is a measurement of the whole machine during the run, so
    other programs running at the same time are included. Linux offers these counters on physical machines; since
    Linux 5.10 they are readable by root only, unless an administrator runs, for example,
    ``sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj /sys/class/powercap/intel-rapl:*:*/energy_uj``.

``'estimated'``
    Where the counters cannot be read (virtual machines, macOS, Windows, no permission), the energy is estimated as
    the processor time of the mining process and of all its worker processes (user plus system time, in
    seconds; for Spark this includes the executors in local mode, but not executors on other machines) multiplied by the power of one
    processor core in watts. The power of a core is taken from :func:`setPowerPerCore`, or from the environment
    variable ``PAMI_WATTS_PER_CORE``, and is otherwise 10 W, a typical value for a server or desktop core under
    load. The estimate covers the processor only and is comparable between algorithms run on the same machine.

Examples
--------
>>> from PAMI.frequentPattern.basic import FPGrowth as alg
>>> miner = alg.FPGrowth('T10I4D100K.txt', 500)        # doctest: +SKIP
>>> miner.mine()                                        # doctest: +SKIP
>>> miner.getEnergyConsumed(), miner.getEnergyMethod()  # doctest: +SKIP
(41.7, 'estimated')
"""

import glob as _glob
import os as _os
import time as _time

__all__ = ['setPowerPerCore', 'getPowerPerCore']

DEFAULT_WATTS_PER_CORE = 10.0
_POWERCAP = '/sys/class/powercap'


class _Settings:
    """The process-wide settings of the energy measurement, kept in one object instead of module globals.

    ``wattsPerCore`` is the power per core set with :func:`setPowerPerCore` (None: the environment variable or the
    default) and ``domains`` the readable RAPL domains, found once per process (None: not yet looked up).
    """

    def __init__(self):
        self.wattsPerCore = None
        self.domains = None


_settings = _Settings()


def setPowerPerCore(watts):
    """Set the power of one processor core, in watts, used to estimate energy where it cannot be measured.

    :param watts: power of one core under load, a positive number; None restores the default
    :type watts: float or None
    """
    if watts is not None:
        watts = float(watts)
        if not watts > 0:
            raise ValueError('The power per core must be a positive number of watts, for example 10.')
    _settings.wattsPerCore = watts


def getPowerPerCore():
    """Return the power of one processor core, in watts, used for estimates."""
    if _settings.wattsPerCore is not None:
        return _settings.wattsPerCore
    value = _os.environ.get('PAMI_WATTS_PER_CORE')
    if value:
        try:
            watts = float(value)
            if watts > 0:
                return watts
        except ValueError:
            pass
    return DEFAULT_WATTS_PER_CORE


def _raplDomains():
    """The readable RAPL domains as (counter file, wrap-around range): packages and DRAM, not their sub-parts."""
    domains = []
    for zone in sorted(_glob.glob(_os.path.join(_POWERCAP, 'intel-rapl:*'))):
        name = _os.path.basename(zone)
        try:
            with open(_os.path.join(zone, 'name'), encoding='utf-8-sig') as f:
                kind = f.read().strip()
        except OSError:
            continue
        # a top-level zone (intel-rapl:0) is a package; of its sub-zones only dram is not part of the package;
        # psys, the whole platform, contains the packages
        if kind == 'dram' or (name.count(':') == 1 and kind != 'psys'):
            counter = _os.path.join(zone, 'energy_uj')
            try:
                with open(counter, encoding='utf-8-sig') as f:
                    int(f.read())
                with open(_os.path.join(zone, 'max_energy_range_uj'), encoding='utf-8-sig') as f:
                    wrap = int(f.read())
            except (OSError, ValueError):
                continue
            domains.append((counter, wrap))
    return domains


def _readRapl():
    if _settings.domains is None:
        _settings.domains = _raplDomains()          # found once per process
    values = []
    for counter, _ in _settings.domains:
        try:
            with open(counter, encoding='utf-8-sig') as f:
                values.append(int(f.read()))
        except (OSError, ValueError):
            return None
    return values if values else None


def _cpuSeconds():
    """Processor time, in seconds, of this process and of all its descendants (worker processes, the executors of
    Spark in local mode), including the terminated descendants that were waited for."""
    try:
        import psutil
        root = psutil.Process()
        total = 0.0
        for process in [root] + root.children(recursive=True):
            try:
                t = process.cpu_times()
            except psutil.Error:                 # a descendant that ended meanwhile
                continue
            total += t.user + t.system + getattr(t, 'children_user', 0.0) + getattr(t, 'children_system', 0.0)
        return total
    except Exception:                            # psutil unavailable: this process and its waited-for children
        times = _os.times()
        return times.user + times.system + times.children_user + times.children_system


class EnergyMeter:
    """Measure, or estimate, the energy of one mining run; ``start()`` before it and ``stop()`` after it."""

    __slots__ = ('_rapl', '_cpu', '_wall')

    def start(self):
        self._rapl = _readRapl()
        self._cpu = _cpuSeconds()
        self._wall = _time.perf_counter()
        return self

    def stop(self):
        """Return ``(joules, method)``."""
        cpu = _cpuSeconds() - self._cpu
        if self._rapl is not None:
            after = _readRapl()
            if after is not None and len(after) == len(self._rapl):
                microjoules = 0
                for (_, wrap), a, b in zip(_settings.domains, self._rapl, after):
                    microjoules += b - a if b >= a else b + wrap - a     # a counter wraps around at its range
                return microjoules / 1e6, 'measured'
        return cpu * getPowerPerCore(), 'estimated'
