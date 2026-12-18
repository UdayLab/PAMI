import inspect
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI.frequentPattern.basic.Apriori import Apriori


class SlowMiner(CandidatePatternsMixin):
    def mine(self, busy=True):
        while busy:
            busy = bool(busy)
        return 'finished'

    def startMine(self, busy=True):
        return self.mine(busy)


class DelegatingMiner(CandidatePatternsMixin):
    def mine(self):
        time.sleep(.04)
        return 42

    def startMine(self):
        return self.mine()


def test_delegated_override_and_fresh_clock():
    miner = DelegatingMiner(timeout=.01)
    assert miner.startMine(timeout=None) == 42
    assert miner.startMine(timeout=1) == 42
    with pytest.raises(TimeoutError):
        miner.startMine()
    assert miner.mine(timeout=1) == 42


def test_defaults_and_overrides():
    assert SlowMiner().timeout == 2700
    assert SlowMiner(timeout=None).timeout is None
    miner = SlowMiner(timeout=.03)
    with pytest.raises(TimeoutError):
        miner.startMine()
    assert miner.startMine(False, timeout=None) == 'finished'
    with pytest.raises(TimeoutError):
        SlowMiner(timeout=None).mine(timeout=.03)
    assert miner.timeout == .03


def test_background_timeout_restores_previous_tracer():
    def run():
        tracer = sys.gettrace()
        with pytest.raises(TimeoutError):
            SlowMiner(timeout=.03).mine()
        assert sys.gettrace() is tracer

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(run).result(timeout=5)


@pytest.mark.skipif(not hasattr(signal, 'setitimer'), reason='POSIX interval timer')
def test_existing_alarm_survives_timeout():
    previous = signal.getsignal(signal.SIGALRM)
    timer = signal.setitimer(signal.ITIMER_REAL, 20)
    try:
        with pytest.raises(TimeoutError):
            SlowMiner(timeout=.03).mine()
        assert signal.getsignal(signal.SIGALRM) == previous
        assert 0 < signal.getitimer(signal.ITIMER_REAL)[0] <= 20
    finally:
        signal.setitimer(signal.ITIMER_REAL, *timer)


def test_apriori_api_and_cli(tmp_path):
    data = tmp_path / 'transactions'
    output = tmp_path / 'patterns'
    data.write_text('A\tB\nA\n')
    assert 'timeout' in inspect.signature(Apriori.mine).parameters
    miner = Apriori(str(data), 2, timeout=30)
    miner.mine(False, timeout=None)
    assert list(miner.getPatterns().values()) == [2]
    for value in (0, -1, float('inf'), float('nan')):
        with pytest.raises(ValueError):
            miner.mine(timeout=value)
    base = [sys.executable, '-m', 'PAMI', '--timeout']
    args = ['PAMI.frequentPattern.basic.Apriori', str(data), str(output), '2']
    assert subprocess.run(base + ['0.001'] + args).returncode == 124
    assert not output.exists()
    assert subprocess.run(base + ['none'] + args).returncode == 0
    assert output.read_text().strip()
