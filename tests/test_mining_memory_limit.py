import gc
import mmap
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import psutil
import pytest

from PAMI._candidatePatterns import CandidatePatternsMixin


class AllocatingMiner(CandidatePatternsMixin):
    def mine(self, allocate=False):
        if allocate:
            with mmap.mmap(-1, 24 * 1024**2) as buffer:
                # Touch every page so it contributes to RSS on demand-paged systems.
                for offset in range(0, len(buffer), 4096):
                    buffer[offset] = 1
                until = time.monotonic() + 2
                while time.monotonic() < until:
                    pass
                pytest.fail('Expected memory limit interruption during mining')
        return 42

    def startMine(self):
        return self.mine()


def test_default_override_and_validation():
    assert AllocatingMiner().memoryLimitMB is None
    miner = AllocatingMiner(memoryLimitMB=1)
    with pytest.raises(MemoryError, match='RSS limit'):
        miner.startMine()
    assert miner.startMine(memoryLimitMB=None) == 42
    with pytest.raises(MemoryError):
        miner.mine()
    for value in (-1, 0, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            miner.mine(memoryLimitMB=value)
    with pytest.raises(TypeError):
        AllocatingMiner(memoryLimitMB=True)


@pytest.mark.parametrize('threaded', [False, True])
def test_live_memory_limit(threaded):
    def run():
        gc.collect()
        budget = psutil.Process().memory_info().rss / 1024**2 + 8
        miner = AllocatingMiner(timeout=None, memoryLimitMB=budget)
        with pytest.raises(MemoryError, match='RSS limit'):
            miner.mine(allocate=True)
        assert miner.mine(memoryLimitMB=None) == 42

    if threaded:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(run).result(timeout=5)
    else:
        run()


def test_cli_memory_limit(tmp_path):
    data = tmp_path / 'data'
    data.write_text('A\n')
    output = tmp_path / 'out'
    cmd = [sys.executable, '-m', 'PAMI', '--memory-limit-mb', '1',
           'PAMI.frequentPattern.basic.Apriori', str(data), str(output), '1']
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    assert result.returncode == 125
    assert 'RSS limit' in result.stderr
    assert not output.exists()
