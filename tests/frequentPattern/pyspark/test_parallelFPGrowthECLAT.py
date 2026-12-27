"""
parallelFPGrowth and parallelECLAT must find exactly the frequent patterns of a brute-force search, whatever the plan:
every distribution rule, with and without heavy-item splitting, prefix aggregation, sampled costs, cost feedback,
pilot mining, memory-aware planning, re-planning after a failure and streaming output.

The first part tests the planning and the mining of the work units without Spark. The second part runs the two
algorithms on Spark (PySpark when it is installed, else the stand-in of localSpark.py; see conftest.py).
"""

import contextlib
import glob
import io
import itertools
import json
import os
import pickle
import random

import pandas as pd
import pytest

from PAMI import _databaseIO as _dbIO
from PAMI.frequentPattern.pyspark import _distributed as engine
from PAMI.frequentPattern.pyspark import parallelECLAT as eclatModule
from PAMI.frequentPattern.pyspark import parallelFPGrowth as fpgrowthModule

ALGORITHMS = [fpgrowthModule.parallelFPGrowth, eclatModule.parallelECLAT]
MINERS = ['fpgrowth', 'eclat']
# A memory budget (maxUnitNodes) that is too small for the first plan of the test databases, yet large enough for
# the refined units. An FP-tree counts its nodes; the vertical database of ECLAT counts the items of its records and
# the transaction identifiers of its tidsets, which is more for the same input.
BUDGET = {'fpgrowth': 70, 'eclat': 250}


def database(seed, transactions=80, items=11, longest=7):
    """A skewed random database: item i<k> is chosen with a weight of 1 / (k + 1)."""
    rng = random.Random(seed)
    names = ['i%d' % k for k in range(items)]
    weights = [1.0 / (k + 1) for k in range(items)]
    return [list(dict.fromkeys(rng.choices(names, weights, k=rng.randint(1, longest)))) for _ in range(transactions)]


def bruteForce(transactions, minSup):
    counts = {}
    for transaction in transactions:
        row = sorted(set(transaction))
        for size in range(1, len(row) + 1):
            for itemset in itertools.combinations(row, size):
                counts[frozenset(itemset)] = counts.get(frozenset(itemset), 0) + 1
    return {itemset: support for itemset, support in counts.items() if support >= minSup}


def frame(transactions):
    return pd.DataFrame({'Transactions': ['\t'.join(transaction) for transaction in transactions]})


def asSets(patterns):
    out = {frozenset(pattern): support for pattern, support in patterns.items()}
    assert len(out) == len(patterns), "an itemset was reported twice"
    return out


def mine(obj):
    with contextlib.redirect_stdout(io.StringIO()):
        obj.mine()
    return obj


# =====================================================================================================================
# Part 1: planning and work units, without Spark
# =====================================================================================================================

class _Value:
    """A broadcast variable for the functions of the engine."""

    def __init__(self, value):
        self.value = value


def _rankAndCosts(transactions, minSup):
    counts = dict(engine._localItemCounts(iter(transactions)))
    frequent = sorted([kv for kv in counts.items() if kv[1] >= minSup], key=lambda kv: (-kv[1], kv[0]))
    names = [item for item, _ in frequent]
    rankB = _Value({item: rank for rank, item in enumerate(names)})
    costs = [1.0] * len(names)
    for rank, cost in engine._partitionItemCosts(iter(transactions), rankB):
        costs[rank] += cost
    return names, dict(frequent), rankB, costs


def _minePlan(transactions, minSup, plan, rankB, names, supports, miner, aggregate=False, nodeLimit=None):
    """Mines one plan (one round) the way the driver does. Returns the patterns as a list and the failures."""
    planB = _Value(plan)
    units = {}
    if aggregate:
        records = engine._aggregatedWorkUnitRecords(iter(transactions), rankB, planB, maxEntries=7)
    else:
        records = (record for transaction in transactions
                   for record in engine._genWorkUnitRecords(transaction, rankB, planB))
    for key, record in records:
        units.setdefault(key, []).append(record)
    found, failures = [], []
    for unit in units.items():
        for record in engine._mineWorkUnit(unit, planB, minSup, miner, None, nodeLimit):
            if record[0] == 'P':
                found.append((frozenset(names[rank] for rank in record[1]), record[2]))
            elif record[0] == 'S' and record[7] is not None:
                failures.append((record[1], record[7][1], record[7][2]))
    return found, failures


def _mineAllRounds(transactions, minSup, miner, nodeLimit=None, aggregate=False, **planOptions):
    names, supports, rankB, costs = _rankAndCosts(transactions, minSup)
    options = dict(numGroups=3, distribution='lpt', heavyFactor=1.0, maxSubSplits=12, numPartitions=3,
                   scheduling='lpt')
    options.update(planOptions)
    sample = [engine._rankTransaction(t, rankB.value) for t in transactions]
    plan = engine._buildPlan(costs, len(names), options['numGroups'], options['distribution'],
                             options['heavyFactor'], options['maxSubSplits'], options['numPartitions'],
                             options['scheduling'], sample)
    found, singles, rounds = [], set(plan['singles']), 0
    while True:
        patterns, failures = _minePlan(transactions, minSup, plan, rankB, names, supports, miner, aggregate, nodeLimit)
        found += patterns
        rounds += 1
        if not failures:
            break
        plan, stuck = engine._refinePlan(plan, failures, costs, 3, 'lpt', onlyFailed=True)
        if stuck or rounds > 20:
            return None, rounds, plan
        singles |= plan['singles']
    found += [(frozenset([names[rank]]), supports[names[rank]]) for rank in singles]
    return found, rounds, plan


@pytest.mark.parametrize('miner', MINERS)
@pytest.mark.parametrize('distribution', ['lpt', 'modulo', 'contiguous', 'graph'])
@pytest.mark.parametrize('heavyFactor', [None, 1.0, 0.2])
@pytest.mark.parametrize('aggregate', [False, True])
def test_every_pattern_is_reported_exactly_once(miner, distribution, heavyFactor, aggregate):
    split = 0
    for seed in (1, 2, 3):
        transactions = database(seed)
        for minSup in (2, 5):
            found, _, plan = _mineAllRounds(transactions, minSup, miner, aggregate=aggregate, numGroups=12,
                                            distribution=distribution, heavyFactor=heavyFactor)
            assert len(found) == len({itemset for itemset, _ in found}), "a pattern has two responsible units"
            assert dict(found) == bruteForce(transactions, minSup)
            split += len(plan['heavy'])
    # an item is split when its cost exceeds heavyFactor * (average group) and it deserves at least two sub-units
    assert (split > 0) == (heavyFactor is not None), "the skewed databases must have items to split"


@pytest.mark.parametrize('miner', MINERS)
@pytest.mark.parametrize('aggregate', [False, True])
def test_units_over_their_node_budget_are_planned_again(miner, aggregate):
    replanned = 0
    for seed in range(1, 9):
        transactions = database(seed, transactions=120)
        found, rounds, _ = _mineAllRounds(transactions, 3, miner, nodeLimit=BUDGET[miner], aggregate=aggregate)
        if found is None:                   # a single item (or pair) needs more than the budget: nothing to split
            continue
        replanned += rounds > 1
        assert len(found) == len({itemset for itemset, _ in found})
        assert dict(found) == bruteForce(transactions, 3)
    assert replanned >= 3, "the budget of this test must force re-planning rounds"


def test_failed_unit_reports_the_items_it_completed():
    transactions = database(4, transactions=150)
    names, supports, rankB, costs = _rankAndCosts(transactions, 3)
    plan = engine._buildPlan(costs, len(names), 1, 'lpt', None, 4, 1, 'lpt')
    planB = _Value(plan)
    records = [record for t in transactions for _, record in engine._genWorkUnitRecords(t, rankB, planB)]
    for miner in MINERS:
        whole = list(engine._mineWorkUnit(((0, 0), records), planB, 3, miner))
        assert whole[-1][7] is None
        limits = [limit for limit in range(20, 2000, 20)
                  if list(engine._mineWorkUnit(((0, 0), records), planB, 3, miner, None, limit))[-1][7] is not None]
        assert limits, "some budget must be too small"
        phases = set()
        for limit in limits:
            out = list(engine._mineWorkUnit(((0, 0), records), planB, 3, miner, None, limit))
            phase, current, done = out[-1][7]
            phases.add(phase)
            # the patterns that were produced are exactly the patterns of the completed top-level items
            produced = {record[1] for record in out if record[0] == 'P'}
            expected = {record[1] for record in whole if record[0] == 'P' and record[1][0] in done}
            assert produced == expected
            assert current not in done
        assert phases == {'build', 'mine'}


def test_lpt_assignment_balances_the_load():
    weights = {k: float(w) for k, w in enumerate([50, 40, 30, 30, 20, 10, 10, 5, 3, 2])}
    assign, loads = engine._lptAssign(weights, 4)
    assert sorted(assign) == sorted(weights)
    assert sum(loads) == sum(weights.values())
    assert max(loads) == 50                          # the largest item alone is the makespan: optimal here
    # rank modulo G puts 50 + 20 + 3 on one group
    assert max(sum(w for k, w in weights.items() if k % 4 == g) for g in range(4)) > max(loads)


def test_heavy_item_is_split_into_sub_units():
    costs = [1.0, 5.0, 10.0, 400.0, 20.0, 30.0, 10.0, 10.0]
    plan = engine._buildPlan(costs, len(costs), 4, 'lpt', 1.0, 16, 4, 'lpt')
    target = sum(costs) / 4
    assert plan['heavy'] == {3: 3}                   # min(16, ceil(400 / target) = 4, rank 3)
    assert plan['groupOf'][3] is None and 3 in plan['singles']
    assert {key for key in plan['unitCost'] if key[0] == 1} == {(1, 3, 0), (1, 3, 1), (1, 3, 2)}
    assert max(plan['unitCost'].values()) < 400
    assert target < 400
    # the sub-units of the heavy item are spread over the partitions
    assert len({plan['unitPartition'][(1, 3, s)] for s in range(3)}) == 3


def test_refinement_only_narrows_the_responsibility_of_a_unit():
    costs = [1.0 + k for k in range(12)]
    plan = engine._buildPlan(costs, 12, 2, 'lpt', None, 8, 2, 'lpt')
    group = [r for r, g in enumerate(plan['groupOf']) if g == 0]
    # a group over its budget is split in two
    refined, stuck = engine._refinePlan(plan, [((0, 0), None, ())], costs, 2, 'lpt', onlyFailed=False)
    assert not stuck
    newGroups = {refined['groupOf'][r] for r in group}
    assert len(newGroups) == 2 and 1 not in newGroups
    assert [refined['groupOf'][r] for r in range(12) if plan['groupOf'][r] == 1] == [1] * (12 - len(group))
    # a failing item becomes heavy; the completed items are not mined again
    failing, done = group[-1], tuple(group[:2])
    retry, stuck = engine._refinePlan(plan, [((0, 0), failing, done)], costs, 2, 'lpt', onlyFailed=True)
    assert not stuck and retry['heavy'] == {failing: 2} and failing in retry['singles']
    assert all(retry['groupOf'][r] is None for r in done)
    assert all(retry['groupOf'][r] is None for r in range(12) if plan['groupOf'][r] == 1)
    # a failed sub-unit doubles its modulus and skips the second items it completed
    heavy = engine._refinePlan(retry, [((1, failing, 1), None, (1, 3))], costs, 2, 'lpt', onlyFailed=True)[0]
    assert heavy['heavy'] == {failing: 4} and heavy['active'] == {failing: {1, 3}}
    assert heavy['skip'] == {(1, failing, 1): {1}, (1, failing, 3): {3}}
    # the items of rank 0 and 1 cannot be split
    alone = engine._buildPlan([5.0, 5.0], 2, 2, 'lpt', None, 8, 2, 'lpt')
    key = (0, alone['groupOf'][1])
    assert engine._refinePlan(alone, [(key, 1, ())], [5.0, 5.0], 2, 'lpt', onlyFailed=True)[1] == [key]


def test_contiguous_and_graph_distribution_send_fewer_records():
    transactions = database(5, transactions=400, items=30, longest=10)
    names, _, rankB, costs = _rankAndCosts(transactions, 2)
    sample = [engine._rankTransaction(t, rankB.value) for t in transactions]
    records = {}
    for distribution in ('lpt', 'contiguous', 'graph'):
        plan = engine._buildPlan(costs, len(names), 6, distribution, None, 8, 6, 'lpt', sample)
        planB = _Value(plan)
        records[distribution] = sum(len(engine._genWorkUnitRecords(t, rankB, planB)) for t in transactions)
        if distribution == 'graph':
            before, after = plan['graphSampledRecords']
            assert after <= before
    assert records['contiguous'] < records['lpt']
    assert records['graph'] <= records['lpt']


def test_prefix_aggregation_merges_equal_prefixes():
    transactions = [['a', 'b', 'c']] * 30 + [['a', 'b']] * 20 + [['c']] * 5
    names, _, rankB, costs = _rankAndCosts(transactions, 1)
    planB = _Value(engine._buildPlan(costs, len(names), 2, 'lpt', None, 8, 2, 'lpt'))
    plain = [r for t in transactions for r in engine._genWorkUnitRecords(t, rankB, planB)]
    merged = list(engine._aggregatedWorkUnitRecords(iter(transactions), rankB, planB))
    assert len(merged) < len(plain) / 5
    assert sum(count for _, (_, count) in merged) == len(plain)


def test_feedback_raises_the_cost_of_measured_hot_spots():
    costs = [10.0, 10.0, 10.0, 10.0]
    names = ['a', 'b', 'c', 'd']
    out = engine._feedbackCosts(costs, names, {'a': 1.0, 'b': 1.0, 'c': 6.0})
    assert out[0] == 10.0 and out[1] == 10.0 and out[3] == 10.0        # the estimate is a lower bound
    assert out[2] == pytest.approx(30.0 / 8.0 * 6.0)
    assert engine._feedbackCosts(costs, names, {'x': 3.0}) == costs


def test_input_format_is_detected_from_the_extension(tmp_path):
    expected = {'db.csv': 'text', 'db.tsv': 'text', 'db.txt.gz': 'text', 'db.dat': 'text', 'db': 'text',
                'db.parquet': 'parquet', 'db.orc': 'orc', 'db.json': 'json', 'db.jsonl': 'jsonl',
                'db.ndjson': 'jsonl', 'db.avro': 'avro', 'db.feather': 'arrow', 'db.arrow': 'arrow',
                'db.xlsx': 'excel', 'db.pickle': 'rdd', 'hdfs://cluster/data/db.parquet': 'parquet'}
    for name, fmt in expected.items():
        assert engine._detectInputFormat(name) == fmt
    directory = tmp_path / 'sparkOutput'
    directory.mkdir()
    (directory / '_SUCCESS').write_text('')
    (directory / 'part-00000.snappy.parquet').write_bytes(b'PAR1')
    assert engine._detectInputFormat(str(directory)) == 'parquet'


def test_table_layouts():
    assert engine._layout(['Transactions'], {'Transactions'}) == ('list', ['Transactions'])
    assert engine._layout(['tid', 'items'], set()) == ('string', ['items'])
    assert engine._layout(['tid', 'item'], set()) == ('long', ['tid', 'item'])
    assert engine._layout(['c1', 'c2', 'c3'], set()) == ('wide', ['c1', 'c2', 'c3'])
    assert engine._rowToTransaction(['a', None, ' b ', 'a', 3], 'wide', '\t') == ['a', 'b', '3']
    assert engine._objectToTransaction({'Transactions': ['x', 'y']}, '\t') == ['x', 'y']
    assert engine._objectToTransaction('x,y,,x', ',') == ['x', 'y']
    assert engine._jsonDocumentToTransactions('[["a","b"],{"Transactions":["c"]}]', '\t') == [['a', 'b'], ['c']]
    assert engine._jsonDocumentToTransactions('["a","b"]\n["c"]\n', '\t') == [['a', 'b'], ['c']]


# =====================================================================================================================
# Part 2: the algorithms on Spark
# =====================================================================================================================

def mineWithReplanning(algorithm, transactions, minSup, **options):
    """
    Mines with the smallest memory budget of a ladder that the algorithm can still satisfy by re-planning: the first
    plan must fail, and the refined units must fit. Smaller budgets end with a unit that cannot be split.
    """
    for budget in [int(40 * 1.12 ** step) for step in range(30)]:
        obj = algorithm(frame(transactions), minSup, 3, maxUnitNodes=budget, maxRetries=12, **options)
        try:
            mine(obj)
        except RuntimeError as error:
            assert 'cannot be split further' in str(error) or 'still exceed' in str(error)
            continue
        assert obj.getLoadStatistics()[0]['failedUnits'] > 0, "no budget of the ladder forced a re-planning round"
        return obj
    raise AssertionError("every budget of the ladder was too small")


OPTIONS = [
    {},
    {'distribution': 'modulo'},
    {'distribution': 'contiguous'},
    {'distribution': 'graph'},
    {'heavyFactor': None},
    {'heavyFactor': 0.5, 'maxSubSplits': 16, 'numGroups': 12},
    {'numGroups': 7, 'numPartitions': 2},
    {'scheduling': 'hash'},
    {'aggregatePrefixes': True, 'numGroups': 12},
    {'costSampleFraction': 0.3},
    {'pilotFraction': 0.5, 'pilotBudget': 0.5},
    {'unitVolumeBudget': 60},
]


@pytest.mark.parametrize('algorithm', ALGORITHMS)
@pytest.mark.parametrize('options', OPTIONS, ids=lambda o: ','.join('%s=%s' % kv for kv in o.items()) or 'default')
def test_patterns_equal_brute_force(sparkContext, algorithm, options):
    transactions = database(11, transactions=150)
    obj = mine(algorithm(frame(transactions), 4, 3, **options))
    assert asSets(obj.getPatterns()) == bruteForce(transactions, 4)
    summary, units = obj.getLoadStatistics()
    assert summary['numTransactions'] == 150
    assert summary['numUnits'] == len(units) > 0
    assert summary['replicationFactor'] > 0 and summary['partitionImbalance'] >= 1.0
    assert set(summary['stageSeconds']) >= {'read', 'itemScan', 'planning', 'mining'}
    assert units['Patterns'].sum() + len(summary['heavyItems']) == len(obj.getPatterns())
    if options.get('numGroups') == 12:
        assert summary['heavyItems']
    if options.get('aggregatePrefixes'):
        assert summary['shuffledRecordsAfterAggregation'] < summary['shuffledRecords']
    if options.get('pilotFraction'):
        assert summary['pilot']['measuredItems'] > 0
    if options.get('unitVolumeBudget'):
        assert summary['memoryPlan']['passes'] > 1 and summary['numUnits'] > 3
    assert sparkContext._jsc is not None, "a context of the user must not be stopped"


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_patterns_are_tuples_in_mining_order_and_minSup_may_be_relative(sparkContext, algorithm):
    transactions = [['a', 'b', 'c']] * 6 + [['a', 'b']] * 3 + [['a']] * 2 + [['d']]
    obj = mine(algorithm(frame(transactions), 0.5, 2))
    # the least frequent item of a pattern comes first
    assert obj.getPatterns() == {('a',): 11, ('b',): 9, ('c',): 6, ('b', 'a'): 9, ('c', 'a'): 6, ('c', 'b'): 6,
                                 ('c', 'b', 'a'): 6}
    table = obj.getPatternsAsDataFrame()
    assert list(table.columns) == ['Patterns', 'Support'] and len(table) == 7
    assert mine(algorithm(frame(transactions), 100, 2)).getPatterns() == {}
    assert mine(algorithm(frame(transactions), '11', 2)).getPatterns() == {('a',): 11}


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_replanning_rounds_keep_the_result_exact(sparkContext, algorithm):
    transactions = database(12, transactions=200)
    obj = mineWithReplanning(algorithm, transactions, 4)
    assert asSets(obj.getPatterns()) == bruteForce(transactions, 4)
    summary, units = obj.getLoadStatistics()
    assert summary['failedUnits'] > 0 and len(summary['rounds']) > 1
    assert units['Failed'].sum() == summary['failedUnits']


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_unit_that_cannot_be_split_is_reported(sparkContext, algorithm):
    obj = algorithm(frame(database(12, transactions=200)), 4, 3, maxUnitNodes=5, maxRetries=30)
    with pytest.raises(RuntimeError, match='cannot be split further|still exceed'):
        mine(obj)


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_round_is_repeated_with_finer_units_after_a_killed_partition(sparkContext, algorithm):
    transactions = database(13, transactions=150)
    obj = algorithm(frame(transactions), 4, 3)
    original, calls = obj._mineRound, []

    def failingOnce(*args, **kwargs):
        calls.append(len(args[4]['unitPartition']))
        if len(calls) == 1:
            raise Exception("Job aborted due to stage failure: Task 1 in stage 7.0 failed 4 times")
        return original(*args, **kwargs)

    obj._mineRound = failingOnce
    mine(obj)
    assert asSets(obj.getPatterns()) == bruteForce(transactions, 4)
    assert calls[1] > calls[0]
    assert obj.getLoadStatistics()[0]['rounds'][0]['killedPartition'] == 1


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_cost_feedback_of_an_earlier_run(sparkContext, algorithm, tmp_path):
    transactions = database(14, transactions=150)
    first = mine(algorithm(frame(transactions), 4, 3))
    times = first.getItemTimes()
    assert times and all(seconds >= 0 for seconds in times.values())
    assert set(times) == {pattern[0] for pattern in first.getPatterns() if len(pattern) == 1}
    path = str(tmp_path / 'itemTimes.json')
    first.saveItemTimes(path)
    assert json.load(open(path)) == times
    for feedback in (times, path):
        second = mine(algorithm(frame(transactions), 4, 3, costFeedback=feedback))
        assert second.getPatterns() == first.getPatterns()
        assert second.getLoadStatistics()[0]['feedbackItems'] == len(times)


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_streaming_output_keeps_the_patterns_off_the_driver(sparkContext, algorithm, tmp_path):
    pytest.importorskip("pyarrow")
    transactions = database(15, transactions=150)
    expected = bruteForce(transactions, 4)
    out = str(tmp_path / 'patterns')
    obj = mineWithReplanning(algorithm, transactions, 4, outputDir=out, numGroups=12)
    assert obj._finalPatterns == {}
    assert 'singles' in os.listdir(out) and 'round-0' in os.listdir(out) and 'round-1' in os.listdir(out)

    def lines(directory):
        return [line for name in glob.glob(os.path.join(directory, 'part-*')) for line in open(name).read().splitlines()]

    # the executors convert their files; nothing is collected
    obj.save(str(tmp_path / 'saved.csv'))
    saved = lines(str(tmp_path / 'saved.csv'))
    assert {frozenset(line.rsplit(':', 1)[0].split('\t')): int(line.rsplit(':', 1)[1]) for line in saved} == expected
    obj.save(str(tmp_path / 'saved.jsonl'), 'jsonl')
    rows = [json.loads(line) for line in lines(str(tmp_path / 'saved.jsonl'))]
    assert {frozenset(row['Patterns']): row['Support'] for row in rows} == expected
    obj.save(str(tmp_path / 'saved.parquet'), 'parquet')
    import pyarrow.parquet as pq
    table = pq.read_table(str(tmp_path / 'saved.parquet')).to_pydict()
    assert {frozenset(p): s for p, s in zip(table['Patterns'], table['Support'])} == expected
    assert obj._finalPatterns == {}
    sparkFrame = obj.getPatternsAsSparkDataFrame()
    assert sparkFrame.columns == ['Patterns', 'Support'] and sparkFrame.count() == len(expected)
    # on request the patterns are read back
    assert asSets(obj.getPatterns()) == expected
    # a second run replaces the output of the first
    mine(obj)
    assert asSets(obj.getPatterns()) == expected


def test_parallelECLAT_keeps_its_candidates(sparkContext):
    transactions = [('A', 'B'), ('A', 'B'), ('A', 'C'), ('B', 'C'), ('D',)]
    obj = eclatModule.parallelECLAT(frame(transactions), 2, 2)
    assert obj.getCandidatePatterns() == []
    mine(obj)
    candidates = {frozenset(candidate) for candidate in obj.getCandidatePatterns()}
    assert candidates == {frozenset(c) for c in ('A', 'B', 'C', 'D', 'AB', 'AC', 'BC')}
    assert asSets(obj.getPatterns()) == {frozenset('A'): 3, frozenset('B'): 3, frozenset('C'): 2, frozenset('AB'): 2}
    quiet = mine(eclatModule.parallelECLAT(frame(transactions), 2, 2, keepCandidates=False))
    assert quiet.getCandidatePatterns() == [] and quiet.getPatterns() == obj.getPatterns()
    assert mine(fpgrowthModule.parallelFPGrowth(frame(transactions), 2, 2)).getCandidatePatterns() == []


@pytest.mark.parametrize('algorithm', ALGORITHMS)
@pytest.mark.parametrize('extension', ['csv', 'tsv', 'txt', 'parquet', 'feather', 'json', 'jsonl', 'xlsx'])
def test_input_formats_written_by_PAMI(sparkContext, algorithm, extension, tmp_path):
    pytest.importorskip({'parquet': 'pyarrow', 'feather': 'pyarrow', 'xlsx': 'openpyxl'}.get(extension, 'pandas'))
    transactions = database(16, transactions=120)
    path = str(tmp_path / ('database.' + extension))
    _dbIO.writeTransactionalDatabase(transactions, path)
    obj = mine(algorithm(path, 4, 2))
    assert asSets(obj.getPatterns()) == bruteForce(transactions, 4)


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_other_inputs(sparkContext, algorithm, tmp_path):
    pytest.importorskip("pyarrow")
    import gzip
    import pyarrow as pa
    import pyarrow.parquet as pq
    transactions = database(17, transactions=120)
    expected = bruteForce(transactions, 4)
    sources = {}
    # a compressed text file with another separator, and a directory of part files
    with gzip.open(str(tmp_path / 'database.csv.gz'), 'wt') as handle:
        handle.write(''.join(','.join(t) + '\n' for t in transactions))
    sources['gzip'] = (str(tmp_path / 'database.csv.gz'), ',')
    parts = tmp_path / 'parts'
    parts.mkdir()
    (parts / '_SUCCESS').write_text('')
    (parts / 'part-00000').write_text(''.join('\t'.join(t) + '\n' for t in transactions[:50]))
    (parts / 'part-00001').write_text(''.join('\t'.join(t) + '\n' for t in transactions[50:]))
    sources['directory'] = (str(parts), '\t')
    # a table in long layout: one (transaction, item) pair per row
    pairs = [(tid, item) for tid, t in enumerate(transactions) for item in t]
    pq.write_table(pa.table({'tid': [p[0] for p in pairs], 'item': [p[1] for p in pairs]}),
                   str(tmp_path / 'long.parquet'))
    sources['long'] = (str(tmp_path / 'long.parquet'), '\t')
    # a table in wide layout: one item per cell
    width = max(map(len, transactions))
    wide = {'c%d' % k: [t[k] if k < len(t) else None for t in transactions] for k in range(width)}
    pq.write_table(pa.table(wide), str(tmp_path / 'wide.parquet'))
    sources['wide'] = (str(tmp_path / 'wide.parquet'), '\t')
    # a Python pickle of a list of transactions, and an RDD
    with open(str(tmp_path / 'database.pickle'), 'wb') as handle:
        pickle.dump(transactions, handle)
    sources['pickle'] = (str(tmp_path / 'database.pickle'), '\t')
    sources['rdd'] = (sparkContext.parallelize(transactions, 3), '\t')
    sources['rdd of lines'] = (sparkContext.parallelize([' '.join(t) for t in transactions], 3), ' ')
    for name, (source, sep) in sources.items():
        obj = mine(algorithm(source, 4, 2, sep))
        assert asSets(obj.getPatterns()) == expected, name


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_output_formats(sparkContext, algorithm, tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("openpyxl")
    transactions = database(18, transactions=120)
    obj = mine(algorithm(frame(transactions), 4, 2))
    expected = asSets(obj.getPatterns())
    read = {}
    for fmt in ('csv', 'tsv', 'txt'):
        path = str(tmp_path / ('patterns.' + fmt))
        obj.save(path, fmt)
        rows = [line.rsplit(':', 1) for line in open(path).read().splitlines()]
        read[fmt] = {frozenset(items.split('\t')): int(support) for items, support in rows}
    obj.save(str(tmp_path / 'default.out'))
    assert open(str(tmp_path / 'default.out')).read() == open(str(tmp_path / 'patterns.csv')).read()
    obj.save(str(tmp_path / 'patterns.json'), 'json')
    read['json'] = {frozenset(row['Patterns']): row['Support'] for row in json.load(open(str(tmp_path / 'patterns.json')))}
    obj.save(str(tmp_path / 'patterns.jsonl'), 'jsonl')
    rows = [json.loads(line) for line in open(str(tmp_path / 'patterns.jsonl')).read().splitlines()]
    read['jsonl'] = {frozenset(row['Patterns']): row['Support'] for row in rows}
    import pyarrow.feather as feather
    import pyarrow.ipc as ipc
    import pyarrow.orc as orc
    import pyarrow.parquet as pq
    readers = {'parquet': pq.read_table, 'feather': feather.read_table, 'orc': orc.read_table,
               'arrow': lambda path: ipc.open_file(path).read_all()}
    for fmt, reader in readers.items():
        path = str(tmp_path / ('patterns.' + fmt))
        obj.save(path, fmt)
        table = reader(path).to_pydict()
        read[fmt] = {frozenset(p): s for p, s in zip(table['Patterns'], table['Support'])}
    obj.save(str(tmp_path / 'patterns.pickle'), 'pickle')
    read['pickle'] = asSets(pickle.load(open(str(tmp_path / 'patterns.pickle'), 'rb')))
    obj.save(str(tmp_path / 'patterns.xlsx'), 'xlsx')
    assert len(pd.read_excel(str(tmp_path / 'patterns.xlsx'))) == len(expected)
    obj.save(str(tmp_path / 'patterns.rdd'), 'rdd')
    read['rdd'] = {frozenset(items): support
                   for items, support in sparkContext.pickleFile(str(tmp_path / 'patterns.rdd')).collect()}
    for fmt, patterns in read.items():
        assert patterns == expected, fmt
    with pytest.raises(ValueError, match='Unsupported output format'):
        obj.save(str(tmp_path / 'patterns.doc'), 'doc')


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_command_line(sparkContext, algorithm, tmp_path, capsys):
    transactions = database(19, transactions=100)
    source = str(tmp_path / 'database.csv')
    _dbIO.writeTransactionalDatabase(transactions, source)
    engine._main(algorithm, ['program', source, str(tmp_path / 'patterns.jsonl'), '4', '2', '\t', 'jsonl'])
    rows = [json.loads(line) for line in open(str(tmp_path / 'patterns.jsonl')).read().splitlines()]
    assert {frozenset(row['Patterns']): row['Support'] for row in rows} == bruteForce(transactions, 4)
    assert 'Total number of Frequent Patterns' in capsys.readouterr().out
    with pytest.raises(SystemExit) as exit:
        engine._main(algorithm, ['program'])
    assert exit.value.code == 1
    assert 'Usage' in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------------------------
# Paths of a Hadoop file system (HDFS, object stores). There is no HDFS on a test machine, so these tests make the
# algorithms treat file:// URIs as remote paths: everything then goes through Spark and Hadoop's FileSystem, as it
# does for hdfs:// paths, but on the local disk.
# ---------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def remote(monkeypatch, tmp_path):
    monkeypatch.setattr(engine, '_isRemote', lambda path: '://' in path)
    return lambda name: 'file://' + str(tmp_path / name)


def test_only_file_uris_and_plain_paths_are_local():
    assert engine._isRemote('hdfs://namenode:8020/data/db.csv') and engine._isRemote('s3a://bucket/db.parquet')
    assert not engine._isRemote('/data/db.csv') and not engine._isRemote('file:///data/db.csv')
    assert engine._detectInputFormat('hdfs://namenode/data/db.parquet') == 'parquet'
    assert engine._detectInputFormat('hdfs://namenode/data/db.csv.gz') == 'text'


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_remote_inputs(sparkContext, algorithm, remote, tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("openpyxl")
    transactions = database(21, transactions=120)
    expected = bruteForce(transactions, 4)
    sources = []
    for extension in ('csv', 'parquet', 'jsonl', 'json', 'feather', 'xlsx'):
        _dbIO.writeTransactionalDatabase(transactions, str(tmp_path / ('database.' + extension)))
        sources.append('database.' + extension)
    with open(str(tmp_path / 'database.pickle'), 'wb') as handle:
        pickle.dump(transactions, handle)
    sources.append('database.pickle')
    # an Arrow table in long layout, read by the executors from the content of the file
    import pyarrow as pa
    import pyarrow.ipc as ipc
    pairs = [(tid, item) for tid, t in enumerate(transactions) for item in t]
    table = pa.table({'tid': [p[0] for p in pairs], 'item': [p[1] for p in pairs]})
    with pa.OSFile(str(tmp_path / 'long.arrow'), 'wb') as sink:
        with ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
    sources.append('long.arrow')
    # directories without an extension, as Spark jobs write them: the part files tell the format
    sparkContext.parallelize(['\t'.join(t) for t in transactions], 2).saveAsTextFile(remote('textOutput'))
    sparkContext.parallelize(transactions, 2).saveAsPickleFile(remote('pickleOutput'))
    parts = tmp_path / 'parquetOutput'
    parts.mkdir()
    (parts / '_SUCCESS').write_text('')
    _dbIO.writeTransactionalDatabase(transactions[:60], str(parts / 'part-00000.parquet'))
    _dbIO.writeTransactionalDatabase(transactions[60:], str(parts / 'part-00001.parquet'))
    formats = {}
    for name in sources + ['textOutput', 'pickleOutput', 'parquetOutput']:
        obj = mine(algorithm(remote(name), 4, 2))
        assert asSets(obj.getPatterns()) == expected, name
        formats[name] = obj.getLoadStatistics()[0]['inputFormat']
    assert formats['textOutput'] == 'text' and formats['pickleOutput'] == 'rdd'
    assert formats['parquetOutput'] == 'parquet' and formats['database.feather'] == 'arrow'


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_remote_outputs(sparkContext, algorithm, remote, tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("openpyxl")
    transactions = database(22, transactions=120)
    obj = mine(algorithm(frame(transactions), 4, 2))
    expected = asSets(obj.getPatterns())
    import pyarrow.feather as feather
    import pyarrow.ipc as ipc
    import pyarrow.orc as orc
    import pyarrow.parquet as pq

    def text(path):
        rows = [line.rsplit(':', 1) for line in open(path).read().splitlines()]
        return {frozenset(items.split('\t')): int(support) for items, support in rows}

    def table(reader):
        def read(path):
            columns = reader(path).to_pydict()
            return {frozenset(p): s for p, s in zip(columns['Patterns'], columns['Support'])}
        return read

    readers = {
        'csv': text, 'tsv': text, 'txt': text,
        'json': lambda path: {frozenset(r['Patterns']): r['Support'] for r in json.load(open(path))},
        'jsonl': lambda path: {frozenset(r['Patterns']): r['Support']
                               for r in map(json.loads, open(path).read().splitlines())},
        'parquet': table(pq.read_table), 'feather': table(feather.read_table), 'orc': table(orc.read_table),
        'arrow': table(lambda path: ipc.open_file(path).read_all()),
        'pickle': lambda path: asSets(pickle.load(open(path, 'rb'))),
        # a worksheet holds the support in the first cell of a row and one item in each of the next cells
        'xlsx': lambda path: {frozenset(str(item) for item in row[1:] if not pd.isna(item)): row[0]
                              for row in pd.read_excel(path).itertuples(index=False)},
    }
    for fmt, reader in readers.items():
        name = 'patterns.' + fmt
        obj.save(remote(name), fmt)
        assert os.path.isfile(str(tmp_path / name)), "one file is written, as on the local file system"
        assert reader(str(tmp_path / name)) == expected, fmt
        obj.save(remote(name), fmt)                              # an existing file is replaced
        assert reader(str(tmp_path / name)) == expected, fmt
    obj.save(remote('patterns.rdd'), 'rdd')
    stored = sparkContext.pickleFile(remote('patterns.rdd')).collect()
    assert {frozenset(items): support for items, support in stored} == expected
    # the item times of a run, and the cost feedback of the next one
    obj.saveItemTimes(remote('itemTimes.json'))
    assert json.load(open(str(tmp_path / 'itemTimes.json'))) == obj.getItemTimes()
    again = mine(algorithm(frame(transactions), 4, 2, costFeedback=remote('itemTimes.json')))
    assert again.getPatterns() == obj.getPatterns()
    assert again.getLoadStatistics()[0]['feedbackItems'] == len(obj.getItemTimes())


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_remote_streaming_output(sparkContext, algorithm, remote, tmp_path):
    pytest.importorskip("pyarrow")
    transactions = database(23, transactions=120)
    expected = bruteForce(transactions, 4)
    _dbIO.writeTransactionalDatabase(transactions, str(tmp_path / 'database.csv'))
    obj = mine(algorithm(remote('database.csv'), 4, 2, outputDir=remote('mined')))
    assert obj._finalPatterns == {} and os.path.isdir(str(tmp_path / 'mined' / 'round-0'))
    obj.save(remote('patterns.parquet'), 'parquet')              # written by the executors: a directory
    import pyarrow.parquet as pq
    columns = pq.read_table(str(tmp_path / 'patterns.parquet')).to_pydict()
    assert {frozenset(p): s for p, s in zip(columns['Patterns'], columns['Support'])} == expected
    obj.save(remote('patterns.feather'), 'feather')              # collected, then one file
    assert os.path.isfile(str(tmp_path / 'patterns.feather'))
    assert asSets(obj.getPatterns()) == expected
    obj.save(remote('patterns.csv'))                             # the patterns are on the driver now: one file
    assert os.path.isfile(str(tmp_path / 'patterns.csv'))


# ---------------------------------------------------------------------------------------------------------------------
# Object stores (Amazon S3, Azure, Google Cloud Storage, ...): see PAMI/_sparkStorage.py and tests/test_sparkStorage.py
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_cloud_paths_and_settings(sparkContext, algorithm):
    obj = algorithm('gcs://bucket/data/db.parquet', 4, 2, outputDir='gcs://bucket/out',
                    sparkConf={'fs.s3a.endpoint.region': 'eu-west-1', 'fs.s3a.path.style.access': True})
    assert obj._iFile == 'gs://bucket/data/db.parquet' and obj._outputDir == 'gs://bucket/out'
    assert engine._isRemote(obj._iFile) and engine._detectInputFormat(obj._iFile) == 'parquet'
    for path in ('s3a://bucket/db.csv', 's3://bucket/db.csv', 'abfss://container@account.dfs.core.windows.net/db.csv',
                 'wasbs://container@account.blob.core.windows.net/db.csv', 'oss://bucket/db.csv',
                 'cosn://bucket/db.csv', 'obs://bucket/db.csv', 'hdfs://namenode:8020/db.csv'):
        assert engine._isRemote(path) and engine._detectInputFormat(path) == 'text', path
    # the Hadoop settings of sparkConf reach a context that is already running
    local = mine(algorithm(frame(database(24)), 4, 2, sparkConf={'fs.s3a.endpoint.region': 'eu-west-1',
                                                                 'fs.s3a.path.style.access': True}))
    configuration = sparkContext._jsc.hadoopConfiguration()
    assert configuration.get('fs.s3a.endpoint.region') == 'eu-west-1'
    assert configuration.get('fs.s3a.path.style.access') == 'true'
    assert local.getPatterns()


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_store_without_connector_is_explained(sparkContext, algorithm):
    pytest.importorskip("pyarrow")
    """The test context has no connector for S3: the error must say which package Spark has to be started with."""
    if sparkContext._jsc.hadoopConfiguration().getClassByNameOrNull('org.apache.hadoop.fs.s3a.S3AFileSystem'):
        pytest.skip("this Spark has the S3 connector")
    with pytest.raises(RuntimeError, match="no connector for 's3a://'.*hadoop-aws"):
        mine(algorithm('s3a://pami-test-bucket/database.csv', 4, 2))
    obj = mine(algorithm(frame(database(25)), 4, 2))
    with pytest.raises(RuntimeError, match="no connector for 's3a://'.*spark.jars.packages"):
        obj.save('s3a://pami-test-bucket/patterns.parquet', 'parquet')
    with pytest.raises(RuntimeError, match="no connector for 's3a://'"):
        obj.saveItemTimes('s3a://pami-test-bucket/itemTimes.json')


def test_invalid_options_are_rejected():
    with pytest.raises(ValueError, match='distribution'):
        fpgrowthModule.parallelFPGrowth('database.csv', 2, 2, distribution='random')
    with pytest.raises(ValueError, match='scheduling'):
        eclatModule.parallelECLAT('database.csv', 2, 2, scheduling='random')
