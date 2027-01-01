"""Run the algorithms on many databases at different thresholds and options, and record what happened.

Every run is a process of its own with a time and a memory limit. Its record holds the features of the task, the
algorithm with its options, the status, the runtime, the peak memory and the number of patterns. An interrupted
series continues where it stopped.
"""

import itertools
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# the tasks for which a type of database is used: (family, output)
TASKS = {"transactional": [("frequentPattern", "all"), ("frequentPattern", "maximal"), ("correlatedPattern", "all")],
         "temporal": [("periodicFrequentPattern", "all"), ("partialPeriodicPattern", "all")],
         "utility": [("highUtilityPattern", "all")],
         "uncertain": [("uncertainFrequentPattern", "all")],
         "fuzzy": [("fuzzyFrequentPattern", "all")]}
# options that change the runtime or the memory, but never the patterns
OPTIONS = {"memorySaver": (True, False), "threads": (1, 4)}
SAMPLE, TOP = 4000, 300                                    # transactions and items used to count the pairs


class Description:
    """What the tuner needs to know about a database: supports of the items and of pairs, in one pass over the file."""

    def __init__(self, path, kind, sep="\t"):
        with open(path, encoding="utf-8-sig", errors="replace") as file:
            lines = [line.rstrip("\r\n") for line in file if line.strip()]
        self.transactions, self.kind, names, self.last = len(lines), kind, {}, None
        if not lines:
            raise ValueError(f"{path} holds no transactions")
        rows, items, values, totals = [], [], [], np.ones(len(lines))
        for index, line in enumerate(lines):
            parts = line.rsplit(":", {"utility": 2, "uncertain": 1, "fuzzy": 1}.get(kind, 0))
            fields = [f.strip() for f in parts[0].split(sep)]
            if kind == "temporal":
                self.last = max(self.last or 0, float(fields[0]))
                fields = fields[1:]
            if kind == "utility":
                totals[index] = float(parts[1])
            own = [float(v) for v in parts[1].split(sep) if v.strip()] if kind in ("uncertain", "fuzzy") else None
            for position, name in enumerate(fields):
                if name:
                    rows.append(index)
                    items.append(names.setdefault(name, len(names)))
                    values.append(own[position] if own else totals[index])
        rows, items, values = np.array(rows), np.array(items), np.array(values)
        self.items, self.averageLength = len(names), len(rows) / len(lines)
        # the weight of an item: its support, expected support or transaction-weighted utility, as a share
        whole = totals.sum()
        self.supports = np.bincount(items, values, len(names)) / whole
        top = np.argsort(-self.supports)[:TOP]
        place = np.full(len(names), -1)
        place[top] = np.arange(len(top))
        step = max(1, len(lines) // SAMPLE)
        chosen = (rows % step == 0) & (place[items] >= 0)
        matrix = np.zeros((len(lines) // step + 1, len(top)))
        weigh = values if kind in ("uncertain", "fuzzy") else np.ones(len(values))
        matrix[rows[chosen] // step, place[items[chosen]]] = weigh[chosen]
        scale = totals[::step]
        matrix = matrix[:len(scale)]
        pairs = (matrix * scale[:, None]).T @ matrix / scale.sum()
        self.pairs = pairs[np.triu_indices(len(top), 1)]
        self.total = float(whole)

    def features(self, parameters):
        """The features of a task on this database; every threshold is turned into a share of the database."""
        number = lambda v: float(v) if isinstance(v, str) else v
        share = lambda v, whole: v if isinstance(v, float) and v <= 1 else v / whole
        threshold = next((number(parameters[name]) for name in ("minSup", "minPS", "minUtil") if name in parameters), 1)
        whole = self.total if self.kind == "utility" else self.transactions
        s = max(threshold / whole if self.kind == "utility" else share(threshold, whole), 1e-9)
        frequent = self.supports[self.supports >= s]
        pairs = self.pairs[self.pairs >= s]
        period = share(number(parameters["maxPer"]), self.last) if "maxPer" in parameters and self.last else 1.0
        log = lambda v: float(np.log10(max(v, 1e-9)))
        return [round(v, 4) for v in (
            log(self.transactions), log(self.items), log(self.averageLength), log(s), log(1 + len(frequent)),
            log(1 + frequent.sum()), log(1 + len(pairs)), float(pairs.mean() / s) ** 0.5 if len(pairs) else 0.0,
            float(frequent.max()) if len(frequent) else 0.0, log(self.transactions * (1e-3 + frequent.sum())),
            log(period), float(parameters.get("minAllConf", 0)))]


FEATURES = ("transactions", "items", "averageLength", "threshold", "frequentItems", "frequentLength", "frequentPairs",
            "pairStrength", "strongestItem", "volume", "period", "minAllConf")


def label(algorithm, options):
    """The name of an algorithm with its options, such as ``ECLAT(memorySaver=False)``."""
    name = algorithm.rsplit(".", 1)[-1]
    return name + (f"({', '.join(f'{k}={v}' for k, v in sorted(options.items()))})" if options else "")


def variants(family, output, parameters, options=None):
    """Every usable algorithm of a task with every combination of its options: a list of (algorithm id, options)."""
    from PAMI.agent._registry import compatible

    options, found, seen = OPTIONS if options is None else options, [], set()
    for entry in compatible(family, output, ("cpu",)):
        required = {p["name"] for p in entry["parameters"] if p["required"]}
        key = entry["name"].lower()                        # efimParallel and its alias are one algorithm
        if key in seen or required - set(parameters) - {"iFile"}:
            continue
        seen.add(key)
        own = [p["name"] for p in entry["parameters"] + entry["mineParameters"] if p["name"] in options]
        for values in itertools.product(*(options[name] for name in own)):
            found.append((entry["id"], dict(zip(own, values))))
    return found


def thresholds(description, family, count, rng):
    """``count`` random settings of the thresholds, spread from easy to difficult."""
    supports, n, found = description.supports, description.transactions, []
    low, high = (3e-4, 3e-2) if family == "highUtilityPattern" else (0.1 * supports.mean(), 0.9 * supports.max())
    edges = np.linspace(np.log(high), np.log(max(low, 3 / n) if low < high else high / 2), count + 1)
    draw = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    for a, b in zip(edges, edges[1:]):
        s = float(np.exp(rng.uniform(b, a)))
        if family == "highUtilityPattern":
            found.append({"minUtil": max(1, int(s * description.total))})
            continue
        setting = {"minPS" if family == "partialPeriodicPattern" else "minSup": max(2, int(s * n))}
        if family == "periodicFrequentPattern":
            setting["maxPer"] = max(2, int(draw(2e-3, 0.3) * description.last))
        elif family == "partialPeriodicPattern":
            setting["maxPer"] = max(1, int(draw(1e-4, 2e-2) * description.last))
        elif family == "correlatedPattern":
            setting["minAllConf"] = round(float(rng.uniform(0.1, 0.7)), 2)
        found.append(setting)
    return found


def runExperiments(databases, results, settings=4, timeout=60, memoryLimitMB=4000, jobs=2, seed=1, tasks=None,
                   options=None, report=None):
    """Run all algorithms on ``databases`` (see :func:`generateDatabases`) and append the records to ``results``.

    ``settings`` is the number of thresholds for a task on a database, ``jobs`` the number of runs at the same time.
    More jobs finish sooner but disturb the measured runtimes. Returns all records of the file.
    """
    from PAMI.agent._execute import run

    results = Path(results)
    earlier = [json.loads(line) for line in results.read_text().splitlines()] if results.exists() else []
    key = lambda r: json.dumps([r["database"], r["family"], r["output"], r["parameters"], r["algorithm"], r["options"]],
                               sort_keys=True)
    done, records, work = {key(r) for r in earlier}, earlier, []
    for position, spec in enumerate(databases):
        description = Description(spec["path"], spec["type"])
        for number, (family, output) in enumerate((tasks or TASKS)[spec["type"]]):
            rng = np.random.default_rng([seed, position, number])
            for parameters in thresholds(description, family, settings, rng):
                for algorithm, chosen in variants(family, output, parameters, options):
                    record = {"database": spec["name"], "family": family, "output": output, "parameters": parameters,
                              "features": description.features(parameters), "algorithm": algorithm, "options": chosen}
                    if key(record) not in done:
                        work.append((spec["path"], record))
    np.random.default_rng(seed).shuffle(work)              # so that a slow hour does not touch only one algorithm

    def one(task):
        path, record = task
        with tempfile.TemporaryDirectory() as folder:
            found = run(record["algorithm"], path, {**record["parameters"], **record["options"]},
                        Path(folder) / "patterns.jsonl", "\t", timeout, memoryLimitMB)
        return dict(record, limit=timeout, **{name: found.get(name) for name in
                                              ("status", "seconds", "peakMemoryMB", "patterns", "message")})

    with ThreadPoolExecutor(jobs) as pool, open(results, "a", encoding="utf-8") as file:
        for number, record in enumerate(pool.map(one, work), 1):
            file.write(json.dumps(record) + "\n")
            file.flush()
            records.append(record)
            if report:
                report(f"{number}/{len(work)} {record['database']} {label(record['algorithm'], record['options'])} "
                       f"{record['status']} {record['seconds']}")
    return records
