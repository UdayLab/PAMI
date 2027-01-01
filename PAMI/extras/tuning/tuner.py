"""Recommend an algorithm and its options for a task, from the runs on synthetic databases and those of the user.

Two steps, as in transfer learning:

1. for every algorithm with its options, an ensemble of randomised regression trees learns the runtime, the peak memory
   and the number of patterns from the features of a task (:data:`~PAMI.extras.tuning.experiments.FEATURES`); the
   records of the synthetic databases are delivered with PAMI (``knowledge.json``);
2. the runs of the user (:meth:`Tuner.record`) correct these predictions: the error of the first step in similar tasks
   is subtracted, and the speed of the user's computer is taken into account.

The tuner changes only how long a task takes, never its patterns. It chooses among algorithms that return the same
patterns, and among options that do not change them. Thresholds such as minSup decide which patterns the user gets, so
:meth:`Tuner.suggestMinSup` only suggests them. A task unlike all known ones is reported as not ``reliable``; measure the
algorithms on samples in this case, as PAMI.agent does.

>>> from PAMI.extras.tuning import Tuner                                                        # doctest: +SKIP
>>> Tuner().recommend("T10I4D100K.csv", "frequentPattern", {"minSup": 300})                     # doctest: +SKIP

.. code-block:: console

   $ python -m PAMI.extras.tuning recommend T10I4D100K.csv frequentPattern minSup=300
   $ python -m PAMI.extras.tuning generate databases --count 25 --maxTransactions 1000000 --maxItems 500
   $ python -m PAMI.extras.tuning run databases runs.jsonl --settings 4 --timeout 60 --jobs 2
   $ python -m PAMI.extras.tuning learn runs.jsonl knowledge.json
   $ python -m PAMI.extras.tuning evaluate runs.jsonl
"""

import argparse
import json
from pathlib import Path

import numpy as np

from PAMI.extras.tuning.experiments import FEATURES, Description, label

KNOWLEDGE = Path(__file__).with_name("knowledge.json")
KINDS = {"highUtilityPattern": "utility", "uncertainFrequentPattern": "uncertain", "fuzzyFrequentPattern": "fuzzy",
         "periodicFrequentPattern": "temporal", "partialPeriodicPattern": "temporal"}
TREES, LEAF, PENALTY = 60, 5, 3.0                          # a failed run counts as PENALTY times its time limit


def _grow(x, y, rng):
    """One extremely randomised tree: (feature, cut, left, right), or the mean of a leaf."""
    if len(y) < 2 * LEAF or np.ptp(y).max() < 1e-9:
        return y.mean(0)
    best = None
    for feature in rng.permutation(x.shape[1])[:max(4, x.shape[1] // 2)]:
        low, high = x[:, feature].min(), x[:, feature].max()
        if high - low < 1e-9:
            continue
        cut = rng.uniform(low, high)
        left = x[:, feature] <= cut
        if min(left.sum(), (~left).sum()) < LEAF:
            continue
        loss = y[left].var(0).sum() * left.sum() + y[~left].var(0).sum() * (~left).sum()
        if best is None or loss < best[0]:
            best = (loss, feature, cut, left)
    if best is None:
        return y.mean(0)
    _, feature, cut, left = best
    return feature, cut, _grow(x[left], y[left], rng), _grow(x[~left], y[~left], rng)


def _read(tree, row):
    while isinstance(tree, tuple):
        tree = tree[2] if row[tree[0]] <= tree[1] else tree[3]
    return tree


def _target(record):
    """log10 of the seconds, of the memory in MB and of the number of patterns; a failure counts as a slow run."""
    if record["status"] == "ok":
        return [np.log10(max(record["seconds"], 1e-2)), np.log10(max(record["peakMemoryMB"] or 1, 1)),
                np.log10(1 + (record["patterns"] or 0))]
    return [np.log10(PENALTY * record["limit"]), np.log10(max(record["peakMemoryMB"] or 1, 1)), np.nan]


class Tuner:
    """Predicts runtimes from the delivered knowledge, or from ``records``, and from the runs of the user.

    ``own`` is the file to which :meth:`record` appends the runs of the user; they stay on the user's computer.
    """

    def __init__(self, records=None, own=None, seed=1):
        if records is None:
            records = json.loads(KNOWLEDGE.read_text(encoding="utf-8"))["runs"]
        self.own, self.seed = Path(own) if own else None, seed
        lines = self.own.read_text(encoding="utf-8").splitlines() if self.own and self.own.exists() else []
        self.ownRecords, self.groups, self._models = [json.loads(line) for line in lines], {}, {}
        for record in records:
            if record["status"] != "error":                # an error says nothing about the runtime
                name = (record["family"], record["output"])
                variant = (record["algorithm"], json.dumps(record["options"], sort_keys=True))
                self.groups.setdefault(name, {}).setdefault(variant, []).append(record)

    def _model(self, task, variant):
        """The trees of an algorithm with its options, and the features on which they were grown."""
        if (task, variant) not in self._models:
            rows = self.groups[task][variant]
            x, y = np.array([r["features"] for r in rows]), np.array([_target(r) for r in rows], float)
            # a failed run does not tell the number of patterns; another algorithm may have counted them
            counts = {json.dumps([r["database"], r["parameters"]], sort_keys=True): r["patterns"]
                      for others in self.groups[task].values() for r in others if r["status"] == "ok"}
            for index in np.flatnonzero(np.isnan(y[:, 2])):
                known = counts.get(json.dumps([rows[index]["database"], rows[index]["parameters"]], sort_keys=True))
                y[index, 2] = np.log10(1 + known) if known is not None else 7.0
            rng = np.random.default_rng(self.seed)
            self._models[task, variant] = ([_grow(x, y, rng) for _ in range(TREES)], x)
        return self._models[task, variant]

    def _base(self, task, variant, row):
        return np.mean([_read(tree, row) for tree in self._model(task, variant)[0]], axis=0)

    def predict(self, family, output, features):
        """Predicted log10 of (seconds, memory, patterns) for every known algorithm with its options."""
        task, row, found = (family, output), np.array(features, float), {}
        scale = self._scale(task)
        own = [r for r in self.ownRecords if (r["family"], r["output"]) == task and r["status"] != "error"]
        errors = []                                        # (variant, similarity, error) of the user's runs
        for r in own:
            variant = (r["algorithm"], json.dumps(r["options"], sort_keys=True))
            if variant in self.groups.get(task, {}):
                error = np.nan_to_num(np.array(_target(r)) - self._base(task, variant, np.array(r["features"])))
                distance = np.mean(((np.array(r["features"]) - row) / scale) ** 2)
                errors.append((variant, np.exp(-2 * distance), error))
        for variant in self.groups.get(task, {}):
            y = self._base(task, variant, row)
            # the error shared by all algorithms: the computer and the kind of database; then that of this algorithm
            shared = sum((w * e for _, w, e in errors), np.zeros(3)) / (1 + sum(w for _, w, _ in errors))
            mine = [(w, e - shared) for v, w, e in errors if v == variant]
            special = sum((w * e for w, e in mine), np.zeros(3)) / (0.5 + sum(w for w, _ in mine))
            found[variant] = y + shared + special
        return found

    def _scale(self, task):
        rows = np.array([r["features"] for rs in self.groups.get(task, {}).values() for r in rs])
        return np.maximum(rows.std(0), 0.05) if len(rows) else np.ones(len(FEATURES))

    def outside(self, family, output, features):
        """The names of the features that lie clearly outside all known tasks of this family."""
        task = (family, output)
        rows = [r["features"] for rs in self.groups.get(task, {}).values() for r in rs]
        rows += [r["features"] for r in self.ownRecords if (r["family"], r["output"]) == task]
        if not rows:
            return list(FEATURES)
        rows, row = np.array(rows), np.array(features)
        margin = 0.1 * np.ptp(rows, axis=0) + 1e-6
        far = (row < rows.min(0) - margin) | (row > rows.max(0) + margin)
        return [name for name, out in zip(FEATURES, far) if out]

    def recommend(self, database, family, parameters, output="all", sep="\t", memoryLimitMB=None, description=None):
        """Rank the algorithms and their options for a task.

        Returns a dict with the ``ranking`` (algorithm, options, predicted seconds, memory and number of patterns, the
        fastest first; those predicted to exceed ``memoryLimitMB`` last), ``reliable``, ``outside`` (the features
        unlike all known tasks) and ``reason``, a sentence for the user or for a language model.
        """
        if not self.groups.get((family, output)):
            return {"ranking": [], "reliable": False, "outside": list(FEATURES), "features": None,
                    "reason": f"The tuner has no runs for {output} patterns of {family}."}
        description = description or Description(database, KINDS.get(family, "transactional"), sep)
        features = description.features(parameters)
        ranking = [{"algorithm": a, "options": json.loads(o), "seconds": float(10 ** y[0]),
                    "peakMemoryMB": float(10 ** y[1]), "patterns": int(10 ** y[2])}
                   for (a, o), y in self.predict(family, output, features).items()]
        over = lambda r: memoryLimitMB is not None and r["peakMemoryMB"] > memoryLimitMB
        ranking.sort(key=lambda r: (over(r), r["seconds"]))
        outside = self.outside(family, output, features)
        first, last = ranking[0], ranking[-1]
        reason = (f"{label(first['algorithm'], first['options'])} is predicted to need about {first['seconds']:.2g} s, "
                  f"and {label(last['algorithm'], last['options'])} about {last['seconds']:.2g} s.")
        if outside:
            reason += (f" The prediction is not reliable, because this task is unlike the known ones in "
                       f"{', '.join(outside)}; compare the algorithms on a sample.")
        return {"ranking": ranking, "reliable": not outside, "outside": outside, "features": features, "reason": reason}

    def suggestMinSup(self, database, family="frequentPattern", parameters=None, output="all", target=(100, 10000),
                      sep="\t"):
        """Supports predicted to give a number of patterns within ``target``; a suggestion, which the user decides on."""
        kind = KINDS.get(family, "transactional")
        description, found = Description(database, kind, sep), []
        for share in np.geomspace(0.9, max(2 / description.transactions, 1e-4), 40):
            setting = {**(parameters or {}), "minSup": max(2, int(share * description.transactions))}
            features = description.features(setting)
            guesses = [y[2] for y in self.predict(family, output, features).values()]
            count = int(10 ** float(np.median(guesses))) if guesses else None
            if count is not None and target[0] <= count <= target[1] and not self.outside(family, output, features):
                found.append({"minSup": setting["minSup"], "patterns": count})
        return found

    def record(self, database, family, parameters, algorithm, options, result, output="all", limit=300, sep="\t",
               features=None):
        """Remember a run of the user (``result`` of ``PAMI.agent._execute.run``), so that later predictions use it."""
        features = features or Description(database, KINDS.get(family, "transactional"), sep).features(parameters)
        record = {"database": Path(str(database)).name, "family": family, "output": output, "parameters": parameters,
                  "features": features, "algorithm": algorithm, "options": options, "limit": limit,
                  **{name: result.get(name) for name in ("status", "seconds", "peakMemoryMB", "patterns")}}
        self.ownRecords.append(record)
        if self.own:
            self.own.parent.mkdir(parents=True, exist_ok=True)
            with open(self.own, "a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
        return record


def compare(tuner, records):
    """Compare the choices of ``tuner`` with the measured runs ``records`` of other databases, task by task."""
    tasks, rows = {}, []
    for r in records:
        if r["status"] != "error":
            key = json.dumps([r["database"], r["family"], r["output"], r["parameters"]], sort_keys=True)
            tasks.setdefault(key, []).append(r)
    for key, runs in sorted(tasks.items()):
        ok = [r for r in runs if r["status"] == "ok"]
        if len(runs) < 2 or not ok:
            continue
        cost = {(r["algorithm"], json.dumps(r["options"], sort_keys=True)):
                max(r["seconds"], 0.01) if r["status"] == "ok" else PENALTY * r["limit"] for r in runs}
        r = runs[0]
        guess = {v: y for v, y in tuner.predict(r["family"], r["output"], r["features"]).items() if v in cost}
        if not guess:
            continue
        chosen = min(guess, key=lambda v: guess[v][0])
        rows.append({"database": r["database"], "family": r["family"], "output": r["output"],
                     "parameters": r["parameters"], "chosen": label(chosen[0], json.loads(chosen[1])),
                     "best": min(cost.values()), "tuner": cost[chosen], "random": float(np.mean(list(cost.values()))),
                     "worst": max(cost.values()), "finished": cost[chosen] < PENALTY * r["limit"],
                     "reliable": not tuner.outside(r["family"], r["output"], r["features"]), "costs":
                     {label(a, json.loads(o)): c for (a, o), c in cost.items()}})
    # the best single algorithm of a family, chosen with the knowledge of the tuner and not with the tested runs
    for row in rows:
        group = tuner.groups[row["family"], row["output"]]
        fixed = {label(a, json.loads(o)): np.mean([_target(r)[0] for r in rs]) for (a, o), rs in group.items()}
        row["fixed"] = row["costs"][min((v for v in row["costs"] if v in fixed), key=fixed.get)]
    return rows


def evaluate(records):
    """Leave one database out: recommend for every database with the runs on the others only."""
    rows = []
    for name in sorted({r["database"] for r in records}):
        tuner = Tuner([r for r in records if r["database"] != name])
        rows += compare(tuner, [r for r in records if r["database"] == name])
    return rows


def summarise(rows):
    """Total seconds and the geometric mean of the slowdown against the fastest algorithm, for every strategy."""
    return {name: {"seconds": round(sum(r[name] for r in rows), 1),
                   "slowdown": round(float(np.exp(np.mean([np.log(r[name] / r["best"]) for r in rows]))), 3)}
            for name in ("best", "tuner", "fixed", "random", "worst")} if rows else {}


def learn(records, path):
    """Write the records, without the messages, as the knowledge of a tuner."""
    names = ("database", "family", "output", "parameters", "features", "algorithm", "options", "limit", "status",
             "seconds", "peakMemoryMB", "patterns")
    runs = [{name: r[name] for name in names} for r in records if r["status"] != "error"]
    Path(path).write_text("{\"features\": " + json.dumps(FEATURES) + ",\n\"runs\": [\n"
                          + ",\n".join(json.dumps(r) for r in runs) + "\n]}\n", encoding="utf-8")
    return len(runs)


def main(arguments=None):
    """The command line: generate, run, learn, evaluate and recommend."""
    from PAMI.extras.tuning.databases import TYPES, generateDatabases
    from PAMI.extras.tuning.experiments import runExperiments

    parser = argparse.ArgumentParser(prog="python -m PAMI.extras.tuning", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    new = commands.add_parser("generate", help="create random synthetic databases")
    new.add_argument("folder")
    new.add_argument("--types", nargs="+", default=TYPES, choices=TYPES)
    for name, value in (("count", 25), ("minTransactions", 1000), ("maxTransactions", 1_000_000), ("minItems", 20),
                        ("maxItems", 500), ("seed", 1)):
        new.add_argument(f"--{name}", type=int, default=value)
    series = commands.add_parser("run", help="run the algorithms on the databases and record the results")
    series.add_argument("folder")
    series.add_argument("results")
    for name, value in (("settings", 4), ("timeout", 60), ("memoryLimitMB", 4000), ("jobs", 2), ("seed", 1)):
        series.add_argument(f"--{name}", type=int, default=value)
    store = commands.add_parser("learn", help="turn the records into the knowledge of the tuner")
    store.add_argument("results")
    store.add_argument("knowledge")
    check = commands.add_parser("evaluate", help="test the tuner on databases that it has not seen")
    check.add_argument("results")
    ask = commands.add_parser("recommend", help="rank the algorithms for a database")
    ask.add_argument("database")
    ask.add_argument("family")
    ask.add_argument("parameters", nargs="+", help="such as minSup=0.01")
    ask.add_argument("--output", default="all")
    ask.add_argument("--sep", default="\t")
    ask.add_argument("--own", help="the file with your own earlier runs")
    given = vars(parser.parse_args(arguments))
    command = given.pop("command")
    read = lambda path: [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    if command == "generate":
        for spec in generateDatabases(**given):
            print(spec["name"], spec["transactions"], "transactions", spec["items"], "items")
    elif command == "run":
        databases = json.loads((Path(given.pop("folder")) / "databases.json").read_text())
        runExperiments(databases, report=lambda text: print(text, flush=True), **given)
    elif command == "learn":
        print(learn(read(given["results"]), given["knowledge"]), "runs stored")
    elif command == "evaluate":
        print(json.dumps(summarise(evaluate(read(given["results"]))), indent=1))
    else:
        pairs = dict(pair.split("=", 1) for pair in given.pop("parameters"))
        values = {name: float(v) if "." in v or "e" in v.lower() else int(v) for name, v in pairs.items()}
        found = Tuner(own=given.pop("own")).recommend(given.pop("database"), given.pop("family"), values, **given)
        for row in found["ranking"]:
            print(f"{label(row['algorithm'], row['options']):36s} {row['seconds']:9.2f} s {row['peakMemoryMB']:8.0f} MB")
        print(found["reason"])
