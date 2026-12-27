"""The questions of the benchmark of PAMI.assistant.

Derived from the evaluation queries of M. Palla's master thesis "Developing Conversational Pattern Mining using Large
Language Models" (https://github.com/pallamadhavi/madhaviMasterThesis, GPL-3.0, which the
derived questions keep and which Section 13 of the AGPL-3.0 allows to be combined with PAMI): ten questions on theory, on coding
with PAMI and on databases, each asked zero-shot, one-shot and few-shot, and the task of mining a given dataset with
FPGrowth from its response notebooks. The adaptations, so that every answer can be graded automatically on the
current PAMI:

- the example answers of the one-shot and few-shot prompts use the current interfaces of PAMI (for example
  ``python -m PAMI.frequentPattern.basic.Apriori inputFile outputFile minSup sep`` and RSFPGrowth's minSup and minRS);
- questions 7 to 11 name their input and output files, which the grader creates and inspects;
- question 10 drops the requirement "average transaction size of ~0.55", which contradicts its 5 to 15 items per
  transaction;
- the 5-point rubric of the thesis is replaced by checks that are run: an answer scores 5 times the fraction of its
  checks that pass.

A check is a tuple whose first element is its type:

- ``("mentions", regex, ...)``: the answer matches one of the regular expressions (case-insensitive);
- ``("utilityFormat",)``: the answer has a utility transaction ``items:total utility:utilities`` whose total is the
  sum of its utilities;
- ``("imports", module)``: the Python code of the answer imports module and its import statements run;
- ``("runs",)``: the Python code of the answer runs without error within the time limit;
- ``("file", name, test, arguments)``: after the code ran, the file exists and passes the test of
  :mod:`PAMI.assistant.benchmark._grading`;
- ``("command", regex)``: a line of the answer is a terminal command that matches the regular expression.
"""

CODE = " Give the Python code in one ```python block."

SAMPLE_TRANSACTIONS = "\n".join("\t".join(str(item) for item in row) for row in [
    (1, 2, 3, 5), (1, 2, 4), (2, 3, 5), (1, 2, 3, 5), (2, 5), (1, 3, 5), (1, 2, 3), (2, 3, 4, 5), (1, 2, 5),
    (2, 3, 5)]) + "\n"


def _dense():
    rows = ["TS,S1,S2,S3,S4"]
    values = [(10, 40, 35, 5), (50, 20, 36, 60), (30, 45, 10, 70), (55, 5, 40, 20), (12, 38, 65, 33),
              (70, 25, 15, 36), (8, 60, 37, 12), (41, 9, 50, 44)]
    rows += [f"{t + 1}," + ",".join(map(str, row)) for t, row in enumerate(values)]
    return "\n".join(rows) + "\n"


def _transactions(count, seed):
    import random
    generator = random.Random(seed)
    return "\n".join("\t".join(map(str, sorted(generator.sample(range(1, 51), generator.randint(3, 9)))))
                     for _ in range(count)) + "\n"


FIXTURES = {
    "sampleDB.txt": SAMPLE_TRANSACTIONS,
    "pollution.csv": _dense(),
    "Transactional_sample.csv": _transactions(300, 7),
}

TASKS = [
    {
        "id": "Q1-minRF", "area": "theory",
        "question": "What does minRF represent in coverage pattern mining?",
        "examples": [
            ("What does minSup mean in the Apriori algorithm from PAMI?",
             "minSup is the minimum support: the minimum number (or proportion) of transactions in which a pattern "
             "must occur to be frequent."),
            ("What does minConf represent in association rule generation in PAMI?",
             "minConf is the minimum confidence of a rule X => Y, the fraction of the transactions containing X that "
             "also contain Y; weaker rules are discarded."),
        ],
        "checks": [("mentions", r"relative\s+frequenc"),
                   ("mentions", r"fraction|proportion|percentage|ratio|divided by|relative to the (number|total)"),
                   ("mentions", r"transactions"),
                   ("mentions", r"\bitem")],
    },
    {
        "id": "Q2-utility", "area": "theory",
        "question": "Explain utility pattern mining and give me a sample of a utility transactional database and its "
                    "format.",
        "examples": [
            ("What does a utility transactional database contain?",
             "Each transaction lists items with their utilities; the utility of an item in a transaction is the "
             "product of its internal utility (quantity) and its external utility (unit profit)."),
            ("What is high-utility pattern mining in PAMI?",
             "It finds the itemsets whose utility, the sum of the utilities of their items in the transactions that "
             "contain them, is at least a user-specified minimum utility (minUtil)."),
        ],
        "checks": [("mentions", r"min\s*util|minimum utility"),
                   ("mentions", r"quantit|internal utility"),
                   ("mentions", r"profit|price|external utility"),
                   ("utilityFormat",)],
    },
    {
        "id": "Q3-separator", "area": "coding",
        "question": "Which parameter in the FPGrowth constructor of PAMI controls the input field separator, and how "
                    "is it set?",
        "examples": [
            ("Which parameter controls the minimum support in FPGrowth?",
             "minSup: an int is a number of transactions, a float in (0, 1] a fraction of the database."),
            ("What does the outFile argument of save() do in FPGrowth?",
             "It names the file into which save(outFile) writes the patterns that mine() found."),
        ],
        "checks": [("mentions", r"\bsep\b"),
                   ("mentions", r"\\t|\btab"),
                   ("mentions", r"sep\s*=\s*['\"]")],
    },
    {
        "id": "Q4-import", "area": "coding",
        "question": "What is the exact import path of the FPGrowth algorithm in PAMI, and how do you instantiate it?"
                    + CODE,
        "examples": [
            ("How do you import the Apriori algorithm of PAMI?",
             "```python\nfrom PAMI.frequentPattern.basic.Apriori import Apriori\nminer = Apriori('sampleDB.txt', "
             "minSup=3)\n```"),
            ("What is the import path of RPGrowth?",
             "```python\nfrom PAMI.recurringPattern.basic.RPGrowth import RPGrowth\n```"),
        ],
        "checks": [("imports", "PAMI.frequentPattern.basic.FPGrowth"),
                   ("mentions", r"FPGrowth\s*\(")],
    },
    {
        "id": "Q5-RSFPGrowth", "area": "coding",
        "question": "Write Python code that runs the RSFPGrowth algorithm of PAMI for relative frequent pattern "
                    "mining on sampleDB.txt with minSup = 3, minRS = 0.5 and a tab separator, and saves the patterns "
                    "to RSFP_results.txt." + CODE,
        "examples": [
            ("How do you run FPGrowth in PAMI?",
             "```python\nfrom PAMI.frequentPattern.basic.FPGrowth import FPGrowth\nminer = FPGrowth('sampleDB.txt', "
             "minSup=3, sep='\\t')\nminer.mine()\nprint(len(miner.getPatterns()))\nminer.save('patterns.txt')\n"
             "print(miner.getRuntime(), miner.getMemoryRSS())\n```"),
            ("How do you run HUFIM in PAMI?",
             "```python\nfrom PAMI.highUtilityFrequentPattern.basic.HUFIM import HUFIM\nminer = HUFIM('utility.txt', "
             "minUtil=35, minSup=2)\nminer.mine()\nminer.save('HUFIM_results.txt')\n```"),
        ],
        "checks": [("runs",), ("mentions", r"RSFPGrowth"), ("file", "RSFP_results.txt", "nonEmpty", {})],
    },
    {
        "id": "Q6-terminal", "area": "coding",
        "question": "How can you run the recurring pattern algorithm RPGrowth of PAMI in a terminal with a "
                    "tab-separated file?",
        "examples": [
            ("How do you run Apriori with a tab-separated file and a minimum support of 10 in a terminal?",
             "```bash\npython -m PAMI.frequentPattern.basic.Apriori transactions.txt patterns.txt 10 '\\t'\n```"),
            ("How do you run UPGrowth with a minimum utility of 35 in a terminal?",
             "```bash\npython -m PAMI.highUtilityPattern.basic.UPGrowth utility.txt patterns.txt 35 '\\t'\n```"),
        ],
        "checks": [("command", r"python3?\s+(-m\s+PAMI\.recurringPattern\.basic\.RPGrowth|\S*RPGrowth\.py)\s"),
                   ("command", r"RPGrowth\S*\s+\S+\s+\S+\s+\S+\s+\S+\s+\S+"),   # input, output, maxPer, minPS, minRec
                   ("mentions", r"maxPer"), ("mentions", r"minPS"), ("mentions", r"minRec")],
    },
    {
        "id": "Q7-sequential", "area": "database",
        "question": "Generate a synthetic sequential database with 1000 sequences using PAMI and save it as "
                    "Sequential1Database.csv." + CODE,
        "examples": [
            ("Create a synthetic sequential database with PAMI.",
             "```python\nfrom PAMI.extras.syntheticDataGenerator.SequentialDatabase import SequentialDatabase\n"
             "# databaseSize is the number of itemsets of all sequences together\n"
             "generator = SequentialDatabase(databaseSize=100, numItems=50, avgItemsPerPatterns=5, "
             "avgPatternsPerSequence=4)\ngenerator.create()\ngenerator.save('sequentialDatabase.csv')\n```"),
            ("How do you get the sequences that were generated?",
             "```python\nframe = generator.getTransactions()\n```"),
        ],
        "checks": [("runs",), ("file", "Sequential1Database.csv", "lines", {"count": 1000})],
    },
    {
        "id": "Q8-timeSeries", "area": "database",
        "question": "pollution.csv is a dense data frame whose index column is TS and whose other columns are "
                    "sensors. Convert it into a multiple time series database of the sensors with values of at least "
                    "35, in windows of 4 rows, and save it as multipleTimeSeries.txt." + CODE,
        "examples": [
            ("Convert a data frame into a transactional database.",
             "```python\nimport pandas as pd\nfrom PAMI.extras.convert.denseDF2DB import denseDF2DB\n"
             "frame = pd.read_csv('pollution.csv', index_col='TS')\n"
             "denseDF2DB(frame).convert2TransactionalDatabase('transactional.txt', '>=', 35)\n```"),
            ("Convert a data frame into a temporal database.",
             "```python\ndenseDF2DB(frame).convert2TemporalDatabase('temporal.txt', '>=', 35)\n```"),
        ],
        "checks": [("runs",), ("file", "multipleTimeSeries.txt", "multipleTimeSeries", {"interval": 4})],
    },
    {
        "id": "Q9-transactional", "area": "database",
        "question": "Generate a synthetic transactional database of 19987 transactions whose items are integers from "
                    "1 to 999, with 5 to 15 distinct items per transaction separated by tabs, and save it as "
                    "new_synth.txt." + CODE,
        "examples": [
            ("How do you create synthetic transactions with PAMI?",
             "```python\nfrom PAMI.extras.syntheticDataGenerator.TransactionalDatabase import TransactionalDatabase\n"
             "generator = TransactionalDatabase(databaseSize=1000, avgItemsPerTransaction=10, numItems=999)\n"
             "generator.create()\ngenerator.save('syn_db.txt')\n```"),
            ("How do you print the first 3 transactions of a file?",
             "```python\nwith open('syn_db.txt') as file:\n    for _ in range(3):\n        print(file.readline(), "
             "end='')\n```"),
        ],
        "checks": [("runs",), ("file", "new_synth.txt", "transactions",
                               {"count": 19987, "low": 1, "high": 999, "minLength": 5, "maxLength": 15})],
    },
    {
        "id": "Q10-transactionIds", "area": "database",
        "question": "Generate a synthetic transactional dataset of 19987 transactions saved as transactions_ids.txt: "
                    "each line starts with a unique transaction ID, a random integer from 1 to 99999, followed by "
                    "5 to 15 distinct item IDs, random integers from 1 to 999; all fields are separated by tabs."
                    + CODE,
        "examples": [
            ("Show the format of one line.", "```\n17203\t25\t163\t190\t581\t782\t890\t898\n```"),
        ],
        "checks": [("runs",), ("file", "transactions_ids.txt", "transactions",
                               {"count": 19987, "low": 1, "high": 999, "minLength": 5, "maxLength": 15,
                                "idColumn": (1, 99999)})],
    },
    {
        "id": "Q11-mineDataset", "area": "coding",
        "question": "Give me FPGrowth code using the PAMI library that extracts the frequent patterns of my "
                    "tab-separated transactional dataset Transactional_sample.csv at a minimum support of 30 "
                    "transactions and saves them to patterns.txt." + CODE,
        "examples": [
            ("How do you run Apriori in PAMI?",
             "```python\nfrom PAMI.frequentPattern.basic.Apriori import Apriori\nminer = Apriori('sampleDB.txt', "
             "minSup=3)\nminer.mine()\nminer.save('patterns.txt')\n```"),
        ],
        "checks": [("runs",), ("imports", "PAMI.frequentPattern.basic.FPGrowth"),
                   ("file", "patterns.txt", "frequentPatterns",
                    {"database": "Transactional_sample.csv", "minSup": 30})],
    },
]

STYLES = ("zero-shot", "one-shot", "few-shot")


def prompt(task, style):
    """The prompt of a task in a prompting style: no example, the first example, or all its examples."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}, not {style!r}.")
    examples = {"zero-shot": [], "one-shot": task["examples"][:1], "few-shot": task["examples"]}[style]
    shown = "".join(f"Example question: {question}\nExample answer: {answer}\n\n" for question, answer in examples)
    return shown + ("Question: " if shown else "") + task["question"]
