"""What a message of the user asks for, and whether the answer gives it.

A small model often misreads a message: it asks for a file although the message holds the numbers, or explains what it cannot
do although a program is wanted. Before the answer, :func:`read` therefore lets the model name the *kind* of the message and
its *parts*, everything that the answer must contain, and software checks this reading. :func:`lookup` then finds the facts for
it in the documentation; this is not left to the model. After the answer, :func:`problems` compares the draft with the parts,
and with the names that PAMI really has, so that the model can correct it once.

If the reading fails, the turn goes on without it."""

import ast
import difflib
import inspect
import json
import math
import operator
import re
from functools import lru_cache
from pathlib import Path

from PAMI._families import DATABASES, FAMILIES

_THESE = re.compile(r"\b(these|those|my|found) (\w+ )?(patterns?|results?|rules?|itemsets?|sequences?)\b|\bthis (pattern|result|rule|run)\b"
                    r"|(この|これらの|その)(パターン|結果|ルール)", re.I)
ENABLED = True                                                          # False: the chat as it was without this step
KINDS = {
    "explain": "a question on pattern mining: a concept, a definition, a comparison, a method, a paper, a design or a plan",
    "lookup": "a question on a fact of PAMI: a name, a class, a module, a method, a parameter, a format, a dataset, the licence",
    "calculate": "the message itself holds the values, and a result is to be computed from them",
    "code": "the user wants a program, code or a command to copy",
    "data": "PAMI is to work on a file or dataset of the user, or on a result of this chat: examine, prepare, mine, show or explain "
            "patterns; also every question on the documents that the user has added",
    "teach": "the user wants a lesson, a quiz or an exercise, or asks about an open one",
    "talk": "a greeting, thanks, a wish on how to answer, something to remember, or a matter that has nothing to do with this",
}
_READ = """You read a message that a user sent to the assistant of PAMI, a Python library for pattern mining. Do not answer it. \
Say what it asks for, as JSON:
{"kind": "...", "parts": ["...", "..."], "search": ["...", "..."], "family": "..."}
kind is one of:
%s
A message that describes a request in quotation marks, or a situation, and asks which family, algorithm, information or steps \
an assistant should take, is "lookup" or "explain", not "data". A message with "write a program" or "write code" is "code", also if it describes \
data. A message with all the numbers is "calculate", also if it speaks of sales or sensors.
parts: every single thing that the answer must contain, one to eight short phrases in the words of the message. Include \
each question, each requested name, value, reason and step, and each condition that the answer must respect.
search: one to three queries in English for the documentation of PAMI, each of two to six words. For a calculation, search for \
the definition of the measure.
family: the kind of pattern that the message is about, also if it only describes it, such as highUtilityPattern for a profit or \
revenue to reach, or null if it is about none or about all of them. One of: %s.
%s
MESSAGE
%s

Reply with the JSON object only.""" % ("\n".join(f"- {name}: {text}" for name, text in KINDS.items()), ", ".join(FAMILIES), "%s", "%s")

_HOW = {
    "explain": "Answer it now from your knowledge of pattern mining and from the facts below. It needs no dataset: do not ask for one, and "
               "propose no run. Use the established technical terms, the names of the measures and thresholds, and exact conditions. If a "
               "part is about a request or a dataset that is only described, say what should be done, with the family, the algorithm, the "
               "format of the database and the thresholds by name, which information is missing, and, if the data do not fit, the nearest thing "
               "that does.",
    "lookup": "Answer it now from the facts below. It needs no dataset: do not ask for one. Copy names exactly; if a method is asked for, name the method; give the family as its "
              "identifier, such as frequentPattern, and a module with its full path, such as PAMI.frequentPattern.basic.FPGrowth. If the "
              "facts do not hold the answer, search the documentation once more with other words. Say that PAMI lacks something only if "
              "the facts say so, and then name the nearest thing that it has; otherwise say that you did not find it.",
    "calculate": "All values are in the message: do not ask for a dataset, and propose no run. Take the formula from the definition of the "
                 "measure in the facts, put the values in, compute it with the tool calculate, and end with the result. If a decision is asked "
                 "for as well, give it; if an algorithm is asked for, name one of the modules below and not only the kind of pattern.",
    "code": "Write the complete program or command in your answer, for the user to copy; you do not have to run it, and no file has to be "
            "added to the chat. Do not propose a run. Use PAMI for what PAMI does, with exactly the imports, parameters and methods of the "
            "facts below, and do everything that the parts say. If data are to be generated, let the program generate them. If patterns are "
            "asked for, the program must really mine them with an algorithm for that kind of pattern, and not only print what could be done; "
            "if not, leave mining out. End with saving the result.",
}
# a request to work on data, in a chat that has none
_MISSING = ("The chat has no dataset, document or result yet. If the message holds the data itself, or names a web address or a dataset of "
            "PAMI, go on with the tools. Otherwise ask in one message for everything that is missing: the file, what a line of it holds "
            "(transactions, or also timestamps, places, quantities and profits, probabilities, sequences), the separator, and which patterns "
            "are of interest with their thresholds, such as minSup, maxPer or minUtil. Offer to propose the thresholds yourself.")
_FORMULAS = {
    "utility": "If quantities (internal utilities) and unit profits (external utilities) are given, the utility of an item in a transaction "
               "is its quantity there times its unit profit; the utilities of all items are added, over all transactions that hold the "
               "whole pattern.",
}
_CHECK = """A user sent a message to the assistant of PAMI, a Python library for pattern mining, and the assistant has drafted an \
answer. Find only serious faults of the draft: a part of the message that it leaves out, a statement that contradicts the facts, \
a wrong calculation, or a refusal or a question back although the message can be answered. Missing details that nobody asked \
for, style and length are no faults.

MESSAGE
%s

PARTS THAT THE ANSWER MUST CONTAIN
%s

FACTS FROM THE DOCUMENTATION OF PAMI
%s

DRAFT
%s

Reply with a JSON object only: {"faults": ["..."]}, with an empty list if there is none. Name at most three faults, each in one \
short sentence. Do not list what is right, and do not argue."""
_LOOKED_UP = 9000
LONGEST = 3000                                                          # characters of a reading or a check; a small model may never end
_SKIPPED = {"See Also", "References", "Attributes"}


# ---- 1. the intent

def _object(text):
    """The first JSON object in the reply of a model."""
    start = text.find("{")
    while start >= 0:
        try:
            found, _ = json.JSONDecoder().raw_decode(text[start:])
        except ValueError:
            start = text.find("{", start + 1)
            continue
        return found if isinstance(found, dict) else {}
    return {}


def _texts(value, most, longest):
    return [" ".join(item.split())[:longest] for item in value if isinstance(item, str) and item.strip()][:most] \
        if isinstance(value, list) else []


def read(ask, text, datasets=(), earlier="", documents=(), runs=()):
    """What the message asks for: ``{"kind", "parts", "search", "family"}``, or None if it could not be read.

    ``ask`` sends one prompt to the model and returns its text; ``datasets``, ``documents`` and ``runs`` name those of the chat, and
    ``earlier`` is the end of the conversation so far."""
    known = ("Datasets of this chat: " + ", ".join(datasets) + ". A question on what is in the data, such as which things occur often, "
             "together or regularly, is of the kind data, also if it does not name a dataset." if datasets else "The user has added no dataset to this chat.") + (
        "\nDocuments of this chat: " + ", ".join(documents) if documents else "") + (
        "\nResults of this chat: " + ", ".join(runs) + ". A question on patterns, items or combinations is about them, and of the "
        "kind data, unless it asks for a definition." if runs else "") + (
        f"\nThe conversation before, which the message may continue:\n{earlier}" if earlier else "")
    found = _object(ask(_READ % (known, text)))
    if found.get("kind") not in KINDS:
        return None
    reading = {"kind": found["kind"], "parts": _texts(found.get("parts"), 8, 300), "search": _texts(found.get("search"), 3, 120),
               "family": next((name for name in FAMILIES if name == found.get("family")), None)}
    # software: a message that wants code is about code, and one without a dataset or a file cannot be about data
    if reading["kind"] == "data" and not datasets and re.search(r"\b(write|give|show)\b[^.?!]{0,60}\b(code|program|script|command)\b", text, re.I):
        reading["kind"] = "code"
    if reading["kind"] == "code" and datasets and not re.search(r"\b(code|programs?|scripts?|commands?|python|function|notebook|terminal|shell)\b"
                                                                r"|コード|プログラム", text, re.I):
        reading["kind"] = "data"                                       # "run it again with a minSup of 5"
    if reading["kind"] in ("explain", "lookup") and runs and _THESE.search(text):
        reading["kind"] = "data"                                       # "do these patterns hold in the whole period?"
    return reading


# ---- 2. the facts

def _plain(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


@lru_cache(maxsize=1)
def _names():
    """``{plain name: (kind, name)}`` of the families, and of the modules and classes of PAMI."""
    from PAMI.assistant._knowledge import index

    found = {}
    for item in index().items:
        if item.source.startswith("PAMI.") and item.source.count(".") >= 3:
            *path, module, name = item.source.split(".")
            found.setdefault(_plain(name), ("class", item.source))
            found.setdefault(_plain(module), ("class", item.source))
    found.update({_plain(name): ("family", name) for name in FAMILIES})
    return found


def _card(family):
    """A family in a few lines: its identifier, definition, database and modules."""
    from PAMI.agent._registry import registry

    title, database, definition = FAMILIES[family]
    entries = sorted((entry for entry in registry().values() if entry["family"] == family),
                     key=lambda entry: (".basic." not in entry["id"], entry["id"]))
    modules = [f"{entry['id'].rsplit('.', 1)[0]}({', '.join(item['name'] for item in entry['parameters'] if item.get('required'))})"
               for entry in entries]
    return (f"Family {family} ({title}). {definition} {_FORMULAS.get(database, '')} It reads {DATABASES[database][0].lower()}. Its modules with their required "
            f"parameters after the input file: {'; '.join(modules[:12])}.")


def named(text):
    """``(families, classes, unknown)`` that the message names. ``unknown`` are names in the style of PAMI that it does not have."""
    names, families, classes, unknown = _names(), [], [], []
    plain = _plain(text)
    longest = sorted((name for name, (kind, _) in names.items() if kind == "family" and (name in plain or name + "s" in plain)),
                     key=len, reverse=True)
    for name in longest:                                               # not frequentPattern inside fuzzyFrequentPattern
        if any(name in other for other in map(_plain, families)):
            continue
        families.append(names[name][1])
    for word in dict.fromkeys(re.findall(r"[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)*", text)):
        last = word.rsplit(".", 1)[-1]
        kind, name = names.get(_plain(last), (None, None))
        if kind == "class" and (last[0].isupper() or re.search(r"[a-z][A-Z]", last)) and len(last) > 3:
            classes.append(name)
        elif kind is None and re.search(rf"['\"`‘“]{re.escape(word)}['\"`’”]\s+(?:family|tasks?|patterns?|algorithm|class|module)", text) \
                and re.search(r"[a-z][A-Z]", last):
            unknown.append(last)
    return families[:3], list(dict.fromkeys(classes))[:4], unknown[:2]


# the packages of helper classes, and the words of a message that call for them
_HELPERS = {"syntheticDataGenerator": r"synthetic|generat\w+|simulat\w+|合成", "convert": r"convert\w*|parquet|data ?frame|df2db|transform\w*|変換",
            "dbStats": r"stat\w*|profil\w*|sparsity|density|inspect\w*|統計", "visualize": r"visuali\w+|plot\w*|draw\w*|show\w*|可視化",
            "neighbours": r"neighbou?r\w*|spatial|distance|euclidean|geo\w+|近傍", "fuzzyTransformation": r"fuzzy|fuzzif\w+|membership"}


def _helpers(text):
    """The helper classes that a message calls for: ``(list of their names, sources of the best ones)``."""
    from PAMI.assistant._knowledge import index, tokens

    lines, best, words = [], [], set(tokens(text))
    words |= {word.rstrip("s") for word in words}
    for package, pattern in _HELPERS.items():
        if not re.search(rf"\b(?:{pattern})", text, re.I):
            continue
        # the classes with the names generate... and create... are earlier versions of the others
        sources = sorted({item.source for item in index().items if item.section == "Methods" and item.source.startswith(
            f"PAMI.extras.{package}.") and not re.match(r"generate|create", item.source.rsplit(".", 1)[-1])})
        if not sources:
            continue
        lines.append(f"PAMI.extras.{package} has the modules " + ", ".join(source.rsplit(".", 2)[-2] for source in sources) + ".")

        def fits(source):
            parts = {part for part in tokens(source.rsplit(".", 1)[-1]) if part != _plain(source.rsplit(".", 1)[-1])} or {
                _plain(source.rsplit(".", 1)[-1])}
            return len(parts & words) - 0.6 * len(parts - words)
        ranked = sorted(sources, key=fits, reverse=True)
        usual = [source for source in sources if source.endswith(".TransactionalDatabase")]
        best += ranked[:1] if fits(ranked[0]) > -1 else usual or ranked[:1]
    return lines, best


def lookup(reading, text):
    """The facts for a message, as text: cards of the families that it names, and the best passages of the documentation."""
    from PAMI.assistant._knowledge import index

    families, classes, unknown = named(text)
    found, taken, documentation = [], set(), index()
    for name in unknown:
        near = difflib.get_close_matches(_plain(name), [_plain(family) for family in FAMILIES], 3, 0.6)
        near = [family for family in FAMILIES if _plain(family) in near]
        found.append(f"PAMI has no family, module or class with the name {name}." + (
            " The nearest families are:" if near else ""))
        found += [_card(family) for family in near[:2]]
    if not families and not classes and reading.get("family"):
        families = [reading["family"]]
    if not families and reading["kind"] in ("calculate", "explain", "lookup"):
        # the family that the best passages are about, if they agree
        about = [item.source.split(".")[1] for query in (reading["search"] or [text[:400]]) for item in documentation.search(query, k=4)
                 if item.source.startswith("PAMI.") and item.source.split(".")[1] in FAMILIES]
        families = [name for name in dict.fromkeys(about) if about.count(name) >= 2][:1]
    found += [_card(family) for family in families]
    lines, helpers = _helpers(" ".join([text, *reading["search"]]))
    found += lines

    def add(item):
        key = (item.source, item.section, item.text[:80])
        if key not in taken and item.section not in _SKIPPED:
            taken.add(key)
            text = re.sub(r"(?m)^\s*(?::(?:link|link-type|img-\w+|gutter|class-\w+):.*|\.\. grid::.*)\n", "", item.text)   # layout only
            text = re.sub(r"(?m)^\s*\.\. grid-item-card::", "-", text)
            length = 2800 if item.section == "Methods" else 1400
            found.append(f"[{item.source}, {item.section}] {text[:length]}")

    wanted = ("Summary", "Methods", "Parameters", "Examples") if reading["kind"] == "code" else ("Summary", "Methods", "Parameters")
    for source in classes:
        for item in documentation.items:
            if item.source == source and item.section in wanted:
                add(item)
    queries = [*reading["search"], text[:400]]
    ranked = [[item for item in documentation.search(query, k=8) if item.section not in _SKIPPED] for query in queries]
    for source in helpers:
        for item in documentation.items:
            if item.source == source and item.section in ("Methods", "Summary", "Parameters"):
                add(item)
    if classes and re.search(r"\b(terminal|command|python -m|shell|bash)\b", text, re.I):
        from PAMI.assistant._tools import usage

        said = usage(classes[0])
        found.append(f"What python -m {said['module']} prints without arguments:\n{said.get('output', '')[-1500:]}")
    for place in range(4):
        for items in ranked:
            if place < len(items) and not re.match(r"generate|create", items[place].source.rsplit(".", 1)[-1]):
                add(items[place])
    text, kept = "", []
    for part in found:
        if len(text) + len(part) > _LOOKED_UP:
            continue
        kept.append(part)
        text = "\n\n".join(kept)
    return text


def note(reading, facts, work=False):
    """What the model reads with the message; ``work`` says that the chat has datasets, documents or results."""
    if reading["kind"] == "data":
        return f"[PAMI note: {_MISSING}\nEnd of the note]\n\n"
    parts = "\n".join(f"- {part}" for part in reading["parts"])
    return (f"[PAMI note: how this message was read. It is of the kind {reading['kind']}: {KINDS[reading['kind']]}."
            + (f"\nThe answer must contain:\n{parts}" if parts else "") + f"\n{_HOW[reading['kind']]}"
            + ("\nIf the message is about a dataset, a document or a result of this chat after all, this note is mistaken: use the "
               "tools for them, and take every number from them." if work else "")
            + (f"\nFacts from the documentation of PAMI:\n{facts}" if facts else "") + "\nEnd of the note]\n\n")


# ---- 3. the answer

def _classOf(module, name):
    """A class of PAMI, or None if it cannot be loaded here, such as a miner for a GPU."""
    import importlib

    if module.split(".")[1:2] not in [[name] for name in (*FAMILIES, "extras")]:
        return None
    try:
        loaded = importlib.import_module(module)
    except (Exception, SystemExit):                                    # noqa: BLE001 - whatever a module does without its packages
        return None
    found = getattr(loaded, name, None)
    return found if inspect.isclass(found) else getattr(found, name, None) if inspect.ismodule(found) else None


def codeFaults(text):
    """What cannot work in the Python code of an answer: its syntax, and the imports, arguments and methods of PAMI. The code is
    only read and never executed."""
    faults = []
    for code in re.findall(r"```(?:python|py)\s*\n(.*?)(?:```|\Z)", text, re.S | re.I):
        try:
            tree = ast.parse(code)
        except SyntaxError as error:
            faults.append(f"the code has a syntax error in line {error.lineno}: {error.msg}")
            continue
        names, modules, objects = {}, {}, {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "PAMI":
                for alias in node.names:
                    found = _classOf(node.module, alias.name)
                    if found is not None:
                        names[alias.asname or alias.name] = found
                    modules[alias.asname or alias.name] = f"{node.module}.{alias.name}"
            elif isinstance(node, ast.Import):
                modules.update({alias.asname: alias.name for alias in node.names if alias.asname and alias.name.startswith("PAMI.")})

        def made(call):
            """The class of PAMI that a call makes an object of."""
            function = call.func
            if isinstance(function, ast.Name):
                return None if modules.get(function.id, "").endswith(f".{function.id}") and function.id not in names else names.get(function.id)
            if isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name) and function.value.id in modules:
                return _classOf(modules[function.value.id], function.attr)
            return None
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (kind := made(node)) is not None:
                try:
                    allowed = inspect.signature(kind).parameters
                except (TypeError, ValueError):
                    continue
                wrong = [item.arg for item in node.keywords if item.arg and item.arg not in allowed]
                if wrong and not any(item.kind == item.VAR_KEYWORD for item in allowed.values()):
                    faults.append(f"{kind.__name__} has no parameter {', '.join(wrong)}; its parameters are {', '.join(allowed)}")
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and isinstance(node.targets[0], ast.Name):
                objects.setdefault(node.targets[0].id, set()).add(made(node.value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                kinds = objects.get(node.func.value.id, {None})
                if len(kinds) == 1 and None not in kinds and not hasattr(kind := next(iter(kinds)), node.func.attr):
                    methods = [name for name, _ in inspect.getmembers(kind, callable) if not name.startswith("_")]
                    faults.append(f"{kind.__name__} has no method {node.func.attr}; its methods are {', '.join(methods[:30])}")
    return list(dict.fromkeys(faults))[:5]


def wrongNames(text):
    """The paths of PAMI in an answer that do not exist, each with the right one if there is one."""
    from PAMI.assistant._knowledge import index

    root, wrong = Path(__file__).resolve().parents[1], []
    sources = {item.source for item in index().items if item.source.startswith("PAMI.") and item.source.count(".") >= 3}
    for path in dict.fromkeys(re.findall(r"\bPAMI(?:\.[A-Za-z_][A-Za-z0-9_]*)+", text)):
        parts = path.split(".")[1:]
        at = 0
        while at < len(parts) and (root.joinpath(*parts[:at + 1]).is_dir() or root.joinpath(*parts[:at + 1]).with_suffix(".py").exists()):
            at += 1
        if at == len(parts) or at and root.joinpath(*parts[:at]).with_suffix(".py").exists() or at == 0 and parts[0] == "__version__":
            continue
        near = sorted({source.rsplit(".", 1)[0] for source in sources if _plain(source.rsplit(".", 1)[-1]) in (
            _plain(parts[-1]), _plain(parts[-2]) if len(parts) > 1 else "")}, key=len)
        wrong.append(f"{path} does not exist" + (f"; the module is {near[0]}" if near else ""))
    return wrong[:5]


def problems(ask, reading, message, facts, draft):
    """The faults of a draft: names that PAMI does not have, and what the model finds when it compares the draft with the parts."""
    faults = wrongNames(draft) + codeFaults(draft)
    found = _object(ask(_CHECK % (message, "\n".join(f"- {part}" for part in reading["parts"]) or "- an answer to the message",
                                  facts or "(none)", draft[:12000])))
    # a small model also lists what it has found to be right
    fine = re.compile(r"\bno (?:serious |real )?(?:faults?|errors?|problems?)\b|\bis (?:correct|acceptable|not a fault)\b|\bnot a (?:factual )?"
                      r"(?:fault|error)\b", re.I)
    return faults + [fault for fault in _texts(found.get("faults"), 5, 400) if not fine.search(fault)]


def request(faults):
    """The message with which the model corrects its draft."""
    return ("[PAMI note: a check of this draft found:\n" + "\n".join(f"- {fault}" for fault in faults) + "\nWrite the whole answer again "
            "for the user, with what is right corrected and what was good kept. If a finding is mistaken, keep your statement. The user has "
            "not seen the draft: do not apologise, and do not mention it, the check or this note.]")


# ---- the tool calculate

_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Mod: operator.mod,
              ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos}
_COMPARED = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Eq: operator.eq,
             ast.NotEq: operator.ne}
_FUNCTIONS = {"min": min, "max": max, "sum": sum, "abs": abs, "round": round, "len": len, "sorted": sorted, "sqrt": math.sqrt,
              "log": math.log, "log2": math.log2, "ceil": math.ceil, "floor": math.floor, "comb": math.comb}
_LARGEST = 10 ** 300


def calculate(expression):
    """The value of an arithmetic expression with numbers, lists, comparisons and a few functions; nothing else is executed.

    Raises
    ------
    ValueError
        If it holds anything else, or has no value.
    """
    if len(expression) > 2000:
        raise ValueError("the expression is too long; compute it in steps")

    def value(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            result = node.value
        elif isinstance(node, (ast.List, ast.Tuple)):
            return [value(item) for item in node.elts]
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            result = _OPERATORS[type(node.op)](value(node.operand))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            base, power = value(node.left), value(node.right)
            if abs(power) > 1000 or abs(base) > 10 ** 6:
                raise ValueError("the power is too large")
            result = base ** power
        elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = value(node.left), value(node.right)
            if isinstance(left, list) or isinstance(right, list):
                raise ValueError("lists are only for functions such as sum")
            result = _OPERATORS[type(node.op)](left, right)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARED:
            return _COMPARED[type(node.ops[0])](value(node.left), value(node.comparators[0]))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and not node.keywords:
            arguments = [value(item) for item in node.args]
            if node.func.id == "comb" and max(arguments) > 1000:
                raise ValueError("the numbers are too large")
            result = _FUNCTIONS[node.func.id](*arguments)
        else:
            raise ValueError("only numbers, + - * / // % **, comparisons, lists and " + ", ".join(_FUNCTIONS) + " are possible")
        if isinstance(result, complex) or isinstance(result, (int, float)) and abs(result) > _LARGEST:
            raise ValueError("the result is too large or no real number")
        return result

    try:
        result = value(ast.parse(expression.strip(), mode="eval").body)
    except (SyntaxError, TypeError, ArithmeticError, RecursionError) as error:
        raise ValueError(f"it cannot be computed: {error}") from None
    return float(f"{result:.12g}") if isinstance(result, float) else result
