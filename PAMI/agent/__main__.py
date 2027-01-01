"""Terminal interface of PAMI.agent.

Examples::

    python -m PAMI.agent --database Mushroom.tsv --family frequentPattern --minSup 0.3
    python -m PAMI.agent --database Mushroom.tsv --family frequentPattern            # minSup is advised
    python -m PAMI.agent --database T10I4D100K.txt "frequent patterns, use little memory" --local
    python -m PAMI.agent --database Mushroom.tsv "frequent patterns" --url http://127.0.0.1:8080
    python -m PAMI.agent --database shop.txt --family frequentPattern --minSup 0.1 --search "bread, milk"
    python -m PAMI.agent --database shop.txt --family frequentPattern --minSup 0.1 --explain --knowledge products.csv --local
    python -m PAMI.agent --constraints PFPGrowth                     # the validity constraints of an algorithm
    python -m PAMI.agent --teach periodic --level advanced --save lesson.docx
    python -m PAMI.agent --mcp --data ~/shop                          # a server for another agent, such as Claude Code
    python -m PAMI.agent --quiz frequent --questions 10 --formats choice,blank,match --save quiz.docx

Thresholds are given as ``--name value`` after the options (``--minSup 0.3 --maxPer 100``), with the parameter names
of PAMI (``--minSup``, ``--maxPer``, ``--minPS``, ...); a deprecated name, such as ``--minsup`` or ``--period``, is
still accepted with a note and replaced by its canonical name. An int is a count and a float a proportion; with a
request in natural language they replace the thresholds that the model reads from it. In the default semi-autonomous
mode the plan is shown and must be approved before the full run; ``--yes`` approves every gated step, ``--autonomy
full`` starts runs within the limits without asking. The agent asks once whether the user accepts the
terms of use, and before the first request to a remote model whether the data may be sent to it; ``--accept-terms`` and
``--allow-remote`` answer these questions in advance, whereas ``--yes`` does not.
"""

import argparse
import json
import sys
from pathlib import Path

from PAMI import feedback


def _value(text):
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def _history(folder, forget, approved):
    """List the experiments, or delete one or all of them."""
    from PAMI.agent import Memory

    memory = Memory(folder)
    entries = memory.entries()
    if not forget:
        for entry in entries:
            print(f"{entry['id']}  {entry['state']}" + (f"  {entry['algorithm'].rsplit('.', 1)[-1]} "
                  f"{entry['parameters']} on {entry['database']}: {entry['patterns']} patterns"
                  if entry["repeatable"] else ""))
            print(f"    {entry['request']}")
        print(f"{len(entries)} experiments in {memory.folder}")
        return 0
    chosen = entries if forget == "all" else [entry for entry in entries if entry["id"] == forget]
    deleted = 0
    if not chosen:
        print(f"there is no experiment {forget!r} in {memory.folder}", file=sys.stderr)
        return 2
    if not approved:
        if not sys.stdin or not sys.stdin.isatty():
            print("nothing was deleted: confirm with --yes", file=sys.stderr)
            return 2
        if input(f"Delete {len(chosen)} experiments with their patterns and reports from {memory.folder}? [y/N] "
                 ).strip().lower() not in ("y", "yes"):
            return 1
    for entry in chosen:
        try:
            memory.delete(entry["id"])
            deleted += 1
        except ValueError as error:                                    # it is still running
            print(error, file=sys.stderr)
    print(f"Deleted {deleted} experiments.")
    return 0 if deleted == len(chosen) else 1


def _downloadApproved(provider, yes):
    """Whether the local model is on this computer, or the user allows its download."""
    plan = provider.downloadPlan()
    if plan is None:
        return True
    if plan.problem:
        print(plan.problem, file=sys.stderr)
        return False
    print("The language model is not completely on this computer yet.\n  " + "\n  ".join(plan.lines()))
    if yes:
        print("Download approved by --yes.")
        return True
    if sys.stdin and sys.stdin.isatty() and input("Download it now? [y/N] ").strip().lower() in ("y", "yes"):
        return True
    print("Nothing was downloaded. python -m PAMI.assistant.find lists the models that are on this computer, --model "
          "names a smaller one, and --url uses the model of another program, such as Ollama.", file=sys.stderr)
    return False


def _explore(agent, result, args):
    """Search the patterns, and explain them from what the user knows about the data."""
    from PAMI.agent import _search
    from PAMI.chat._choose import clean

    sources, web, knowledge, found = list(args.knowledge), args.web, None, None
    if args.explain and not sources and not web and sys.stdin and sys.stdin.isatty():
        answer = input("\nPAMI does not know what the items of your data mean. Name a file, a folder, a zip file or a web "
                       "address that says it, write web to look the items up in Wikipedia, or press Enter: ").strip()
        web = answer.lower() == "web"
        sources = [answer] if answer and not web else []
    if sources:
        knowledge = agent.knowledge(result, sources)
        print(f"\n{len(knowledge.documents)} documents, which describe {len(knowledge.meanings)} of {len(knowledge.items)} "
              "items of the patterns")
        for name, why in knowledge.skipped:
            print(f"Skipped {name}: {why}")
    if args.search:
        found = result.search(args.search, knowledge)
        print("\n" + "\n".join([*_search.describe(found.terms, knowledge.names() if knowledge else None),
                                f"{len(found)} patterns for {args.search!r}"]))
        found = dict(sorted(found.items(), key=lambda row: -row[1][0] if row[1] and isinstance(row[1][0], (int, float)) else 0))
        for items, values in list(found.items())[:20]:
            print(f"  {clean(', '.join(items))}: {', '.join(map(str, values))}")
        if len(found) > 20:
            print(f"  ... and {len(found) - 20} more")
    if args.explain and (found or found is None):
        print("\n" + clean(agent.explain(result, found and dict(list(found.items())[:5]), web=web, language=args.language)))
        print(f"Saved in {result.folder / 'explanation.md'}")


def _teach(args, parameters):
    """Print a lesson or a quiz, or write it to a file; a quiz keeps its solutions in a file of their own."""
    from pathlib import Path

    from PAMI.agent.teaching import TeachingError, quiz, teach

    try:
        if args.teach:
            made = teach(args.teach, args.level or "beginner", args.database, args.sep or "\t", **parameters)
        else:
            if parameters or args.database:
                raise TeachingError("a quiz takes no thresholds and no database")
            made = quiz(args.quiz, args.questions, args.formats.split(",") if args.formats else None,
                        args.level or "beginner", args.seed)
        if not args.save:
            print(made.markdown() if args.teach else made.markdown() + "\n" + made.markdown(solutions=True))
            return 0
        path = Path(args.save)
        paths = [path] if args.teach or path.suffix == ".gift" else [path, path.with_stem(path.stem + "_solutions")]
        for target in paths:
            if target.exists() and not args.yes:
                raise TeachingError(f"{target} exists; replace it with --yes")
        for number, target in enumerate(paths):
            print("Saved", made.save(target) if args.teach else made.save(target, solutions=number == 1))
    except (TeachingError, OSError) as error:
        print(error, file=sys.stderr)
        return 2
    return 0


def _source(args):
    """The database of --database, whose password is asked for in a terminal if none is given."""
    from PAMI.agent import DatabaseSource

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8")) if args.plan else None
    source = DatabaseSource(args.database, schema=args.schema, plan=plan)
    if source.password is None and "@" in source.url and sys.stdin.isatty():
        import getpass

        source.password = getpass.getpass(f"Password for {source} (empty if it needs none): ") or None
    return source


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m PAMI.agent", description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("request", nargs="?", help="the request in natural language (needs --local, --url or "
                                                   "--anthropic)")
    parser.add_argument("--database", help="the database file, or the address of a database, such as "
                        "postgresql://user@host/shop; its password is asked for, or taken from PAMI_DATABASE_PASSWORD")
    parser.add_argument("--schema", help="the schema of the tables of a SQL database, if not the default one")
    parser.add_argument("--plan", metavar="FILE", help="a JSON file that states what to read from a database: table, "
                        "joins, columns and where")
    parser.add_argument("--store", metavar="TABLE", help="write the patterns to this new table of the database")
    parser.add_argument("--family", help="the pattern family, e.g. frequentPattern (instead of a request)")
    parser.add_argument("--output", help="all (the default), closed, maximal or topk")
    parser.add_argument("--memory", action="store_true", help="prefer the algorithm that uses the least memory")
    parser.add_argument("--kind", help="the kind of the database, if the profile is wrong")
    parser.add_argument("--sep", help="the separator of the items")
    parser.add_argument("--autonomy", choices=["semi", "full", "manual"], default="semi")
    parser.add_argument("--yes", action="store_true", help="approve every gated step: the plan, the trial and "
                                                           "validation runs of --autonomy manual, the GPU or "
                                                           "Spark algorithms, and the download of --local")
    parser.add_argument("--max-seconds", type=float, default=300)
    parser.add_argument("--max-memory", type=float, default=4096, help="MB")
    parser.add_argument("--gpu", action="store_true", help="allow CUDA algorithms (approved once, in every mode, "
                                                           "before their first run)")
    parser.add_argument("--spark", action="store_true", help="allow Spark algorithms (approved once, in every mode, "
                                                             "before their first run)")
    parser.add_argument("--min-patterns", type=int, help="goal: at least so many patterns; the agent adjusts the "
                                                         "threshold that is not given")
    parser.add_argument("--max-patterns", type=int, help="goal: at most so many patterns")
    parser.add_argument("--min-length", type=int, help="goal: count only patterns with at least so many items")
    parser.add_argument("--prepare", action="append", default=[], metavar="NAME=VALUE", help="how to read a raw "
                        "table with a header, such as transaction=receipt, item=product, time=date, quantity=qty, "
                        "price=price, bins=3, layout=long, where=site=station (the rows to use), header=no or "
                        "encoding=cp932; repeat it for several options")
    parser.add_argument("--significant", action="store_true", help="keep only the itemsets that are statistically "
                        "significant after the correction for multiple testing")
    parser.add_argument("--alpha", type=float, help="significance level of --significant (default 0.05)")
    parser.add_argument("--max-rounds", type=int, default=12, help="with a goal, at most so many full runs")
    parser.add_argument("--budget-seconds", type=float, default=1200, help="with a goal, the time of all full runs")
    parser.add_argument("--certify-seconds", type=float, default=60, help="time limit of the exact check of the result; "
                        "0 leaves it out")
    parser.add_argument("--read-once", action="store_true", help="read a request in natural language at once, without "
                        "trying specifications on the database: about a third of the calls of the model, more mistakes")
    parser.add_argument("--no-confirm", action="store_true", help="do not show how a request in natural language was "
                        "understood and ask whether it is right; --yes and --autonomy full do not ask either")
    parser.add_argument("--folder", help="where to store the experiment")
    parser.add_argument("--local", action="store_true", help="use an open-weight model of PAMI.assistant on this "
                        "computer: one that is already downloaded, or else the largest that fits in the memory, whose "
                        "download must be approved")
    parser.add_argument("--url", help="an OpenAI-compatible chat server")
    parser.add_argument("--model", default="default",
                        help="with --url, the model name sent to the server ('default' lets a server that serves one "
                             "model choose it); with --anthropic, the Claude model (default: claude-opus-5-6); "
                             "with --local, a model of PAMI.assistant, such as Qwen3.5-4B")
    parser.add_argument("--anthropic", action="store_true", help="use Claude through the anthropic package")
    parser.add_argument("--again", nargs="?", const=True, metavar="ID", help="repeat the last experiment, or the one "
                        "with this id, with the thresholds that you give; without --database on the same file")
    parser.add_argument("--history", action="store_true", help="list the experiments that are kept on this computer")
    parser.add_argument("--forget", metavar="ID", help="delete the experiment with this id and all its files, or all "
                                                       "experiments (--forget all), after a question")
    parser.add_argument("--constraints", metavar="ALGORITHM", help="print the validity constraints and exit")
    parser.add_argument("--search", metavar="ITEMS", help="print the patterns with these items: \"bread, milk\" both, "
                        "\"bread | milk\" one of them, \"bread, -beer\" without beer, \"only: bread, milk\", \"=bread, milk\" "
                        "exactly, \"bread => milk\" for rules and sequences, \"choc*\"")
    parser.add_argument("--explain", action="store_true", help="explain the found patterns, or the strongest ones, from what "
                        "you know about the data; with --local, --url or --anthropic a language model words it, and its "
                        "numbers and citations are checked")
    parser.add_argument("--knowledge", action="append", default=[], metavar="SOURCE", help="what the items mean: a file, a "
                        "folder, a zip file or a web address; repeat it for several sources")
    parser.add_argument("--web", action="store_true", help="with --explain, look up items that no source describes in "
                        "Wikipedia, after you have approved the search terms")
    parser.add_argument("--language", default="en", help="the language of --web, such as en or ja")
    parser.add_argument("--teach", metavar="TOPIC", help="a lesson: frequent, closed, periodic, utility or sequential; "
                        "with --database on the first 20 rows of a file")
    parser.add_argument("--quiz", metavar="TOPIC", help="questions with computed answers on one of these topics")
    parser.add_argument("--level", choices=["beginner", "intermediate", "advanced"], help="of --teach and --quiz")
    parser.add_argument("--questions", type=int, default=10, help="the number of questions of --quiz")
    parser.add_argument("--formats", help="of --quiz, separated by commas: choice, choices, truefalse, blank, match, "
                        "order, number, short, open")
    parser.add_argument("--seed", type=int, help="of --quiz: the same number gives the same questions")
    parser.add_argument("--save", metavar="FILE", help="write the lesson or quiz to a docx, html, md or ipynb file, or a "
                        "quiz to a gift file for Moodle")
    parser.add_argument("--mcp", action="store_true", help="serve PAMI to another agent through the Model Context Protocol "
                        "on the standard input and output; the agent sees statistics and patterns, not the rows of a "
                        "dataset, and the text of the documents that it adds")
    parser.add_argument("--data", action="append", metavar="FOLDER", help="with --mcp, a folder whose files the agent may "
                        "add; repeat it for several folders")
    parser.add_argument("--accept-terms", action="store_true",
                        help="accept the terms of use without the question that the agent asks once")
    parser.add_argument("--allow-remote", action="store_true",
                        help="allow sending the request and summary counts of the database to the remote model "
                             "(--anthropic, or --url of another machine) without the question")
    # thresholds (--name value pairs whose name is not an option) are taken out before parsing
    argv = list(sys.argv[1:] if argv is None else argv)
    known = {option for action in parser._actions for option in action.option_strings}
    parameters, rest, index = {}, [], 0
    while index < len(argv):
        token = argv[index]
        name = token.split("=", 1)[0]
        if token.startswith("--") and name not in known:
            if "=" in token:
                parameters[name[2:]] = _value(token.split("=", 1)[1])
                index += 1
                continue
            if index + 1 >= len(argv):
                parser.error(f"{token} needs a value")
            parameters[token[2:]] = _value(argv[index + 1])
            index += 2
            continue
        rest.append(token)
        index += 1
    args = parser.parse_args(rest)
    if args.sep:
        args.sep = args.sep.replace("\\t", "\t")             # a shell hands over the two signs
    from PAMI._parameterNames import ALIASES
    for name in [name for name in parameters if name in ALIASES]:
        new = ALIASES[name]
        if new in parameters:
            parser.error(f"--{name} is the deprecated name of --{new}; give only --{new}")
        print(f"note: --{name} is deprecated; use --{new}", file=sys.stderr)
        parameters[new] = parameters.pop(name)

    if args.mcp and args.accept_terms:
        parser.error("accept the terms first, with --accept-terms alone")
    if args.accept_terms:
        from PAMI.agent import _terms
        print(f"{_terms.TERMS_SUMMARY}\n\nAccepted; recorded in {_terms.acceptTerms()}.")
        if not args.database and not args.constraints and not (args.teach or args.quiz or args.mcp):
            return 0
    if args.mcp:
        if not args.data:
            parser.error("--mcp needs --data FOLDER, the folder whose files the other agent may add")
        from PAMI.chat._mcp import serve
        return serve(args.data)
    if args.teach or args.quiz:
        return _teach(args, parameters)
    if args.constraints:
        from PAMI import constraints
        try:
            print(constraints.describe(args.constraints))
        except constraints.InvalidParameterError as error:
            print(error, file=sys.stderr)
            return 2
        return 0
    if args.history or args.forget:
        return _history(args.folder, args.forget, args.yes)
    if args.again and (args.family or args.request):
        parser.error("--again takes the request from the earlier experiment; give only the thresholds that change")
    if not args.database and not args.again and not args.request:
        parser.error("--database is required")
    if any("=" not in option for option in args.prepare):
        parser.error("--prepare needs NAME=VALUE, such as --prepare item=product")
    if not args.family and not args.request and not args.again:
        parser.error("give a request or --family")

    from PAMI.agent import AnthropicProvider, LocalProvider, OpenAICompatibleProvider, PAMIAgent, Policy
    from PAMI.agent._agent import terminalApproval, terminalChoice, terminalConfirm
    from PAMI.agent._database import isAddress
    from PAMI.agent._providers import ProviderError
    from PAMI.agent.teaching import TeachingError

    provider = None
    if args.request and not args.family or args.explain and (args.local or args.url or args.anthropic):
        if args.local:
            try:
                provider = LocalProvider(args.model if args.model != "default" else None)
            except ValueError as error:                # an unknown model, or too little memory
                parser.error(str(error))
        elif args.url:
            provider = OpenAICompatibleProvider(args.url, args.model)
        elif args.anthropic:
            provider = AnthropicProvider(args.model if args.model != "default" else "claude-opus-5-6")
        else:
            parser.error("a request in natural language needs --local, --url or --anthropic; or give --family")
        if not args.family and not args.again and (args.output or args.memory):
            parser.error("--output and --memory apply only with --family; with a request in natural language, state "
                         "the output (closed, maximal, ...) and the preference for memory in the request")
    if args.allow_remote and provider is not None and provider.remote:
        from PAMI.agent import allowRemote
        allowRemote(provider)
    if args.local and provider is not None and not _downloadApproved(provider, args.yes):
        return 1
    backends = ("cpu",) + (("cuda",) if args.gpu else ()) + (("spark",) if args.spark else ())
    try:
        policy = Policy(autonomy=args.autonomy, maxSeconds=args.max_seconds, maxMemoryMB=args.max_memory,
                        backends=backends, maxRounds=args.max_rounds, budgetSeconds=args.budget_seconds,
                        certifySeconds=args.certify_seconds, explore=not args.read_once,
                        confirm=not args.no_confirm)
    except ValueError as error:
        parser.error(str(error).replace("maxSeconds=", "--max-seconds ").replace("maxMemoryMB=", "--max-memory ")
                     .replace("maxRounds=", "--max-rounds ").replace("budgetSeconds=", "--budget-seconds ")
                     .replace("certifySeconds=", "--certify-seconds ")
                     .replace(" (or None for no limit)", ""))
    approve = (lambda request: print("\n" + request["summary"] + "\nApproved by --yes.") or True) if args.yes \
        else terminalApproval
    asks = {} if args.yes else {"choose": terminalChoice, "confirm": terminalConfirm}
    agent = PAMIAgent(provider, policy, approve, args.folder, **asks)
    spec = None
    if args.family or args.again:
        spec = {"family": args.family, "output": args.output or "all", "parameters": parameters,
                "primary": "memory" if args.memory else "runtime"}
        if args.again:
            spec = {"previous": args.again, "parameters": parameters}
            if args.output:
                spec["output"] = args.output
            if args.memory:
                spec["primary"] = "memory"
        goal = {"minPatterns": args.min_patterns, "maxPatterns": args.max_patterns, "minLength": args.min_length}
        goal = {name: value for name, value in goal.items() if value is not None}
        if not args.again or goal:
            spec["goal"] = goal or None
        if not args.again or args.significant or args.alpha is not None:
            spec.update(significant=args.significant or args.alpha is not None, alpha=args.alpha)
    elif args.min_patterns or args.max_patterns or args.min_length:
        parser.error("with a request in natural language, state the number of patterns in the request")
    elif args.significant or args.alpha is not None:
        parser.error("with a request in natural language, ask for significant patterns in the request")
    # with a request in natural language, the thresholds given here replace those that the model reads
    source = None
    if isAddress(args.database):
        try:
            source = _source(args)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    elif args.plan or args.schema or args.store:
        parser.error("--plan, --schema and --store need the address of a database as --database")
    result = agent.run(args.request, source or args.database, spec=spec, sep=args.sep, kind=args.kind,
                       parameters=None if spec else parameters,
                       preparation=dict(option.split("=", 1) for option in args.prepare) or None)
    print(result.summary())
    if args.store and result.state == "COMPLETED":
        try:
            stored = source.store(result, args.store, approve)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2
        print(f"{stored:,} patterns were written to the table {args.store}." if stored else "Nothing was written.")
    if result.patterns and (args.search or args.explain or args.knowledge):
        try:
            _explore(agent, result, args)
        except (TeachingError, ValueError, ProviderError) as error:
            print(error, file=sys.stderr)
            return 2
    if result.state == "COMPLETED" and not args.yes:
        feedback.afterRun("PAMI.agent")
    return 0 if result.state == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
