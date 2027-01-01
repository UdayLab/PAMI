"""``python -m PAMI.agent.benchmark``: the score of PAMI.agent."""

import argparse
import json

from PAMI.agent.benchmark import evaluate, table


def main(arguments=None):
    """Run the benchmark with the arguments of the command line; returns the outcome."""
    parser = argparse.ArgumentParser(prog="python -m PAMI.agent.benchmark", description="Score PAMI.agent on requests "
                                     "with known correct answers.")
    parser.add_argument("--tasks", nargs="*", help="ids or abilities of the tasks (default: all)")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--local", action="store_true", help="read the requests with the local model")
    model.add_argument("--url", help="read the requests with an OpenAI-compatible server")
    model.add_argument("--anthropic", action="store_true", help="read the requests with Claude, which is billed")
    parser.add_argument("--model", help="the name of the model")
    parser.add_argument("--output", help="write the outcome to this JSON file")
    options = parser.parse_args(arguments)
    provider = None
    if options.local or options.url or options.anthropic:
        from PAMI.agent import AnthropicProvider, LocalProvider, OpenAICompatibleProvider

        chosen = {"model": options.model} if options.model else {}
        provider = LocalProvider(**chosen) if options.local else AnthropicProvider(**chosen) if options.anthropic \
            else OpenAICompatibleProvider(options.url, **chosen)
    outcome = evaluate(provider, options.tasks, lambda result: print(
        f"{'solved' if result['solved'] else 'FAILED'}  {result['task']} ({result['seconds']} s)"
        + (f": {result['reason']}" if result["reason"] else ""), flush=True))
    print("\n" + table(outcome))
    if options.output:
        with open(options.output, "w", encoding='utf-8') as file:
            json.dump(outcome, file, indent=1)
    return outcome


if __name__ == "__main__":
    main()
