"""A request in words, without downloading a language model.

ToyModel stands in for a language model. It understands only one kind of sentence, but the
agent treats it like a real one: it sends the request and the statistics of the data, and
gets back a specification, never patterns."""
import re
from pathlib import Path
from urllib.request import urlretrieve

from PAMI.agent import ModelProvider, PAMIAgent, Policy

# the practice data: 60 receipts of a small shop
if not Path("baskets.csv").exists():
    address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
    urlretrieve(address + "baskets.csv", "baskets.csv")


class ToyModel(ModelProvider):
    name = "toy"
    remote = False                             # nothing leaves this computer

    def structured(self, messages, schema, system=None, maxTokens=4096):
        words = messages[-1]["content"]
        number = re.search(r"at least (\d+) receipts", words)
        return {"family": "frequentPattern", "output": "all", "primary": "runtime",
                "parameters": [{"name": "minSup", "value": int(number.group(1))}] if number else [],
                "missing": [] if number else ["minSup"], "goal": None,
                "significant": False, "alpha": None, "previous": False}


agent = PAMIAgent(ToyModel(), Policy(autonomy="full"))
question = "Which products are bought together on at least 20 receipts?"
result = agent.run(question, database="baskets.csv")

print("The model understood:", result.spec["family"], result.parameters)
print("PAMI computed:      ", len(result.getPatterns()), "patterns")
print("The checker says:   ", result.validation["certificate"])
