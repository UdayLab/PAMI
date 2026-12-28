"""The agent without a language model: you name the kind of pattern, the agent does the rest."""
from pathlib import Path
from urllib.request import urlretrieve

from PAMI.agent import PAMIAgent, Policy

# the practice data: 60 receipts of a small shop
if not Path("baskets.csv").exists():
    address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
    urlretrieve(address + "baskets.csv", "baskets.csv")

# "full": the agent starts runs within its limits without asking
agent = PAMIAgent(policy=Policy(autonomy="full"))
result = agent.run(database="baskets.csv",
                   spec={"family": "frequentPattern", "parameters": {"minSup": 20}})

print("State:      ", result.state)
print("Certificate:", result.validation["certificate"])
patterns = [(measures[0], sorted(items)) for items, measures in result.getPatterns().items()]
for support, items in sorted(patterns, key=lambda pattern: (-pattern[0], pattern[1])):
    print(support, "receipts:", ", ".join(items))
