"""A table from a spreadsheet, one product per line: the agent proposes every change, and you decide."""
import textwrap
from pathlib import Path
from urllib.request import urlretrieve

from PAMI.agent import PAMIAgent

# the practice data: 213 rows, one for each product on a receipt
if not Path("sales.csv").exists():
    address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
    urlretrieve(address + "sales.csv", "sales.csv")


def approve(request):
    """Called before every step that needs your permission. Return False to refuse the step."""
    print("-", textwrap.shorten(request["summary"], 150, placeholder=" ..."))
    return True


result = PAMIAgent(approve=approve).run(database="sales.csv", spec={
    "family": "frequentPattern",
    "goal": {"minPatterns": 10, "maxPatterns": 25},     # "I want 10 to 25 patterns"
    "significant": True})                               # leave out what chance explains

print(result.state, "with", result.parameters)
for items in sorted(map(sorted, result.getPatterns())):
    print(", ".join(items))
