"""Only the patterns with bread that have two or three items; the complete result is checked first."""
from pathlib import Path
from urllib.request import urlretrieve

from PAMI.agent import PAMIAgent

if not Path("sales.csv").exists():
    address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
    urlretrieve(address + "sales.csv", "sales.csv")

result = PAMIAgent(approve=lambda request: True).run(database="sales.csv", spec={
    "family": "frequentPattern",
    "parameters": {"minSup": 12},
    "conditions": {"items": "bread", "minLength": 2, "maxLength": 3}})

print(result.state)
for items, values in sorted(result.getPatterns().items(), key=lambda pattern: (-pattern[1][0], sorted(pattern[0]))):
    print(", ".join(sorted(items)), values[0])
