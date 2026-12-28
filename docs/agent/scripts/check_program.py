"""Is the result of another program right, for example of one that a language model has written?"""
from itertools import combinations
from pathlib import Path
from urllib.request import urlretrieve

from PAMI.agent import certifyResult

# the practice data: 60 receipts of a small shop
if not Path("baskets.csv").exists():
    address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
    urlretrieve(address + "baskets.csv", "baskets.csv")

receipts = [set(line.split(",")) for line in Path("baskets.csv").read_text().splitlines()]

# A program as a language model might write it. It looks right,
# but it stops at pairs, and it uses > instead of >=.
found = {}
for size in (1, 2):
    for items in combinations(sorted(set().union(*receipts)), size):
        support = sum(set(items) <= receipt for receipt in receipts)
        if support > 15:
            found[items] = support

check = certifyResult(found, "PAMI.frequentPattern.basic.FPGrowth.FPGrowth", "baskets.csv",
                      {"minSup": 15}, sep=",")
print(check["status"])
for items in sorted(map(sorted, check["missing"])):
    print("missing:", ", ".join(items))
