"""Does the explanation of a language model agree with the result?"""
from pathlib import Path
from urllib.request import urlretrieve

from PAMI.agent import PAMIAgent, Policy, checkExplanation

# the practice data: 60 receipts of a small shop
if not Path("baskets.csv").exists():
    address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
    urlretrieve(address + "baskets.csv", "baskets.csv")

result = PAMIAgent(policy=Policy(autonomy="full")).run(
    database="baskets.csv", spec={"family": "frequentPattern", "parameters": {"minSup": 20}})

explanation = ("Bread and butter are bought together on 32 receipts. "
               "Coffee and sugar are on 29 receipts.")
outcome = checkExplanation(explanation, result)

print(outcome["status"])
for number in outcome["numbers"]:
    print(number["status"], "|", number["sentence"])
