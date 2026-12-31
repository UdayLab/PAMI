# VBFTMine: uncertain fault-tolerant frequent patterns

331 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you V B F T Mine. |  |
| It is an algorithm of the Python library PAMI, and it finds fault-tolerant frequent patterns. | `# VBFTMine: uncertain fault-tolerant frequent patterns` |
| What are fault-tolerant frequent patterns? A fault-tolerant pattern counts a transaction even if a few items of the pattern are missing in it. This helps when some items were not recorded, although they were there. |  |
| So how does it work? This algorithm stores the transactions of every item as bits, and computes the fault-tolerant support with bitwise operations. Please note that it reads ordinary transactions, without probabilities. | `#` <br> `# How it works`<br>`# - This algorithm stores the transactions of every item as bits, and computes the` <br> `#   fault-tolerant support with bitwise operations.`<br>`# - Please note that it reads ordinary transactions, without probabilities.` |
| This is my example file. Each line is one transaction. It holds the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.uncertainFaultTolerantFrequentPattern.VBFTMine import VBFTMine` |
| Then I create the miner, and give it my file, the minimum support, the minimum support of each item, the minimum length and the number of items that may be missing. | `miner = VBFTMine("database.txt"`<br>`,` <br> `                 minSup=4`<br>`,` <br> `                 itemSup=3`<br>`,` <br> `                 minLength=2`<br>`,` <br> `                 faultTolerance=1)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 4 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and V B F T Mine. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 4 patterns. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family uncertainFaultTolerantFrequentPattern --kind uncertain --minSup 4 --itemSup 3 --minLength 2 --faultTolerance 1` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
