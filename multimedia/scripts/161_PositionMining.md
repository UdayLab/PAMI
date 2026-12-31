# PositionMining: contiguous frequent patterns

310 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you Position Mining. |  |
| It is an algorithm of the Python library PAMI, and it finds contiguous frequent patterns. | `# PositionMining: contiguous frequent patterns` |
| What are contiguous frequent patterns? A contiguous pattern is a run of symbols, without any gap, that occurs often in a set of sequences. In biology, such patterns are repeated pieces of D N A. |  |
| So how does it work? This algorithm stores the start positions of every pattern. Two patterns that overlap are joined into one that is a symbol longer, by comparing their positions. The sequences are read only once. | `#` <br> `# How it works`<br>`# - This algorithm stores the start positions of every pattern.`<br>`# - Two patterns that overlap are joined into one that is a symbol longer, by` <br> `#   comparing their positions.`<br>`# - The sequences are read only once.` |
| This is my example file. Each row holds one DNA sequence. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.contiguousFrequentPattern.basic.PositionMining import PositionMining` |
| Then I create the miner, and give it my file and the minimum support. | `miner = PositionMining(iFile="database.csv"`<br>`, minSup=2)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 12 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and Position Mining. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 12 patterns. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.csv --family contiguousFrequentPattern --kind sequence --minSup 2` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
