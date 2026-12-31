# SHUGrowth: high-utility patterns in data streams

336 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you S H U growth. |  |
| It is an algorithm of the Python library PAMI, and it finds high-utility patterns in data streams. | `# SHUGrowth: high-utility patterns in data streams` |
| What are high-utility patterns in data streams? Here transactions keep arriving. The patterns are found in a sliding window that holds only the newest part of the stream. A shop can follow which combinations earn the most now, and not last year. |  |
| So how does it work? This algorithm keeps the current window in a tree, and updates it part by part. Its nodes store tighter estimates than whole transactions would give, so fewer useless candidates are tested. | `#` <br> `# How it works`<br>`# - This algorithm keeps the current window in a tree, and updates it part by` <br> `#   part.`<br>`# - Its nodes store tighter estimates than whole transactions would give, so fewer` <br> `#   useless candidates are tested.` |
| This is my example file. Each line is one transaction. It holds the items, their total utility, and the utility of every item. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.highUtilityPatternsInStreams.SHUGrowth import SHUGrowth` |
| Then I create the miner, and give it my file, the name of the result file, the minimum utility, the size of the window and the size of a pane. | `miner = SHUGrowth("database.txt"`<br>`,` <br> `                  outFile="patterns.txt"`<br>`,` <br> `                  minUtil=12`<br>`,` <br> `                  windowSize=2`<br>`,` <br> `                  paneSize=1,` <br> `                  sep="\t")` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and here is the result. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and S H U growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 11 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family highUtilityPatternsInStreams --kind utility --outFile patterns.txt --minUtil 12 --windowSize 2 --paneSize 1` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
