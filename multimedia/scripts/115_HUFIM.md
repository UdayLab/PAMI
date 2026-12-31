# HUFIM: high-utility frequent patterns

323 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you H U F I M. |  |
| It is an algorithm of the Python library PAMI, and it finds high-utility frequent patterns. | `# HUFIM: high-utility frequent patterns` |
| What are high-utility frequent patterns? These patterns must earn enough, and they must also occur often enough. This avoids combinations whose profit comes from one or two unusual sales. |  |
| So how does it work? This algorithm uses the support to stop the search early, because the support can only fall when an item is added. It combines this with two upper limits of the utility, called cutoff utility and suffix utility. | `#` <br> `# How it works`<br>`# - This algorithm uses the support to stop the search early, because the support` <br> `#   can only fall when an item is added.`<br>`# - It combines this with two upper limits of the utility, called cutoff utility` <br> `#   and suffix utility.` |
| This is my example file. Each line is one transaction. It holds the items, their total utility, and the utility of every item. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.highUtilityFrequentPattern.basic.HUFIM import HUFIM` |
| Then I create the miner, and give it my file, the minimum utility and the minimum support. | `miner = HUFIM("database.txt"`<br>`, minUtil=20`<br>`, minSup=3)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 2 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and H U F I M. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 2 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family highUtilityFrequentPattern --kind utility --minUtil 20 --minSup 3` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
