# RHUIM: relative high-utility patterns

322 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you R H U I M. |  |
| It is an algorithm of the Python library PAMI, and it finds relative high-utility patterns. | `# RHUIM: relative high-utility patterns` |
| What are relative high-utility patterns? These patterns earn enough in total, and their items also earn a large share of their own utility together. This avoids combinations that look valuable only because one of their products is expensive. |  |
| So how does it work? This algorithm extends the search of EFIM. Besides the minimum utility, it uses upper limits on the utility ratio, so both conditions make the search smaller. | `#` <br> `# How it works`<br>`# - This algorithm extends the search of EFIM.`<br>`# - Besides the minimum utility, it uses upper limits on the utility ratio, so` <br> `#   both conditions make the search smaller.` |
| This is my example file. Each line is one transaction. It holds the items, their total utility, and the utility of every item. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.relativeHighUtilityPattern.basic.RHUIM import RHUIM` |
| Then I create the miner, and give it my file, the minimum utility and the minimum utility ratio. | `miner = RHUIM("database.txt"`<br>`, minUtil=20`<br>`, minUR=70)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 3 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and R H U I M. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 3 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family relativeHighUtilityPattern --kind utility --minUtil 20 --minUR 70` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
