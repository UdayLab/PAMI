# TUFP: uncertain frequent patterns

337 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you T U F P. |  |
| It is an algorithm of the Python library PAMI, and it finds top k uncertain frequent patterns. | `# TUFP: top k uncertain frequent patterns` |
| What are uncertain frequent patterns? Here every item has a probability of really being there. The support of a pattern is therefore an expected value. This suits data from sensors, image recognition or medical tests, which are never completely certain. |  |
| So how does it work? This algorithm finds the patterns with the highest expected support. You choose how many you want. In PAMI, this number is given with the parameter min Sup. | `#` <br> `# How it works`<br>`# - This algorithm finds the patterns with the highest expected support.`<br>`# - You choose how many you want.`<br>`# - In PAMI, this number is given with the parameter min Sup.` |
| This is my example file. Each line is one transaction. It holds the items, each with its probability in brackets. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.uncertainFrequentPattern.basic.TUFP import TUFP` |
| Then I create the miner, and give it my file and the minimum support. | `miner = TUFP("database.txt"`<br>`, minSup=5)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 5 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and T U F P. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 5 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family uncertainFrequentPattern --output topk --kind uncertain --minSup 5` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
