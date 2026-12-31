# FTFPGrowth: fault-tolerant frequent patterns

330 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you F T F P growth. |  |
| It is an algorithm of the Python library PAMI, and it finds fault-tolerant frequent patterns. | `# FTFPGrowth: fault-tolerant frequent patterns` |
| What are fault-tolerant frequent patterns? A fault-tolerant pattern counts a transaction even if a few items of the pattern are missing in it. This helps with noisy data, for example when a sensor sometimes fails to report, or a symptom is not written down. |  |
| So how does it work? This algorithm grows a pattern one item at a time, starting with the most frequent items. It keeps the transactions that miss some items of the pattern, because they still count. | `#` <br> `# How it works`<br>`# - This algorithm grows a pattern one item at a time, starting with the most` <br> `#   frequent items.`<br>`# - It keeps the transactions that miss some items of the pattern, because they` <br> `#   still count.` |
| This is my example file. Each line is one transaction. It holds the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.faultTolerantFrequentPattern.basic.FTFPGrowth import FTFPGrowth` |
| Then I create the miner, and give it my file, the minimum support, the minimum support of each item, the minimum length and the number of items that may be missing. | `miner = FTFPGrowth("database.txt"`<br>`,` <br> `                   minSup=5`<br>`,` <br> `                   itemSup=2`<br>`,` <br> `                   minLength=2`<br>`,` <br> `                   faultTolerance=1)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 4 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and F T F P growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 4 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family faultTolerantFrequentPattern --minSup 5 --itemSup 2 --minLength 2 --faultTolerance 1` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
