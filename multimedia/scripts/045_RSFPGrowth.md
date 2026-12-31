# RSFPGrowth: relative frequent patterns

324 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you R S F P growth. |  |
| It is an algorithm of the Python library PAMI, and it finds relative frequent patterns. | `# RSFPGrowth: relative frequent patterns` |
| What are relative frequent patterns? A relative frequent pattern is frequent, and its support is a large part of the support of its rarest item. This finds rare items that nearly always occur together, without lowering the minimum support for everything else. |  |
| So how does it work? This algorithm grows patterns from a compressed tree, as F P growth does. When it studies an item, it uses the minimum relative support to raise the threshold, which makes the search smaller. | `#` <br> `# How it works`<br>`# - This algorithm grows patterns from a compressed tree, as FP growth does.`<br>`# - When it studies an item, it uses the minimum relative support to raise the` <br> `#   threshold, which makes the search smaller.` |
| This is my example file. Each line is one transaction. It holds the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.relativeFrequentPattern.basic.RSFPGrowth import RSFPGrowth` |
| Then I create the miner, and give it my file, the minimum support and the minimum relative support. | `miner = RSFPGrowth("database.txt"`<br>`, minSup=2`<br>`, minRS=0.5)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 7 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and R S F P growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 7 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family relativeFrequentPattern --minSup 2 --minRS 0.5` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
