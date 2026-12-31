# SPADEPlus: sequential patterns

327 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you SPADE plus. |  |
| It is an algorithm of the Python library PAMI, and it finds sequential patterns. | `# SPADEPlus: sequential patterns` |
| What are sequential patterns? A sequential pattern is an ordered list of item sets that occurs, in this order, in many sequences. This shows what customers buy first and what they buy later, or which pages visitors open one after another. |  |
| So how does it work? This version of SPADE has two more settings: the largest number of steps in a pattern, and the largest gap between two steps. Patterns that break these limits are never extended. | `#` <br> `# How it works`<br>`# - This version of SPADE has two more settings: the largest number of steps in a` <br> `#   pattern, and the largest gap between two steps.`<br>`# - Patterns that break these limits are never extended.` |
| This is my example file. Each line is one sequence. Minus one ends a step, and minus two ends the sequence. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.sequentialPattern.basic.SPADEPlus import SPADEPlus` |
| Then I create the miner, and give it my file, the minimum support and the maximum length. | `miner = SPADEPlus("database.txt"`<br>`, minSup=2`<br>`, maxLength=2)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 11 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and SPADE plus. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 11 patterns. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family sequentialPattern --kind sequence --minSup 2 --maxLength 2` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
