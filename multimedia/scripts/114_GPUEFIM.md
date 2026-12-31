# GPUEFIM: high-utility patterns

369 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you G P U E FIM. |  |
| It is an algorithm of the Python library PAMI, and it finds high-utility patterns on an NVIDIA graphics card. | `# GPUEFIM: high-utility patterns on an NVIDIA graphics card` |
| What are high-utility patterns? Here every item in a transaction has a utility, such as its profit. A pattern is interesting if its total utility is high enough. A shop can find the combinations that earn the most, even if they are not the most frequent. |  |
| So how does it work? This is EFIM on a graphics card. It works level by level, and one launch on the card evaluates all candidates of a level, with one thread for each transaction. | `#` <br> `# How it works`<br>`# - This is EFIM on a graphics card.`<br>`# - It works level by level, and one launch on the card evaluates all candidates` <br> `#   of a level, with one thread for each transaction.` |
| This is my example file. Each line is one transaction. It holds the items, their total utility, and the utility of every item. |  |
| First, I install PAMI. I need the option G P U. | `pip install -q "pami[gpu]"` |
| Now I write the program. I import the class. | `from PAMI.highUtilityPattern.parallel.GPUEFIM import GPUEFIM` |
| Then I create the miner, and give it my file and the minimum utility. | `miner = GPUEFIM("database.txt"`<br>`, minUtil=20)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| My program needs an NVIDIA graphics card, so I run it on a computer that has one. It works, and PAMI finds 4 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and G P U E FIM. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 4 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family highUtilityPattern --kind utility --minUtil 20` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. If I add the option G P U, it may also use the graphics card. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
