# GPUEFIM: relative high-utility patterns

368 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you G P U E FIM. |  |
| It is an algorithm of the Python library PAMI, and it finds relative high-utility patterns on an NVIDIA graphics card. | `# GPUEFIM: relative high-utility patterns on an NVIDIA graphics card` |
| What are relative high-utility patterns? These patterns earn enough in total, and their items also earn a large share of their own utility together. This avoids combinations that look valuable only because one of their products is expensive. |  |
| So how does it work? This program runs on a graphics card. It finds high-utility patterns level by level, computes for each one the share that its items earn together, and compares this share with your limit. | `#` <br> `# How it works`<br>`# - This program runs on a graphics card.`<br>`# - It finds high-utility patterns level by level, computes for each one the share` <br> `#   that its items earn together, and compares this share with your limit.` |
| This is my example file. Each line is one transaction. It holds the items, their total utility, and the utility of every item. |  |
| First, I install PAMI. I need the option G P U. | `pip install -q "pami[gpu]"` |
| Now I write the program. I import the class. | `from PAMI.relativeHighUtilityPattern.parallel.cuREFIM import GPUEFIM` |
| Then I create the miner, and give it my file, the minimum utility and the minimum utility ratio. | `miner = GPUEFIM("database.txt"`<br>`, minUtil=20`<br>`, ratio=0.7)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| My program needs an NVIDIA graphics card, so I run it on a computer that has one. It works, and PAMI finds 3 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and G P U E FIM. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 3 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family relativeHighUtilityPattern --kind utility --minUtil 20 --ratio 0.7` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. If I add the option G P U, it may also use the graphics card. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
