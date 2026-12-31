# efimParallel: high-utility patterns

334 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you efim Parallel. |  |
| It is an algorithm of the Python library PAMI, and it finds high-utility patterns. | `# efimParallel: high-utility patterns` |
| What are high-utility patterns? Here every item in a transaction has a utility, such as its profit. A pattern is interesting if its total utility is high enough. A shop can find the combinations that earn the most, even if they are not the most frequent. |  |
| So how does it work? This is the parallel version of EFIM, in the folder parallel. It uses the upper limits of EFIM, but works level by level. The extensions of a level are independent, so several processes can share the work. | `#` <br> `# How it works`<br>`# - This is the parallel version of EFIM, in the folder parallel.`<br>`# - It uses the upper limits of EFIM, but works level by level.`<br>`# - The extensions of a level are independent, so several processes can share the` <br> `#   work.` |
| This is my example file. Each line is one transaction. It holds the items, their total utility, and the utility of every item. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.highUtilityPattern.parallel.efimparallel import efimParallel` |
| Then I create the miner, and give it my file, the minimum utility and the number of threads. | `miner = efimParallel("database.txt"`<br>`, minUtil=20`<br>`, threads=1)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 4 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and efim Parallel. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 4 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family highUtilityPattern --kind utility --minUtil 20` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
