# lift: association rules

316 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you the lift program. |  |
| It is an algorithm of the Python library PAMI, and it finds association rules. | `# lift: association rules` |
| What are association rules? An association rule says: if these items occur, then those items occur too. Rules are made from frequent patterns that were found before. A shop can say how likely it is that a customer who buys bread also buys butter. |  |
| So how does it work? The lift compares how often the items occur together with how often they would do so by chance, and takes the ratio. A lift above one means that the items attract each other. | `#` <br> `# How it works`<br>`# - The lift compares how often the items occur together with how often they would` <br> `#   do so by chance, and takes the ratio.`<br>`# - A lift above one means that the items attract each other.` |
| This is my example file. It holds frequent patterns and their supports, which another algorithm of PAMI has saved. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.AssociationRules.basic.lift import lift` |
| Then I create the miner, and give it my file of patterns, the minimum lift and the number of transactions. | `miner = lift("frequentPatterns.txt"`<br>`, minLift=0.8`<br>`, dbLen=5)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the rules, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("rules.txt")` |
| Let us run it. It works, and PAMI finds 12 rules. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 rules.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and the lift program. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 12 patterns. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database frequentPatterns.txt --family AssociationRules --minLift 0.8 --dbLen 5` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
