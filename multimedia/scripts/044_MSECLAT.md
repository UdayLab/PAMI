# MSECLAT: frequent patterns with multiple minimum supports

346 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you M S ECLAT. |  |
| It is an algorithm of the Python library PAMI, and it finds frequent patterns with multiple minimum supports. | `# MSECLAT: frequent patterns with multiple minimum supports` |
| What are frequent patterns with multiple minimum supports? Here every item has its own minimum support, and a pattern must reach the lowest one of its items. Rare but important items, such as jewellery in a department store, are then not lost behind everyday products. |  |
| So how does it work? This algorithm keeps the list of transactions of every pattern, as ECLAT does. A pattern is extended while it reaches the lowest minimum support of all items, and reported only if it reaches its own. | `#` <br> `# How it works`<br>`# - This algorithm keeps the list of transactions of every pattern, as ECLAT does.`<br>`# - A pattern is extended while it reaches the lowest minimum support of all` <br> `#   items, and reported only if it reaches its own.` |
| This is my example file. Each line is one transaction. It holds the items. |  |
| This second file holds the minimum support of every item. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.multipleMinimumSupportBasedFrequentPattern.basic.MSECLAT import MSECLAT` |
| Then I create the miner, and give it my file and a file with the minimum support of every item. | `miner = MSECLAT("database.txt"`<br>`, MIS="minimumSupports.txt")` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 7 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. Then I add the second file. |  |
| Now I click Run an algorithm. I choose the patterns, and M S ECLAT. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 7 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family multipleMinimumSupportBasedFrequentPattern --MIS minimumSupports.txt` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
