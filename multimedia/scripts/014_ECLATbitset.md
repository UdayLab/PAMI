# ECLATbitset: frequent patterns

319 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you ECLAT bitset. |  |
| It is an algorithm of the Python library PAMI, and it finds frequent patterns. | `# ECLATbitset: frequent patterns` |
| What are frequent patterns? A frequent pattern is a set of items that occur together in many transactions. The number of these transactions is called the support, and you choose the minimum support. A shop can see which products are bought together, and a hospital which symptoms appear together. |  |
| So how does it work? This version of ECLAT stores the transaction list of every pattern as a row of bits. Two patterns are joined by one bitwise operation, and the support is the number of ones. | `#` <br> `# How it works`<br>`# - This version of ECLAT stores the transaction list of every pattern as a row of` <br> `#   bits.`<br>`# - Two patterns are joined by one bitwise operation, and the support is the` <br> `#   number of ones.` |
| This is my example file. Each line is one transaction. It holds the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.frequentPattern.basic.ECLATbitset import ECLATbitset` |
| Then I create the miner, and give it my file and the minimum support. | `miner = ECLATbitset("database.txt"`<br>`, minSup=3)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 5 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and ECLAT bitset. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 5 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family frequentPattern --minSup 3` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
