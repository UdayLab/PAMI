# BinaryApriori: frequent patterns

355 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you Binary Apriori. |  |
| It is an algorithm of the Python library PAMI, and it finds frequent patterns. | `# BinaryApriori: frequent patterns` |
| What are frequent patterns? A frequent pattern is a set of items that occur together in many transactions. The number of these transactions is called the support, and you choose the minimum support. A shop can see which products are bought together, and a hospital which symptoms appear together. |  |
| So how does it work? This version of Apriori reads a table of zeros and ones directly, with one column for each item. Such tables are common in data science. The candidates of a level are counted together with fast bitwise operations. | `#` <br> `# How it works`<br>`# - This version of Apriori reads a table of zeros and ones directly, with one` <br> `#   column for each item.`<br>`# - Such tables are common in data science.`<br>`# - The candidates of a level are counted together with fast bitwise operations.` |
| This is my example file. Every column is an item. One means that the item is in the transaction, and zero means that it is not. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.frequentPattern.binary.BinaryApriori import BinaryApriori` |
| Then I create the miner, and give it my file and the minimum support. | `miner = BinaryApriori("database.txt"`<br>`, minSup=3)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 5 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and Binary Apriori. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 5 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family frequentPattern --output binary --minSup 3` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
