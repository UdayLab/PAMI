# leverage: association rules

312 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you the leverage program. |  |
| It is an algorithm of the Python library PAMI, and it finds association rules. | `# leverage: association rules` |
| What are association rules? An association rule says: if these items occur, then those items occur too. Rules are made from frequent patterns that were found before. A shop can say how likely it is that a customer who buys bread also buys butter. |  |
| So how does it work? The leverage compares how often the items occur together with how often they would do so by chance, and takes the difference. It favours rules that concern many transactions. | `#` <br> `# How it works`<br>`# - The leverage compares how often the items occur together with how often they` <br> `#   would do so by chance, and takes the difference.`<br>`# - It favours rules that concern many transactions.` |
| This is my example file. It holds frequent patterns and their supports, which another algorithm of PAMI has saved. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.AssociationRules.basic.leverage import leverage` |
| Then I create the miner, and give it my file of patterns, the minimum leverage and the number of transactions. | `miner = leverage("frequentPatterns.txt"`<br>`, minLev=-0.1`<br>`, dbLen=5)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the rules, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("rules.txt")` |
| Let us run it. It works, and PAMI finds 12 rules. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 rules.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and the leverage program. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 12 patterns. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database frequentPatterns.txt --family AssociationRules --minLev -0.1 --dbLen 5` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
