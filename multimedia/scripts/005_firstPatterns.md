# Your first patterns in Python

148 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome to PAMI. Your first patterns in Python. |  |
| We start with five receipts from a shop. I type them as a table. Each list holds the products of one receipt. | `import pandas as pd` <br> `` <br> `baskets = pd.DataFrame({"Transactions": [` <br> `    ["bread", "milk", "butter"],`<br>`["bread", "milk"],` <br> `    ["bread", "butter", "jam"],` <br> `    ["milk", "cereal"],` <br> `    ["bread", "milk", "butter", "jam"],` <br> `]})` |
| Then I import the algorithm F P growth. | `from PAMI.frequentPattern.basic.FPGrowth import FPGrowth` |
| I give it the data, and the minimum support. Three means: in at least three receipts. Then I call mine. | `miner = FPGrowth(baskets`<br>`, minSup=3)`<br>`miner.mine()` |
| I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Now I run the program, and here is the result. Bread is in four receipts. Bread and butter are together in three. | `python first.py` |
| To use your own file, give its name instead of the data, and the sign between the items. | `from PAMI.frequentPattern.basic.FPGrowth import FPGrowth` <br> `` <br> `miner = FPGrowth("purchases.csv", minSup=0.3, sep=",")` <br> `miner.mine()` |
| A whole number is a count, and a decimal number is a share of the data. Begin high, and lower the value step by step. A very low value can give millions of patterns. | `# minSup=3    in 3 transactions`<br>`# minSup=0.3  in 30 % of them`<br>`# Begin high, then lower it step by step` |
| Thank you for watching. |  |
