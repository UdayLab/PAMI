# cudaEclatGCT: frequent patterns

391 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you cuda ECLAT G C T. |  |
| It is an algorithm of the Python library PAMI, and it finds frequent patterns on an NVIDIA graphics card. | `# cudaEclatGCT: frequent patterns on an NVIDIA graphics card` |
| What are frequent patterns? A frequent pattern is a set of items that occur together in many transactions. The number of these transactions is called the support, and you choose the minimum support. A shop can see which products are bought together, and a hospital which symptoms appear together. |  |
| So how does it work? This program keeps the database on the graphics card as a table of items and transactions. It joins two patterns only if they share all items but the last, as ECLAT does, so every candidate is made only once. | `#` <br> `# How it works`<br>`# - This program keeps the database on the graphics card as a table of items and` <br> `#   transactions.`<br>`# - It joins two patterns only if they share all items but the last, as ECLAT` <br> `#   does, so every candidate is made only once.` |
| This is my example file. Each line is one transaction. It holds the items. |  |
| First, I install PAMI. I need the option G P U. | `pip install -q "pami[gpu]"` |
| Now I write the program. I import the class. | `from PAMI.frequentPattern.cuda.cudaEclatGCT import cudaEclatGCT` |
| Then I create the miner, and give it my file and the minimum support. | `miner = cudaEclatGCT("database.txt"`<br>`, minSup=3)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| My program needs an NVIDIA graphics card, so I run it on a computer that has one. It works, and PAMI finds 5 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and cuda ECLAT G C T. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 5 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family frequentPattern --minSup 3` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. If I add the option G P U, it may also use the graphics card. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
