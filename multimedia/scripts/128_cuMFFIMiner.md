# cuMFFIMiner: fuzzy frequent patterns

392 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you cu M F F I Miner. |  |
| It is an algorithm of the Python library PAMI, and it finds fuzzy frequent patterns on an NVIDIA graphics card. | `# cuMFFIMiner: fuzzy frequent patterns on an NVIDIA graphics card` |
| What are fuzzy frequent patterns? Here an item is not only present or absent. It has a degree in a region, such as low or high, and the support of a pattern adds up these degrees. Quantities and measurements then give patterns in words, such as high humidity together with low wind. |  |
| So how does it work? This algorithm runs on a graphics card and keeps every region of every item. The candidates of a level are computed in batches from rows of degrees. | `#` <br> `# How it works`<br>`# - This algorithm runs on a graphics card and keeps every region of every item.`<br>`# - The candidates of a level are computed in batches from rows of degrees.` |
| This is my example file. Each line is one transaction. It holds the fuzzy items, and the degree of every item. |  |
| First, I install PAMI. I need the option G P U. | `pip install -q "pami[gpu]"` |
| Now I write the program. I import the class. | `from PAMI.fuzzyFrequentPattern.cuda.cuMFFIMiner import cuMFFIMiner` |
| Then I create the miner, and give it my file and the minimum support. | `miner = cuMFFIMiner("database.txt"`<br>`, minSup=1)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| My program needs an NVIDIA graphics card, so I run it on a computer that has one. It works, and PAMI finds 16 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and cu M F F I Miner. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 16 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family fuzzyFrequentPattern --kind fuzzy --minSup 1` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. If I add the option G P U, it may also use the graphics card. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
