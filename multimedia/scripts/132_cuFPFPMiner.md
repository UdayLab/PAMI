# cuFPFPMiner: fuzzy periodic-frequent patterns

383 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you cu F P F P Miner. |  |
| It is an algorithm of the Python library PAMI, and it finds fuzzy periodic-frequent patterns on an NVIDIA graphics card. | `# cuFPFPMiner: fuzzy periodic-frequent patterns on an NVIDIA graphics card` |
| What are fuzzy periodic-frequent patterns? These patterns describe values in words, such as low or high, and they must occur often and at regular intervals. This can show that high humidity and low wind return together again and again. |  |
| So how does it work? This algorithm runs on a graphics card. It works level by level, and computes the fuzzy support and the longest gap of all candidates in parallel. It keeps every region of every item. | `#` <br> `# How it works`<br>`# - This algorithm runs on a graphics card.`<br>`# - It works level by level, and computes the fuzzy support and the longest gap of` <br> `#   all candidates in parallel.`<br>`# - It keeps every region of every item.` |
| This is my example file. Each line is one transaction. It holds the fuzzy items, and the degree of every item. |  |
| First, I install PAMI. I need the option G P U. | `pip install -q "pami[gpu]"` |
| Now I write the program. I import the class. | `from PAMI.fuzzyPeriodicFrequentPattern.cuda.cuFPFPMiner import cuFPFPMiner` |
| Then I create the miner, and give it my file, the minimum support and the maximum period. | `miner = cuFPFPMiner("database.txt"`<br>`, minSup=2`<br>`, maxPer=3)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| My program needs an NVIDIA graphics card, so I run it on a computer that has one. It works, and PAMI finds 5 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and cu F P F P Miner. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 5 patterns. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family fuzzyPeriodicFrequentPattern --kind fuzzy --minSup 2 --maxPer 3` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. If I add the option G P U, it may also use the graphics card. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
