# cuGPPMiner: partial periodic-frequent patterns

371 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you cu G P P Miner. |  |
| It is an algorithm of the Python library PAMI, and it finds partial periodic-frequent patterns on an NVIDIA graphics card. | `# cuGPPMiner: partial periodic-frequent patterns on an NVIDIA graphics card` |
| What are partial periodic-frequent patterns? A partial periodic-frequent pattern occurs often, and a chosen share of its gaps is short enough. A few longer gaps are allowed. This finds habits that are mostly regular, such as purchases or machine alarms with a few exceptions. |  |
| So how does it work? This algorithm runs on a graphics card. The transactions of every item are stored as bits. The support and the number of short gaps are computed for all candidates of a level in parallel. | `#` <br> `# How it works`<br>`# - This algorithm runs on a graphics card.`<br>`# - The transactions of every item are stored as bits.`<br>`# - The support and the number of short gaps are computed for all candidates of a` <br> `#   level in parallel.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| First, I install PAMI. I need the option G P U. | `pip install -q "pami[gpu]"` |
| Now I write the program. I import the class. | `from PAMI.partialPeriodicFrequentPattern.cuda.cuGPPMiner import cuGPPMiner` |
| Then I create the miner, and give it my file, the minimum support, the maximum period and the minimum periodic ratio. | `miner = cuGPPMiner("database.txt"`<br>`, minSup=3`<br>`, maxPer=2`<br>`, minPR=0.75)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| My program needs an NVIDIA graphics card, so I run it on a computer that has one. It works, and PAMI finds 5 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and cu G P P Miner. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 5 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family partialPeriodicFrequentPattern --minSup 3 --maxPer 2 --minPR 0.75` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. If I add the option G P U, it may also use the graphics card. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
