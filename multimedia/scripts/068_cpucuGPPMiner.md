# cpucuGPPMiner: partial periodic patterns

373 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you C P U cu G P P Miner. |  |
| It is an algorithm of the Python library PAMI, and it finds partial periodic patterns on an NVIDIA graphics card. | `# cpucuGPPMiner: partial periodic patterns on an NVIDIA graphics card` |
| What are partial periodic patterns? A partial periodic pattern returns within a chosen period many times, but it may also pause for longer. Real behaviour is rarely perfect. A customer who shops every week, except during holidays, is still found. |  |
| So how does it work? This algorithm runs on a graphics card, and reads databases that are already stored as bits. The processor reads the file and copies it to the card, where all candidates of a level are computed in parallel. | `#` <br> `# How it works`<br>`# - This algorithm runs on a graphics card, and reads databases that are already` <br> `#   stored as bits.`<br>`# - The processor reads the file and copies it to the card, where all candidates` <br> `#   of a level are computed in parallel.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| First, I install PAMI. I need the option G P U. | `pip install -q "pami[gpu]"` |
| Now I write the program. I import the class. | `from PAMI.partialPeriodicPattern.cuda.cpucuGPPMiner import cpucuGPPMiner` |
| Then I create the miner, and give it my file, the minimum periodic support and the maximum period. | `miner = cpucuGPPMiner("database.txt"`<br>`, minPS=2`<br>`, maxPer=2)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| My program needs an NVIDIA graphics card, so I run it on a computer that has one. It works, and PAMI finds 3 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and C P U cu G P P Miner. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 3 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family partialPeriodicPattern --minPS 2 --maxPer 2` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. If I add the option G P U, it may also use the graphics card. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
