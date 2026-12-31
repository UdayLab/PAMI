# Muse: frequent subgraphs in uncertain graphs

330 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you Muse. |  |
| It is an algorithm of the Python library PAMI, and it finds frequent subgraphs in uncertain graphs. | `# Muse: frequent subgraphs in uncertain graphs` |
| What are frequent subgraphs in uncertain graphs? Here the edges of the graphs exist only with a probability. A pattern is a structure with a high expected support. This suits networks whose connections are not certain, such as interactions between proteins. |  |
| So how does it work? The exact expected support is very hard to compute. MUSE encloses it in a narrow interval instead, and decides with this interval. You choose how narrow it has to be. The thresholds are given when you start the mining. | `#` <br> `# How it works`<br>`# - The exact expected support is very hard to compute.`<br>`# - MUSE encloses it in a narrow interval instead, and decides with this interval.`<br>`# - You choose how narrow it has to be.`<br>`# - The thresholds are given when you start the mining.` |
| This is my example file. A line with T starts a new graph. The lines with V are its nodes, and the lines with E are its edges. The last number of an edge is its probability. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.uncertainGraphMining.muse.muse import Muse` |
| Then I create the miner, and give it my file. | `miner = Muse("graphs.txt")` |
| I call mine, with the minimum support. | `miner.mine(minSup=0.25)` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatterns())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 4 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and Muse. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 4 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database graphs.txt --family uncertainGraphMining --kind graph --minSup 0.25` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
