# FPPFPTwoPhase: fuzzy partial periodic-frequent patterns

354 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you F P P F P Two Phase. |  |
| It is an algorithm of the Python library PAMI, and it finds fuzzy partial periodic-frequent patterns. | `# FPPFPTwoPhase: fuzzy partial periodic-frequent patterns` |
| What are fuzzy partial periodic-frequent patterns? These fuzzy patterns must be frequent, and they must return after a short time often enough. Longer pauses are allowed. This suits measurements with a daily rhythm that is sometimes interrupted. |  |
| So how does it work? This algorithm works in two phases. It first finds all fuzzy frequent patterns, and then keeps those that return often enough. It is a baseline that shows what checking both conditions at once saves. | `#` <br> `# How it works`<br>`# - This algorithm works in two phases.`<br>`# - It first finds all fuzzy frequent patterns, and then keeps those that return` <br> `#   often enough.`<br>`# - It is a baseline that shows what checking both conditions at once saves.` |
| This is my example file. Each line is one transaction. It holds the fuzzy items, and the degree of every item. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPTwoPhase import FPPFPTwoPhase` |
| Then I create the miner, and give it my file, the minimum support, the maximum period and the minimum periodic support. | `miner = FPPFPTwoPhase("database.txt"`<br>`, minSup=1`<br>`, maxPer=1`<br>`, minPS=2)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 5 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and F P P F P Two Phase. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 5 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family fuzzyPartialPeriodicFrequentPattern --kind fuzzy --minSup 1 --maxPer 1 --minPS 2` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
