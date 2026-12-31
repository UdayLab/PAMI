# spatialPrefixSpan: spatial sequential patterns

353 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you spatial Prefix Span. |  |
| It is an algorithm of the Python library PAMI, and it finds spatial sequential patterns. | `# spatialPrefixSpan: spatial sequential patterns` |
| What are spatial sequential patterns? These are ordered lists of places that occur in many sequences, and whose places are all neighbours of each other. This shows, for example, the order in which neighbouring roads become congested. |  |
| So how does it work? This algorithm extends PrefixSpan. For every beginning of a sequence it looks only at what follows, and it adds a place only if the place is a neighbour of all others in the sequence. You can also limit the length and the gaps. | `#` <br> `# How it works`<br>`# - This algorithm extends PrefixSpan.`<br>`# - For every beginning of a sequence it looks only at what follows, and it adds a` <br> `#   place only if the place is a neighbour of all others in the sequence.`<br>`# - You can also limit the length and the gaps.` |
| This is my example file. Each line is one sequence. Minus one ends a step, and minus two ends the sequence. |  |
| This second file says which items are neighbours. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.sequentialSpatialPattern.basic.spatialPrefixSpan import spatialPrefixSpan` |
| Then I create the miner, and give it my file, a file of neighbours and the minimum support. | `miner = spatialPrefixSpan("database.txt"`<br>`,` <br> `                          nFile="neighbours.txt"`<br>`,` <br> `                          minSup=2)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 9 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. Then I add the second file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and spatial Prefix Span. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 9 patterns. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family sequentialSpatialPattern --kind sequence --nFile neighbours.txt --minSup 2` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
