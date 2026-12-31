# GSpan: frequent subgraphs

311 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you g Span. |  |
| It is an algorithm of the Python library PAMI, and it finds frequent subgraphs. | `# GSpan: frequent subgraphs` |
| What are frequent subgraphs? A frequent subgraph is a structure of nodes and edges that occurs in many graphs. In chemistry, this shows which structures many molecules have in common. |  |
| So how does it work? g Span gives every structure a unique code, and grows the structures edge by edge in the order of these codes. Every structure is therefore made only once, and no two candidates have to be compared. | `#` <br> `# How it works`<br>`# - GSpan gives every structure a unique code, and grows the structures edge by` <br> `#   edge in the order of these codes.`<br>`# - Every structure is therefore made only once, and no two candidates have to be` <br> `#   compared.` |
| This is my example file. A line with T starts a new graph. The lines with V are its nodes, and the lines with E are its edges. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.subgraphMining.basic.gspan import GSpan` |
| Then I create the miner, and give it my file and the minimum support. | `miner = GSpan("graphs.txt"`<br>`, minSup=0.6)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatterns())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 4 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and g Span. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 4 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database graphs.txt --family subgraphMining --kind graph --minSup 0.6` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
