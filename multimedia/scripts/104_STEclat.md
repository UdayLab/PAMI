# STEclat: georeferenced partial periodic patterns

329 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you S T ECLAT. |  |
| It is an algorithm of the Python library PAMI, and it finds geo-referenced partial periodic patterns. | `# STEclat: georeferenced partial periodic patterns` |
| What are geo-referenced partial periodic patterns? These are sets of neighbouring places that are active together at short intervals many times, even if there are longer pauses. This suits air pollution, which often returns within a few hours, but not on every day. |  |
| So how does it work? S T ECLAT keeps the list of times of every place. It joins only neighbours, intersects their lists, and counts how many gaps are short enough. | `#` <br> `# How it works`<br>`# - STEclat keeps the list of times of every place.`<br>`# - It joins only neighbours, intersects their lists, and counts how many gaps are` <br> `#   short enough.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| This second file says which items are neighbours. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.georeferencedPartialPeriodicPattern.basic.STEclat import STEclat` |
| Then I create the miner, and give it my file, a file of neighbours, the minimum periodic support and the maximum period. | `miner = STEclat("database.txt"`<br>`, nFile="neighbours.txt"`<br>`, minPS=2`<br>`, maxPer=2)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 8 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. Then I add the second file. |  |
| Now I click Run an algorithm. I choose the patterns, and S T ECLAT. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 8 patterns. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family georeferencedPartialPeriodicPattern --nFile neighbours.txt --minPS 2 --maxPer 2` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
