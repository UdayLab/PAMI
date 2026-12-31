# parallelPFPGrowth: periodic-frequent patterns

352 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you parallel P F P growth. |  |
| It is an algorithm of the Python library PAMI, and it finds periodic-frequent patterns with Apache Spark. | `# parallelPFPGrowth: periodic-frequent patterns with Apache Spark` |
| What are periodic-frequent patterns? A periodic-frequent pattern occurs often and regularly: the gap between two occurrences is never longer than the maximum period that you choose. This shows which products are bought together every week, or which streets are congested together at regular intervals. |  |
| So how does it work? This algorithm finds periodic-frequent patterns on a cluster with Apache Spark. One pass finds the periodic items. The data are then divided among the workers, and each one builds and mines its own tree. | `#` <br> `# How it works`<br>`# - This algorithm finds periodic-frequent patterns on a cluster with Apache` <br> `#   Spark.`<br>`# - One pass finds the periodic items.`<br>`# - The data are then divided among the workers, and each one builds and mines its` <br> `#   own tree.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| First, I install PAMI. I need the option spark, and Java. | `pip install -q "pami[spark]"` |
| Now I write the program. I import the class. | `from PAMI.periodicFrequentPattern.basic.parallelPFPGrowth import parallelPFPGrowth` |
| Then I create the miner, and give it my file, the minimum support, the maximum period and the number of workers. | `miner = parallelPFPGrowth("database.txt"`<br>`,` <br> `                          minSup=3`<br>`,` <br> `                          maxPer=2`<br>`,` <br> `                          numWorkers=1)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 3 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and parallel P F P growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 3 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family periodicFrequentPattern --minSup 3 --maxPer 2` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. If I add the option spark, it may also use Apache Spark. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
