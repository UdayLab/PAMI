# ADFPGrowth: frequent patterns

356 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you A D F P growth. |  |
| It is an algorithm of the Python library PAMI, and it finds frequent patterns with Apache Spark. | `# ADFPGrowth: frequent patterns with Apache Spark` |
| What are frequent patterns? A frequent pattern is a set of items that occur together in many transactions. The number of these transactions is called the support, and you choose the minimum support. A shop can see which products are bought together, and a hospital which symptoms appear together. |  |
| So how does it work? This is F P growth for a cluster with Apache Spark. It plans independent pieces of work before any tree is built, using estimates of cost and memory. Pieces that run out of memory are planned again. | `#` <br> `# How it works`<br>`# - This is FP growth for a cluster with Apache Spark.`<br>`# - It plans independent pieces of work before any tree is built, using estimates` <br> `#   of cost and memory.`<br>`# - Pieces that run out of memory are planned again.` |
| This is my example file. Each line is one transaction. It holds the items. |  |
| First, I install PAMI. I need the option spark, and Java. | `pip install -q "pami[spark]"` |
| Now I write the program. I import the class. | `from PAMI.frequentPattern.pyspark.ADFPGrowth import ADFPGrowth` |
| Then I create the miner, and give it my file, the minimum support and the number of workers. | `miner = ADFPGrowth("database.txt"`<br>`, minSup=3`<br>`, numWorkers=1)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 5 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and A D F P growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 5 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family frequentPattern --minSup 3` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. If I add the option spark, it may also use Apache Spark. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
