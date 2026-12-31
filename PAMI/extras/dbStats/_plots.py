"""The graphs and the terminal program that the classes of database statistics share."""

import sys

# (name of the output file, title, label of the x axis, label of the y axis)
FREQUENCY_RANGES = ("frequency", "Item frequency distribution", "Item frequency (upper bound of the range)",
                    "Number of items")
ITEM_FREQUENCIES = ("frequency", "Item frequencies", "Item rank", "Frequency (number of transactions)")
TRANSACTION_LENGTHS = ("length", "Transaction length distribution", "Transaction length (number of items)",
                       "Number of transactions")
SEQUENCE_LENGTHS = ("length", "Sequence length distribution", "Sequence length (number of items)",
                    "Number of sequences")


def plotStatistics(graphs, oFile=None, interactive=False):
    """Draw one line graph for every pair (data, description), where a description is a tuple such as
    :data:`TRANSACTION_LENGTHS`, and save them if ``oFile`` is given."""
    import PAMI.extras.graph.plotLineGraphFromDictionary as lineGraph
    from PAMI.extras.graph._style import namedPath

    for data, (name, title, xlabel, ylabel) in graphs:
        graph = lineGraph.plotLineGraphFromDictionary(data, 100, 0, title, xlabel, ylabel, interactive=interactive)
        if oFile is not None:
            graph.save(namedPath(oFile, name))


def runProgram(statistics, module):
    """Print the statistics of the database named on the command line and show its graphs.

    ``statistics`` is the class, and ``module`` its module, which the usage message names.
    """
    if len(sys.argv) not in (2, 3):
        print(f"Usage: python -m {module} inputFile [sep]")
        sys.exit(1)
    database = statistics(*sys.argv[1:])
    database.run()
    if database.getDatabaseSize() == 0:
        print("No data found in the database.")
        return
    database.printStats()
    database.plotGraphs()

    import matplotlib.pyplot as plt
    if plt.get_fignums():
        plt.show()
