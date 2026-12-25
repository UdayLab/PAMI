"""graphTransactionExtras: access to and plots of the graphs of a graph database.

The graphs are read by the class :class:`GraphTransactionExtras`.
"""

import matplotlib.pyplot as plt
import networkx as nx
from PAMI.subgraphMining.basic import abstract as _ab


class GraphTransactionExtras:
    r"""Read the graphs of a graph database, retrieve them by identifier and plot them.

    The graphs are read when the object is created, into the graph objects that the subgraph miners of PAMI use
    (:class:`PAMI.subgraphMining.basic.graph.Graph`).

    Parameters
    ----------
    filePath : str
        Name of a graph database in the traditional format (see Notes); the vertex and edge labels must be integers.

    Attributes
    ----------
    graphs : list of PAMI.subgraphMining.basic.graph.Graph
        The graphs of the database, in the order of the file.

    See Also
    --------
    PAMI.extras.graph.GraphConvertor.GraphConvertor : Converts a graph database to and from the compressed format.
    PAMI.extras.visualize.graphs.graphDatabase : Plots all graphs of a database in one figure.

    Notes
    -----
    A graph database in the traditional (gSpan) text format: a graph starts with the line ``t # <graph id>``,
    followed by one line ``v <vertex id> <vertex label>`` per vertex and one line
    ``e <vertex id> <vertex id> <edge label>`` per edge; the fields are separated by single spaces.

    Examples
    --------
    >>> _ = open("graphs.txt", "w").write(
    ...     "t # 0\nv 0 1\nv 1 2\nv 2 1\ne 0 1 5\ne 1 2 6\n"
    ...     "t # 1\nv 0 1\nv 1 3\ne 0 1 5\n")
    >>> from PAMI.extras.graph.graphTransactionExtras import GraphTransactionExtras
    >>> database = GraphTransactionExtras("graphs.txt")
    >>> len(database.getAllGraphs())
    2
    >>> graph = database.getGraphById(0)
    >>> [(v.getId(), v.getLabel()) for v in graph.getAllVertices()]
    [(0, 1), (1, 2), (2, 1)]
    >>> database.getGraphById(7) is None
    True
    >>> database.plotGraphById(0)  # doctest: +SKIP
    """
    def __init__(self, filePath):
        self.filePath = filePath
        self.graphs = self.readGraphs()

    def readGraphs(self):
        """Read the graphs of the input file.

        Returns
        -------
        list of PAMI.subgraphMining.basic.graph.Graph
            The graphs, in the order of the file.
        """
        graphs = []
        with open(self.filePath, 'r') as br:
            vMap = {}
            gId = None

            for line in br:
                line = line.strip()

                if line.startswith("t"):
                    if vMap:  # If vMap is not empty, it means a graph was read
                        graphs.append(_ab.Graph(gId, vMap))
                        vMap = {}  # Reset for the next graph

                    gId = int(line.split(" ")[2])

                elif line.startswith("v"):
                    items = line.split(" ")
                    vId = int(items[1])
                    vLabel = int(items[2])
                    vMap[vId] = _ab.Vertex(vId, vLabel)

                elif line.startswith("e"):
                    items = line.split(" ")
                    v1 = int(items[1])
                    v2 = int(items[2])
                    eLabel = int(items[3])
                    e = _ab.Edge(v1, v2, eLabel)
                    vMap[v1].addEdge(e)
                    vMap[v2].addEdge(e)

            if vMap:
                graphs.append(_ab.Graph(gId, vMap))

        return graphs

    def getGraphById(self, graphId):
        """Return the graph with a given identifier.

        Parameters
        ----------
        graphId : int
            Identifier of the graph, as in its line ``t # <graph id>``.

        Returns
        -------
        PAMI.subgraphMining.basic.graph.Graph or None
            The graph, or None if no graph has the identifier.
        """
        for graph in self.graphs:
            if graph.getId() == graphId:
                return graph
        return None

    def getAllGraphs(self):
        """Return all graphs of the database.

        Returns
        -------
        list of PAMI.subgraphMining.basic.graph.Graph
            The graphs, in the order of the file.
        """
        return self.graphs

    def plotGraphById(self, graphId):
        """Plot a graph with networkx and matplotlib, with its vertex and edge labels, and show it.

        If no graph has the identifier, a message is printed.

        Parameters
        ----------
        graphId : int
            Identifier of the graph.

        Returns
        -------
        None
        """
        graph = self.getGraphById(graphId)
        if not graph:
            print(f"Graph with ID {graphId} not found.")
            return

        G = nx.Graph()

        for vertex in graph.getAllVertices():
            G.add_node(vertex.getId(), label=vertex.getLabel())
            for edge in vertex.getEdgeList():
                G.add_edge(edge.v1, edge.v2, label=edge.getEdgeLabel())

        pos = nx.spring_layout(G)  # You can use other layouts like circular_layout, shell_layout, etc.
        labels = nx.get_node_attributes(G, 'label')
        edge_labels = nx.get_edge_attributes(G, 'label')

        # Draw nodes
        nx.draw_networkx_nodes(G, pos, node_size=700, node_color='lightblue')

        # Draw edges
        nx.draw_networkx_edges(G, pos, width=2)

        # Draw node labels
        nx.draw_networkx_labels(G, pos, labels, font_size=12, font_color='black')

        # Draw edge labels
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red', font_size=10)

        plt.title(f"Graph ID {graphId}")
        plt.axis('off')  # Hide the axes
        plt.show()

