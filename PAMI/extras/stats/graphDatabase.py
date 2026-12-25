"""graphDatabase: statistics of a database of labelled graphs.

The statistics are computed by the class :class:`graphDatabase`.
"""

import networkx as nx
import matplotlib.pyplot as plt


def _label(text):
    """Return a vertex or edge label as an int when it is a whole number, else as the string itself."""
    try:
        return int(text)
    except ValueError:
        return text

class graphDatabase:


    r"""Statistics of a database of labelled graphs.

    A graph database is a collection of small graphs whose vertices and edges carry labels, as used by frequent subgraph
    miners such as gSpan. The constructor reads the database; the methods print the number of vertices and edges and the
    label sets of every graph, summarise them over the database and plot their distributions.

    Parameters
    ----------
    iFile : str
        Name of the input text file in the gSpan format: a line ``t # <id>`` starts a new graph, a line ``v <vertexId>
        <label>`` adds a vertex and a line ``e <vertexId1> <vertexId2> <label>`` adds an edge; vertex identifiers and
        integers; a label is kept as an int when it is a whole number and as a str otherwise; other lines are ignored.

    Attributes
    ----------
    graphs : list of dict
        One dictionary per graph with the keys ``'vertices'``, a list of ``(vertexId, label)`` tuples, and ``'edges'``,
        a list of ``(vertexId1, vertexId2, label)`` tuples.
    nodes_per_graph, edges_per_graph : list of int
        The numbers of vertices and edges of every graph; set by the constructor.

    See Also
    --------
    PAMI.extras.graph.graphTransactionExtras : Utilities for graph transactions.

    Examples
    --------
    >>> from PAMI.extras.stats.graphDatabase import graphDatabase
    >>> _ = open("graphs.txt", "w").write(
    ...     "t # 0\nv 0 1\nv 1 2\nv 2 1\ne 0 1 5\ne 1 2 5\nt # 1\nv 0 1\nv 1 3\ne 0 1 6\n")
    >>> stats = graphDatabase("graphs.txt")
    >>> stats.printGraphDatabaseStatistics()
    average_nodes: 2.5
    average_edges: 1.5
    max_nodes: 3
    min_nodes: 2
    max_edges: 2
    min_edges: 1
    total_unique_vertex_labels: 3
    total_unique_edge_labels: 2
    >>> stats.printIndividualGraphStats()
    Graph 0:
      Number of vertices: 3
      Number of edges: 2
      Unique vertex labels: {1, 2}
      Unique edge labels: {5}
    Graph 1:
      Number of vertices: 2
      Number of edges: 1
      Unique vertex labels: {1, 3}
      Unique edge labels: {6}
    >>> stats.plotNodeDistribution()  # doctest: +SKIP
    """
    def __init__(self, iFile):
        self.graphs = []
        current_graph = {'vertices': [], 'edges': []}
        self.edges_per_graph = None
        self.nodes_per_graph = None

        with open(iFile, 'r') as file:
            for line in file:
                if line.startswith('t #'):
                    if current_graph['vertices'] or current_graph['edges']:
                        self.graphs.append(current_graph)
                        current_graph = {'vertices': [], 'edges': []}
                elif line.startswith('v'):
                    _, v_id, label = line.split()
                    current_graph['vertices'].append((int(v_id), _label(label)))
                elif line.startswith('e'):
                    _, v1, v2, label = line.split()
                    current_graph['edges'].append((int(v1), int(v2), _label(label)))

        if current_graph['vertices'] or current_graph['edges']:
            self.graphs.append(current_graph)
        self.nodes_per_graph = [len(graph['vertices']) for graph in self.graphs]
        self.edges_per_graph = [len(graph['edges']) for graph in self.graphs]

    def printIndividualGraphStats(self):
        """Print the numbers of vertices and edges and the label sets of every graph.

        Returns
        -------
        None
        """
        for i, graph in enumerate(self.graphs):
            print(f"Graph {i}:")
            num_vertices = len(graph['vertices'])
            num_edges = len(graph['edges'])
            vertex_labels = set(label for _, label in graph['vertices'])
            edge_labels = set(label for _, _, label in graph['edges'])

            print(f"  Number of vertices: {num_vertices}")
            print(f"  Number of edges: {num_edges}")
            print(f"  Unique vertex labels: {vertex_labels}")
            print(f"  Unique edge labels: {edge_labels}")

    def printGraphDatabaseStatistics(self):
        """Print the average, maximum and minimum numbers of vertices and edges of a graph and the numbers of distinct
        vertex and edge labels.

        Returns
        -------
        None
        """
        total_nodes = 0
        total_edges = 0
        vertex_labels = set()
        edge_labels = set()
        
        self.nodes_per_graph = [len(graph['vertices']) for graph in self.graphs]
        self.edges_per_graph = [len(graph['edges']) for graph in self.graphs]
        
        for graph in self.graphs:
            total_nodes += len(graph['vertices'])
            total_edges += len(graph['edges'])
            
            for vertex in graph['vertices']:
                vertex_labels.add(vertex[1])  
                
            for edge in graph['edges']:
                edge_labels.add(edge[2])  

        average_nodes = sum(self.nodes_per_graph) / len(self.graphs) if self.graphs else 0
        average_edges = sum(self.edges_per_graph) / len(self.graphs) if self.graphs else 0
        max_nodes = max(self.nodes_per_graph) if self.graphs else 0
        min_nodes = min(self.nodes_per_graph) if self.graphs else 0
        max_edges = max(self.edges_per_graph) if self.graphs else 0
        min_edges = min(self.edges_per_graph) if self.graphs else 0
        total_unique_vertex_labels = len(vertex_labels)
        total_unique_edge_labels = len(edge_labels)

        print(f'average_nodes: {average_nodes}')
        print(f'average_edges: {average_edges}')
        print(f'max_nodes: {max_nodes}')
        print(f'min_nodes: {min_nodes}')
        print(f'max_edges: {max_edges}')
        print(f'min_edges: {min_edges}')
        print(f'total_unique_vertex_labels: {total_unique_vertex_labels}')
        print(f'total_unique_edge_labels: {total_unique_edge_labels}')

    def plotNodeDistribution(self, *, interactive=False):
        """Plot the histogram of the number of vertices per graph.

        Parameters
        ----------
        interactive : bool, default=False
            If True, draw a plotly histogram with hover and zoom; otherwise a matplotlib histogram.

        Returns
        -------
        None
        """
        if interactive:
            import plotly.express as px

            counts = self.nodes_per_graph
            px.histogram(x=counts, nbins=max(20, len(set(counts))),
                         labels={'x': 'Number of nodes'},
                         title='Distribution of nodes per graph').show()
            return
        
        plt.figure(figsize=(6, 4))
        plt.hist(self.nodes_per_graph, bins=max(20, len(set(self.nodes_per_graph))), edgecolor='black')
        plt.title('Distribution of Nodes per Graph')
        plt.xlabel('Number of Nodes')
        plt.ylabel('Frequency')
        plt.tight_layout()
        plt.show()

    def plotEdgeDistribution(self, *, interactive=False):
        """Plot the histogram of the number of edges per graph.

        Parameters
        ----------
        interactive : bool, default=False
            If True, draw a plotly histogram with hover and zoom; otherwise a matplotlib histogram.

        Returns
        -------
        None
        """
        if interactive:
            import plotly.express as px

            counts = self.edges_per_graph
            px.histogram(x=counts, nbins=max(20, len(set(counts))),
                         labels={'x': 'Number of edges'},
                         title='Distribution of edges per graph').show()
            return
        
        plt.figure(figsize=(6, 4))
        plt.hist(self.edges_per_graph, bins=max(20, len(set(self.edges_per_graph))), edgecolor='black')
        plt.title('Distribution of Edges per Graph')
        plt.xlabel('Number of Edges')
        plt.ylabel('Frequency')
        plt.tight_layout()
        plt.show()
        

if __name__ == '__main__':
    import sys

    if len(sys.argv) != 2:
        print("Usage: python -m PAMI.extras.stats.graphDatabase inputFile")
        sys.exit(1)
    obj = graphDatabase(sys.argv[1])
    obj.printGraphDatabaseStatistics()
    obj.printIndividualGraphStats()
    obj.plotNodeDistribution()
    obj.plotEdgeDistribution()