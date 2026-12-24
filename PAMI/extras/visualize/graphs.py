"""graphs: plots of all graphs of a graph database.

The plots are drawn by the class :class:`graphDatabase`.
"""

import networkx as nx
import matplotlib.pyplot as plt

class graphDatabase:

    r"""Plots of all graphs of a graph database, e.g. the frequent subgraphs found by a miner.

    Every graph of the file is drawn with networkx, with its vertex and edge labels, in a grid of subplots titled
    "Frequent Subgraph 1", "Frequent Subgraph 2", ...; with ``interactive=True`` every graph is a separate plotly
    figure.

    Parameters
    ----------
    iFile : str
        Name of a graph database in the traditional format (see Notes), e.g. the output file of a subgraph miner of
        :mod:`PAMI.subgraphMining`.

    See Also
    --------
    PAMI.extras.graph.graphTransactionExtras.GraphTransactionExtras : Retrieves and plots one graph by identifier.
    PAMI.extras.graph.GraphConvertor.GraphConvertor : Converts a graph database to and from the compressed format.

    Notes
    -----
    A graph database in the traditional (gSpan) text format: a graph starts with the line ``t # <graph id>``,
    followed by one line ``v <vertex id> <vertex label>`` per vertex and one line
    ``e <vertex id> <vertex id> <edge label>`` per edge; the fields are separated by single spaces. Any other line, e.g. a support line written by a miner, is ignored. The file must
    contain at least one graph.

    Examples
    --------
    >>> _ = open("graphs.txt", "w").write(
    ...     "t # 0\nv 0 1\nv 1 2\nv 2 1\ne 0 1 5\ne 1 2 6\n"
    ...     "t # 1\nv 0 1\nv 1 3\ne 0 1 5\n")
    >>> from PAMI.extras.visualize.graphs import graphDatabase
    >>> graphDatabase("graphs.txt").savefig("subgraphs.png")
    >>> graphDatabase("graphs.txt").plot()  # doctest: +SKIP
    """
    def __init__(self, iFile) ->  None:
        self.iFile = iFile

    def plot(self, *, interactive=False):
        """Draw all graphs of the file and show them.

        Parameters
        ----------
        interactive : bool, default=False
            If True, show every graph as an interactive plotly figure (vertex positions from a spring layout with seed 42); otherwise draw a grid of matplotlib subplots.

        Returns
        -------
        None
        """
        with open(self.iFile, 'r') as file:
            lines = file.readlines()

        current_graph = None
        graphs = []
        vertex_labels = {}
        edge_labels = {}

        for line in lines:
            if line.startswith('t #'):
                if current_graph is not None:
                    graphs.append((current_graph, vertex_labels, edge_labels))
                current_graph = nx.Graph()
                vertex_labels = {}
                edge_labels = {}
            elif line.startswith('v'):
                _, vertex_id, label = line.split()
                current_graph.add_node(int(vertex_id))
                vertex_labels[int(vertex_id)] = label
            elif line.startswith('e'):
                _, source, target, label = line.split()
                current_graph.add_edge(int(source), int(target))
                edge_labels[(int(source), int(target))] = label

        if current_graph is not None:
            graphs.append((current_graph, vertex_labels, edge_labels))

        if interactive:
            import plotly.graph_objects as go

            for i, (graph, vertex_labels, edge_labels) in enumerate(graphs, start=1):
                positions = nx.spring_layout(graph, seed=42)
                fig = go.Figure()
                edge_x, edge_y = [], []
                mid_x, mid_y, labels = [], [], []
                for (u, v), label in edge_labels.items():
                    x0, y0 = positions[u]
                    x1, y1 = positions[v]
                    edge_x.extend([x0, x1, None])
                    edge_y.extend([y0, y1, None])
                    mid_x.append((x0 + x1) / 2)
                    mid_y.append((y0 + y1) / 2)
                    labels.append(label)
                fig.add_scatter(x=edge_x, y=edge_y, mode='lines', hoverinfo='skip')
                fig.add_scatter(x=mid_x, y=mid_y, mode='text', text=labels,
                                hovertemplate='Edge: %{text}<extra></extra>')
                fig.add_scatter(x=[positions[v][0] for v in graph],
                                y=[positions[v][1] for v in graph], customdata=list(graph),
                                text=[vertex_labels.get(v, str(v)) for v in graph],
                                mode='markers+text', textposition='top center',
                                hovertemplate='Vertex %{customdata}: %{text}<extra></extra>')
                fig.update_layout(title=f'Frequent Subgraph {i}', showlegend=False)
                fig.update_xaxes(visible=False)
                fig.update_yaxes(visible=False, scaleanchor='x')
                fig.show()
            return

        n_rows = int(len(graphs) ** 0.5)
        n_cols = (len(graphs) // n_rows) + (len(graphs) % n_rows > 0)

        plt.figure(figsize=(n_cols * 4, n_rows * 4))

        for i, (graph, vertex_labels, edge_labels) in enumerate(graphs):
            ax = plt.subplot(n_rows, n_cols, i + 1)
            pos = nx.spring_layout(graph)
            nx.draw(graph, pos, labels=vertex_labels, ax=ax, with_labels=True, node_color='lightblue',
                    node_size=500, font_size=10, font_weight='bold')
            nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, ax=ax, font_color='black')
            ax.set_title(f"Frequent Subgraph {i + 1}")

        plt.tight_layout()
        plt.show()
    
    def savefig(self,path):
        """Draw all graphs of the file in a grid of matplotlib subplots and save the figure.

        Parameters
        ----------
        path : str
            Name of the output file; its extension selects the image format.

        Returns
        -------
        None
        """
        with open(self.iFile, 'r') as file:
            lines = file.readlines()

        current_graph = None
        graphs = []
        vertex_labels = {}
        edge_labels = {}

        for line in lines:
            if line.startswith('t #'):
                if current_graph is not None:
                    graphs.append((current_graph, vertex_labels, edge_labels))
                current_graph = nx.Graph()
                vertex_labels = {}
                edge_labels = {}
            elif line.startswith('v'):
                _, vertex_id, label = line.split()
                current_graph.add_node(int(vertex_id))
                vertex_labels[int(vertex_id)] = label
            elif line.startswith('e'):
                _, source, target, label = line.split()
                current_graph.add_edge(int(source), int(target))
                edge_labels[(int(source), int(target))] = label

        if current_graph is not None:
            graphs.append((current_graph, vertex_labels, edge_labels))

        n_rows = int(len(graphs) ** 0.5)
        n_cols = (len(graphs) // n_rows) + (len(graphs) % n_rows > 0)

        plt.figure(figsize=(n_cols * 4, n_rows * 4))

        for i, (graph, vertex_labels, edge_labels) in enumerate(graphs):
            ax = plt.subplot(n_rows, n_cols, i + 1)
            pos = nx.spring_layout(graph)
            nx.draw(graph, pos, labels=vertex_labels, ax=ax, with_labels=True, node_color='lightblue',
                    node_size=500, font_size=10, font_weight='bold')
            nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, ax=ax, font_color='black')
            ax.set_title(f"Frequent Subgraph {i + 1}")

        plt.tight_layout()
        plt.savefig(path)