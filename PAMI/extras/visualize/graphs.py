"""graphs: plots of all graphs of a graph database.

The plots are drawn by the class :class:`graphDatabase`.
"""

import networkx as nx
from PAMI.extras.graph._style import (INK, MUTED_INK, NODE_FILL, PALETTE, drawLabelledGraph, figureStyle, finishFigure,
                                      finishInteractive, namedPath, plotlyTemplate)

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
    ``e <vertex id> <vertex id> <edge label>`` per edge; the fields are separated by single spaces. Any other line, e.g. a support line written by a miner, is ignored. A file
    without any graph makes :meth:`plot` and :meth:`savefig` raise ``ValueError``.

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

    def _readGraphs(self) -> list:
        """Return the graphs of the file as (graph, vertex labels, edge labels) tuples.

        Raises
        ------
        ValueError
            If the file contains no graph.
        """
        with open(self.iFile, 'r', encoding='utf-8-sig') as file:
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
        if not graphs:
            raise ValueError("the file " + str(self.iFile) + " contains no graph")
        return graphs

    def _drawGraphs(self, graphs):
        """Return a matplotlib figure with the graphs in a grid of subplots."""
        rows = int(len(graphs) ** 0.5)
        columns = -(-len(graphs) // rows)
        with figureStyle() as plt:
            figure = plt.figure(figsize=(columns * 3.6, rows * 3.6), layout='constrained')
            for i, (graph, vertexLabels, edgeLabels) in enumerate(graphs, start=1):
                drawLabelledGraph(figure.add_subplot(rows, columns, i), graph, vertexLabels, edgeLabels,
                                  f"Frequent Subgraph {i}")
        return figure

    @staticmethod
    def _interactiveGraph(graph, vertexLabels, edgeLabels, title):
        """Return a plotly figure of one graph."""
        import plotly.graph_objects as go

        positions = nx.spring_layout(graph, seed=42)
        figure = go.Figure()
        edgeX, edgeY, middleX, middleY, labels = [], [], [], [], []
        for (u, v), label in edgeLabels.items():
            (x0, y0), (x1, y1) = positions[u], positions[v]
            edgeX.extend([x0, x1, None])
            edgeY.extend([y0, y1, None])
            middleX.append((x0 + x1) / 2)
            middleY.append((y0 + y1) / 2)
            labels.append(label)
        figure.add_scatter(x=edgeX, y=edgeY, mode='lines', hoverinfo='skip', line=dict(color=MUTED_INK, width=2))
        # a white marker keeps the line out of the label of the edge
        figure.add_scatter(x=middleX, y=middleY, mode='markers+text', text=labels,
                           marker=dict(color='white', size=20), textfont=dict(color='#A34700', size=14),
                           hovertemplate='Edge: %{text}<extra></extra>')
        figure.add_scatter(x=[positions[v][0] for v in graph], y=[positions[v][1] for v in graph],
                           customdata=list(graph), text=[vertexLabels.get(v, str(v)) for v in graph],
                           mode='markers+text', textposition='middle center', textfont=dict(color=INK, size=15),
                           marker=dict(color=NODE_FILL, size=34, line=dict(color=PALETTE[0], width=1.5)),
                           hovertemplate='Vertex %{customdata}: %{text}<extra></extra>')
        figure.update_layout(title=title, showlegend=False, template=plotlyTemplate())
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False, scaleanchor='x')
        return figure

    def plot(self, *, interactive=False, oFile=None, show=True):
        """Draw all graphs of the file and show them.

        The positions of the vertices come from a spring layout with a fixed seed, so that a graph is always drawn in
        the same way.

        Parameters
        ----------
        interactive : bool, default=False
            If True, show every graph as an interactive plotly figure; otherwise draw a grid of matplotlib subplots.
        oFile : str or None, default=None
            If given, the graphs are also saved: the grid to this file, whose extension selects the format (png, svg or
            pdf); interactive graphs to one file each, i.e. ``graphs.html`` gives ``graphs_1.html``,
            ``graphs_2.html``, ...
        show : bool, default=True
            If False, the graphs are not shown but returned.

        Returns
        -------
        None, or if ``show`` is False the matplotlib figure, or the list of the plotly figures
        """
        graphs = self._readGraphs()
        if not interactive:
            return finishFigure(self._drawGraphs(graphs), oFile, show)

        figures = [finishInteractive(self._interactiveGraph(*graph, f'Frequent Subgraph {i}'),
                                     None if oFile is None else namedPath(oFile, i), show)
                   for i, graph in enumerate(graphs, start=1)]
        return None if show else figures

    def savefig(self, path):
        """Draw all graphs of the file in a grid of matplotlib subplots and save the figure.

        Parameters
        ----------
        path : str
            Name of the output file; its extension selects the image format, e.g. png, svg or pdf.

        Returns
        -------
        None
        """
        finishFigure(self._drawGraphs(self._readGraphs()), path, show=False)
