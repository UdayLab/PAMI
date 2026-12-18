
import networkx as nx
import matplotlib.pyplot as plt

class graphDatabase:

    def __init__(self, iFile) ->  None:
        self.iFile = iFile

    def plot(self, *, interactive=False):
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