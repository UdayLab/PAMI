"""Common style of the figures of PAMI.

The palette is colour-blind safe, and a series is also recognised by its marker and its dash pattern. The style is set
on each figure, or inside :func:`figureStyle`, which restores the settings on exit; the global settings of matplotlib and
plotly are never changed.
"""

import os
from contextlib import contextmanager

# The hues of Okabe and Ito in an order whose neighbours stay distinguishable for colour-blind readers, and a dark grey.
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#4D4D4D")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
LINE_STYLES = ("-", "--", "-.", ":")
PLOTLY_SYMBOLS = ("circle", "square", "triangle-up", "diamond", "triangle-down", "cross", "x", "star")
PLOTLY_DASHES = ("solid", "dash", "dashdot", "dot")
SEQUENTIAL_MAP = "Blues"
INK, MUTED_INK, GRID, NODE_FILL = "#1A1A1A", "#4D4D4D", "#E3E3E3", "#CFE5F3"
MARKER_LIMIT = 60       # a line with more points is drawn without markers

_RC = {
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.edgecolor": MUTED_INK,
    "xtick.color": MUTED_INK, "ytick.color": MUTED_INK,
    "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 10, "legend.title_fontsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "lines.linewidth": 1.8, "lines.markersize": 5.5, "axes.linewidth": 0.8,
    "legend.frameon": True, "legend.framealpha": 0.9, "legend.edgecolor": GRID, "legend.facecolor": "white",
}


# ---------------------------------------------------------------- matplotlib

@contextmanager
def figureStyle():
    """Apply the style of PAMI to the figures drawn in the ``with`` block; the settings of the user are restored."""
    import matplotlib.pyplot as plt
    with plt.rc_context(_RC):
        yield plt


def styleAxes(axes, grid="y"):
    """Style axes: light grid (``'x'``, ``'y'``, ``'both'`` or None) behind the data, no top and right border.

    matplotlib creates some ticks only when it draws the figure, which may be after :func:`figureStyle` has ended, so the
    tick settings are stored in the axes as well.
    """
    axes.tick_params(labelsize=_RC["xtick.labelsize"], color=MUTED_INK, labelcolor=INK)
    axes.set_axisbelow(True)
    if grid:
        axes.grid(True, axis=grid, color=GRID, linewidth=0.8, linestyle="-")
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)


def seriesStyle(number):
    """Return the matplotlib colour, marker and dash pattern of a series; the first series has the number 0."""
    return {"color": PALETTE[number % len(PALETTE)], "marker": MARKERS[number % len(MARKERS)],
            "linestyle": LINE_STYLES[number // len(PALETTE) % len(LINE_STYLES)],
            "markeredgecolor": "white", "markeredgewidth": 0.6}


def plainText(text):
    """Return a name as text that matplotlib does not read as a formula, e.g. an item name with ``$`` signs."""
    return str(text).replace("$", r"\$")


def isIntegral(values):
    """Return True if there are values and all of them are whole numbers."""
    try:
        return len(values) > 0 and all(float(value).is_integer() for value in values)
    except (TypeError, ValueError):
        return False


def integerTicks(axis):
    """Place the ticks of an axis of counts at whole numbers only."""
    from matplotlib.ticker import MaxNLocator
    axis.set_major_locator(MaxNLocator(nbins="auto", steps=[1, 2, 5, 10], integer=True))


def saveFigure(figure, oFile):
    """Save a matplotlib figure; the extension of the file selects the format, e.g. png, svg or pdf."""
    with figureStyle():
        # a grid of very many graphs would give an image of several gigabytes
        dpi = min(150, 12000 / max(figure.get_size_inches()))
        figure.savefig(oFile, bbox_inches="tight", dpi=dpi)


def finishFigure(figure, oFile=None, show=True):
    """Save a figure if ``oFile`` is given, then show it, or return it if ``show`` is False.

    A returned figure is removed from pyplot, so that a notebook displays it once, as the value of the cell.
    """
    import matplotlib.pyplot as plt
    if oFile is not None:
        saveFigure(figure, oFile)
    if show:
        plt.show()
        return None
    plt.close(figure)
    return figure


def countBins(counts, limit=40):
    """Return the edges of the bins of a histogram of whole numbers, as (first edge, last edge, width).

    Every bin covers the same number of whole numbers, and an edge lies between two of them; there are at most ``limit``
    bins.
    """
    low, high = min(counts), max(counts)
    width = -(-(high - low + 1) // limit)
    number = -(-(high - low + 1) // width)
    return low - 0.5, low - 0.5 + number * width, width


def columnLabel(name, values):
    """Return the axis label of a column of experimental results, with the unit in which PAMI reports it."""
    try:
        largest = max(float(value) for value in values)
    except (TypeError, ValueError):
        return str(name)
    if name == "runtime":
        return "runtime (s)"
    if name in ("memoryRSS", "memoryUSS") and largest >= 1e6:       # smaller values were converted by the user
        return name + " (bytes)"
    return str(name)


def drawLabelledGraph(axes, graph, vertexLabels, edgeLabels, title):
    """Draw a networkx graph with the labels of its vertices and edges; the same graph always gives the same drawing."""
    import networkx as nx
    positions = nx.spring_layout(graph, seed=42)
    nx.draw_networkx_edges(graph, positions, ax=axes, width=1.6, edge_color=MUTED_INK)
    nx.draw_networkx_nodes(graph, positions, ax=axes, node_size=620, node_color=NODE_FILL, edgecolors=PALETTE[0],
                           linewidths=1.2)
    nx.draw_networkx_labels(graph, positions, {vertex: plainText(label) for vertex, label in vertexLabels.items()},
                            ax=axes, font_size=11, font_color=INK)
    nx.draw_networkx_edge_labels(graph, positions, {edge: plainText(label) for edge, label in edgeLabels.items()},
                                 ax=axes, font_size=10, font_color="#A34700", rotate=False,
                                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    axes.set_title(title)
    axes.margins(0.18)
    axes.set_axis_off()


# ---------------------------------------------------------------- plotly

def plotlyTemplate():
    """Return the plotly template of PAMI; it is not registered, so the default template of the user stays."""
    import plotly.graph_objects as go
    import plotly.io as pio
    template = go.layout.Template(pio.templates["plotly_white"])
    axis = dict(showline=True, linecolor=MUTED_INK, gridcolor=GRID, zeroline=False, ticks="outside", tickcolor=MUTED_INK,
                automargin=True)
    template.layout.update(colorway=PALETTE, font=dict(size=14, color=INK), title=dict(font=dict(size=18), x=0.02),
                           xaxis=axis, yaxis=axis, hoverlabel=dict(bgcolor="white", font=dict(size=13, color=INK)),
                           margin=dict(l=70, r=30, t=60, b=60))
    return template


def saveInteractive(figure, oFile):
    """Save a plotly figure as HTML, or as an image (png, svg, pdf), for which plotly needs the package kaleido."""
    if str(oFile).lower().endswith((".html", ".htm")):
        figure.write_html(oFile)
        return
    try:
        import kaleido  # noqa: F401
    except ImportError as error:
        raise ImportError("plotly needs the package kaleido to write the image " + str(oFile) + "; install it with "
                          "'pip install kaleido', or save the graph as .html") from error
    figure.write_image(oFile)


def finishInteractive(figure, oFile=None, show=True):
    """Save a plotly figure if ``oFile`` is given, then show it, or return it if ``show`` is False."""
    if oFile is not None:
        saveInteractive(figure, oFile)
    if show:
        figure.show()
        return None
    return figure


def namedPath(oFile, name):
    """Return the name of one of several output files: ``graph.png`` and ``length`` give ``graph_length.png``."""
    stem, extension = os.path.splitext(os.fspath(oFile))
    return f"{stem}_{name}{extension}"


# ---------------------------------------------------------------- LaTeX

LATEX_COLORS = ("red", "blue", "green", "black", "orange")
_LATEX = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$",
          "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def latexText(text):
    """Return a name with the special characters of LaTeX escaped, e.g. ``FP_growth`` as ``FP\\_growth``."""
    return "".join(_LATEX.get(character, character) for character in str(text))
