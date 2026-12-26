"""The candidate generation of Apriori (join and prune steps), shared by the level-wise GPU miners.

The module needs no GPU, so that the candidate generation of the GPU miners can be tested on any machine.
"""


def aprioriJoin(keys, key=None):
    """Return the candidates of the next level of Apriori from the frequent patterns of one level.

    Parameters
    ----------
    keys : list of tuple
        The frequent patterns of one level, all with the same number k of items; the items of every pattern are
        in ascending order of ``key``.
    key : callable or None, default=None
        Sort key of an item; None compares the items themselves.

    Returns
    -------
    list of tuple
        One triple ``(i, j, union)`` per candidate, where ``keys[i]`` and ``keys[j]`` share their first k - 1
        items (the join step of Apriori), ``keys[i]`` has the smaller last item, ``union`` is their union with
        k + 1 items in ascending order, and every subset of ``union`` with k items is in ``keys`` (the prune
        step). Every candidate is returned once, in ascending lexicographic order of the patterns.
    """
    if key is None:
        def key(item):
            return item
    level = set(keys)
    order = sorted(range(len(keys)), key=lambda p: [key(item) for item in keys[p]])
    candidates = []
    start = 0
    while start < len(order):
        prefix = keys[order[start]][:-1]
        end = start
        while end < len(order) and keys[order[end]][:-1] == prefix:
            end += 1
        for a in range(start, end):
            i = order[a]
            for b in range(a + 1, end):
                j = order[b]
                union = keys[i] + keys[j][-1:]
                # the subsets without one of the last two items are keys[i] and keys[j]
                if all(union[:m] + union[m + 1:] in level for m in range(len(union) - 2)):
                    candidates.append((i, j, union))
        start = end
    return candidates
