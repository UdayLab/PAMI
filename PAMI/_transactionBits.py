"""One bit per transaction for the GPU miners of temporal databases.

The GPU miners of periodic-frequent, partial periodic and partial periodic-frequent patterns represent the
occurrences of an item as a bit vector. If a bit stood for a timestamp, the transactions that share a timestamp
would be merged, so that the bitwise AND of two vectors would also mark a timestamp at which the two items occur in
different transactions. Here a bit stands for a transaction instead: the transactions are ordered by timestamp
(stably, so that transactions with one timestamp keep their input order), bit ``wordBits - 1 - r % wordBits`` of
word ``r // wordBits`` stands for the ``r``-th transaction of that order, and the kernels read the timestamp of a
set bit from the array of the ordered timestamps. The AND of the vectors of the items of a pattern then marks
exactly the transactions that contain the pattern, its popcount is the support, and two set bits with one
timestamp give a period (or inter-arrival time) of 0, as in the CPU miners.
"""

import numpy as _np


def orderTransactions(database):
    """Order the transactions of a temporal database by timestamp.

    :param database: list of transactions, each a sequence whose first element is the timestamp (an int or a str
        of an int) and whose other elements are the items
    :return: ``(timeStamps, itemRows, largestTimestamp)``: the timestamps in ascending order (a list of ints); a
        dict that maps every item, in the order of its first occurrence in the input, to the ascending list of the
        positions in that order of the transactions that contain it (an item listed twice in one transaction counts
        once); and the largest timestamp of a transaction with at least one item (0 if there is none)
    """
    stamps = [int(row[0]) for row in database]
    order = sorted(range(len(stamps)), key=stamps.__getitem__)
    rank = [0] * len(stamps)
    for position, line in enumerate(order):
        rank[line] = position
    itemRows = {}
    largest = 0
    for line, row in enumerate(database):
        if len(row) > 1:
            largest = max(largest, stamps[line])
        for item in dict.fromkeys(row[1:]):
            itemRows.setdefault(item, []).append(rank[line])
    for rows in itemRows.values():
        rows.sort()
    return [stamps[line] for line in order], itemRows, largest


def numberOfWords(numberOfTransactions, wordBits):
    """Number of words of ``wordBits`` bits that hold one bit per transaction (at least one)."""
    return max(1, -(-numberOfTransactions // wordBits))


def packRows(rows, words, wordBits):
    """Bit vector, as an array of ``words`` unsigned words of ``wordBits`` (32 or 64) bits, with the bits of
    ``rows`` set; bit ``wordBits - 1 - r % wordBits`` of word ``r // wordBits`` stands for row ``r``."""
    bits = _np.zeros(words * wordBits, dtype=_np.uint8)
    bits[_np.asarray(rows, dtype=_np.int64)] = 1
    packed = _np.packbits(bits).view(">u%d" % (wordBits // 8))
    return packed.astype(_np.uint32 if wordBits == 32 else _np.uint64)


def timestampArray(timeStamps, wordBits):
    """The ordered timestamps as an array of unsigned ints of ``wordBits`` bits, the type of the kernel parameter.

    :raises ValueError: if a timestamp is negative or does not fit the type
    """
    stamps = _np.asarray(timeStamps, dtype=_np.int64) if len(timeStamps) else _np.zeros(1, dtype=_np.int64)
    if stamps.min() < 0 or (wordBits == 32 and stamps.max() > 0xFFFFFFFF):
        raise ValueError("the timestamps must be non-negative integers below 2**%d" % wordBits)
    return stamps.astype(_np.uint32 if wordBits == 32 else _np.uint64)
