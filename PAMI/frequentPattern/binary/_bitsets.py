# Bitsets for the algorithms that mine a binary (one-hot) matrix: BinaryApriori and BinaryECLAT.
#
# The transactions of an item are stored as a row of unsigned 64-bit words in which the bit of every transaction
# that contains the item is one. The transactions of a pattern are the bitwise AND of the rows of its items, and
# its support is the number of ones in the result. The ones are counted with numpy.bitwise_count (NumPy 2.0 and
# later), which uses the population count instruction of the processor; older NumPy versions use a table with
# the number of ones of every byte.

__copyright__ = """
Copyright (C)  2026 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU General Public License for more details.

     You should have received a copy of the GNU General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import numpy as _np

# The candidates of a level are evaluated in groups of about this many words (2 MB), so that the temporary
# arrays stay in the cache of the processor and the memory does not grow with the number of candidates.
chunkWords = 1 << 18


def packItems(boolMatrix):
    """
    To store every column of a boolean matrix as a bitset.

    :param boolMatrix: the matrix with one row per transaction and one column per item
    :type boolMatrix: numpy.ndarray
    :return: the bitsets with one row per item, as unsigned 64-bit words
    :rtype: numpy.ndarray
    """
    packed = _np.packbits(boolMatrix, axis=0)  # shape (number of bytes, number of items)
    numberOfBytes, numberOfItems = packed.shape
    numberOfWords = -(-numberOfBytes // 8)
    padded = _np.zeros((numberOfItems, numberOfWords * 8), dtype=_np.uint8)
    padded[:, :numberOfBytes] = packed.T
    return padded.view(_np.uint64)


if hasattr(_np, 'bitwise_count'):
    def supports(bitsets):
        """
        The number of ones in every row of the given bitsets

        :param bitsets: the bitsets with one row per pattern
        :type bitsets: numpy.ndarray
        :return: the support of every pattern
        :rtype: numpy.ndarray
        """
        return _np.bitwise_count(bitsets).sum(axis=1, dtype=_np.int64)
else:  # pragma: no cover
    _onesInByte = _np.unpackbits(_np.arange(256, dtype=_np.uint8)[:, None], axis=1).sum(axis=1).astype(_np.uint8)

    def supports(bitsets):
        """
        The number of ones in every row of the given bitsets

        :param bitsets: the bitsets with one row per pattern
        :type bitsets: numpy.ndarray
        :return: the support of every pattern
        :rtype: numpy.ndarray
        """
        asBytes = _np.ascontiguousarray(bitsets).view(_np.uint8)
        return _onesInByte[asBytes].sum(axis=1, dtype=_np.int64)


def intersect(bitsets, left, right, minSup):
    """
    To get the support of every candidate, and the bitsets of the candidates that are frequent.

    Candidate i is the pattern of row left[i] joined with the pattern of row right[i].

    :param bitsets: the bitsets of the patterns of the previous level, one row per pattern
    :type bitsets: numpy.ndarray
    :param left: the row of the first pattern of every candidate
    :type left: list
    :param right: the row of the second pattern of every candidate
    :type right: list
    :param minSup: the minimum support
    :type minSup: int or float
    :return: the support of every candidate, and the bitsets of the frequent candidates in the order of the candidates
    :rtype: tuple
    """
    left = _np.asarray(left, dtype=_np.intp)
    right = _np.asarray(right, dtype=_np.intp)
    counts = _np.empty(len(left), dtype=_np.int64)
    step = max(1, chunkWords // max(1, bitsets.shape[1]))
    frequent = []
    for start in range(0, len(left), step):
        stop = start + step
        candidates = bitsets[left[start:stop]]
        candidates &= bitsets[right[start:stop]]
        found = supports(candidates)
        counts[start:stop] = found
        keep = found >= minSup
        if keep.any():
            frequent.append(candidates[keep])
    if frequent:
        return counts, _np.concatenate(frequent)
    return counts, _np.empty((0, bitsets.shape[1]), dtype=bitsets.dtype)
