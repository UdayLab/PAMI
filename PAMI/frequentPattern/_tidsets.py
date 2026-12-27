# The vertical representation of a transactional database, shared by the algorithms that mine with
# transaction identifier sets (CHARM, GenMax, MaxMiner and FAE).
#
# A transaction identifier set (tidset) holds the transactions that contain a pattern. It is stored in one of
# two ways:
#
#     set     a Python set of the transaction indices. An intersection takes time proportional to the smaller
#             set, so it suits the patterns that occur in a small part of the database.
#
#     bitset  a Python integer in which the bit of every transaction that contains the pattern is one. An
#             intersection ('&' followed by int.bit_count()) takes time proportional to the size of the
#             database divided by 64, whatever the supports are, so it suits the patterns that are not rare.
#
# preferBitsets() decides between the two from the supports of the frequent items. Both give the same patterns.

__copyright__ = """
Copyright (C)  2021 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU Affero General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU Affero General Public License for more details.

     You should have received a copy of the GNU Affero General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

# A bitset intersection is cheaper than a set intersection once the smaller of the two sets holds more than
# about one transaction in every _bitsetRatio transactions of the database (measured with CPython 3.12-3.14).
_bitsetRatio = 256

try:
    bitCount = int.bit_count  # Python 3.10 and later
except AttributeError:  # pragma: no cover
    def bitCount(value):
        """
        The number of ones in the binary representation of an integer
        """
        return bin(value).count('1')


def tidLists(database):
    """
    To get the transactions of every item.

    :param database: the transactions. An item occurs at most once in a transaction.
    :type database: list
    :return: every item with the indices (from 0, in increasing order) of the transactions that contain it. The items are in the order of their first appearance in the database.
    :rtype: dict
    """
    tids = {}
    for index, transaction in enumerate(database):
        for item in transaction:
            if item in tids:
                tids[item].append(index)
            else:
                tids[item] = [index]
    return tids


def preferBitsets(sizes, numberOfTransactions):
    """
    To decide whether the tidsets of a database are better stored as bitsets than as sets.

    The decision is taken on the intersections of the first level, where every pair of items is intersected: a set
    intersection takes time proportional to the smaller of the two sets, and a bitset intersection takes time
    proportional to the number of transactions.

    :param sizes: the sizes of the tidsets of the items that will be intersected
    :type sizes: iterable
    :param numberOfTransactions: the number of transactions in the database
    :type numberOfTransactions: int
    :return: True if the bitsets are expected to be faster
    :rtype: bool
    """
    ordered = sorted(sizes)
    count = len(ordered)
    if count < 2:
        return False
    # the sum, over all the pairs of items, of the size of the smaller tidset
    smaller = sum(size * (count - 1 - position) for position, size in enumerate(ordered))
    pairs = count * (count - 1) // 2
    return smaller * _bitsetRatio >= numberOfTransactions * pairs


def toBitset(tids, numberOfTransactions):
    """
    To store the transactions of a pattern as a bitset

    :param tids: the indices of the transactions that contain the pattern
    :type tids: iterable
    :param numberOfTransactions: the number of transactions in the database
    :type numberOfTransactions: int
    :return: an integer in which the bit of every given transaction is one
    :rtype: int
    """
    packed = bytearray(b'0') * (numberOfTransactions + 1)
    for index in tids:
        packed[index] = 49  # the character '1'
    return int(packed, 2)


def vertical(tids, numberOfTransactions, bitsets):
    """
    To store the transactions of every given item as a tidset.

    :param tids: every item with the indices of the transactions that contain it
    :type tids: dict
    :param numberOfTransactions: the number of transactions in the database
    :type numberOfTransactions: int
    :param bitsets: True to store the tidsets as bitsets, False to store them as sets
    :type bitsets: bool
    :return: every item with its tidset, and the function that gives the number of transactions in a tidset
    :rtype: tuple
    """
    if bitsets:
        return {item: toBitset(tidList, numberOfTransactions) for item, tidList in tids.items()}, bitCount
    return {item: set(tidList) for item, tidList in tids.items()}, len
