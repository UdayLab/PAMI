"""Helpers shared by the synthetic database generators."""

import numpy as np


def boundedLengths(nums, sumRes, low, high):
    """Return ``nums`` random integers in [``low``, ``high``] whose sum is ``sumRes``.

    The values are drawn uniformly from [``low``, ``min(high, 2 * mean - low)``], where ``mean = sumRes / nums``, so
    that their expected average is close to the required one, and then adjusted by single units: while the sum is too
    large, values above ``low`` are decreased, and while it is too small, values below ``high`` are increased, so that
    the bounds always hold and the adjustment terminates. If all values end up equal although they need not be, one
    value is increased and another decreased, so that the lengths vary. ``numpy.random`` is used, so that
    ``numpy.random.seed`` makes the result reproducible.

    Parameters
    ----------
    nums : int
        Number of values.
    sumRes : int or float
        Required sum; a float is rounded to the nearest integer.
    low : int
        Smallest admissible value.
    high : int
        Largest admissible value.

    Returns
    -------
    numpy.ndarray of int
        The ``nums`` values.

    Raises
    ------
    ValueError
        If no such values exist, i.e. if ``sumRes`` lies outside [``nums * low``, ``nums * high``].
    """
    nums = int(nums)
    sumRes = int(round(sumRes))
    if nums <= 0:
        if sumRes != 0:
            raise ValueError("cannot distribute a positive total length over 0 transactions")
        return np.zeros(0, dtype=int)
    if low > high or not nums * low <= sumRes <= nums * high:
        raise ValueError(f"cannot draw {nums} lengths in [{low}, {high}] with the sum {sumRes}; "
                         f"increase the number of items or decrease the average length")
    top = int(min(high, max(low, round(2 * sumRes / nums - low))))
    values = np.random.randint(low, top + 1, nums)
    diff = sumRes - int(values.sum())
    while diff != 0:
        if diff > 0:
            candidates = np.flatnonzero(values < high)
        else:
            candidates = np.flatnonzero(values > low)
        step = min(abs(diff), len(candidates))
        chosen = np.random.choice(candidates, step, replace=False)
        values[chosen] += 1 if diff > 0 else -1
        diff += -step if diff > 0 else step
    if nums > 1 and np.all(values == values[0]) and low < values[0] < high:
        up, down = np.random.choice(nums, 2, replace=False)
        values[up] += 1
        values[down] -= 1
    return values


def chooseItemPoints(points, numItems):
    """Assign distinct points, chosen at random from ``points``, to the items 1, ..., ``numItems``.

    Repeated points are kept once, and the points are chosen without replacement with ``numpy.random``, so that every
    item has its own point and ``numpy.random.seed`` makes the result reproducible.

    Parameters
    ----------
    points : list of tuple
        Candidate points.
    numItems : int
        Number of items.

    Returns
    -------
    dict of int to tuple
        Maps every item to its point.

    Raises
    ------
    ValueError
        If ``points`` holds fewer than ``numItems`` distinct points.
    """
    distinct = list(dict.fromkeys(points))
    if len(distinct) < numItems:
        raise ValueError(f"only {len(distinct)} distinct points for {numItems} items")
    chosen = np.random.choice(len(distinct), numItems, replace=False)
    return {item: distinct[index] for item, index in enumerate(chosen, start=1)}


def checkProbabilities(**probabilities):
    """Raise ValueError if a probability, given by the name of its parameter, does not lie in [0, 1]."""
    for name, value in probabilities.items():
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")


def drawTimestamps(rng, databaseSize, sameTimestamp, skipTimestamp):
    """Draw the timestamps of the transactions of a temporal database.

    The first timestamp is 1. Every later transaction keeps the timestamp of the previous one with the probability
    ``sameTimestamp``; otherwise the timestamp increases by 2 with the probability ``skipTimestamp``, and by 1 if not.

    Parameters
    ----------
    rng : random.Random
        Source of the random numbers.
    databaseSize : int
        Number of transactions.
    sameTimestamp : float
        Probability that a transaction keeps the timestamp of the previous one.
    skipTimestamp : float
        Probability that a new timestamp skips one value.

    Returns
    -------
    list of int
        The timestamps, in non-decreasing order.
    """
    timestamps = []
    for number in range(databaseSize):
        if number == 0:
            timestamps.append(1)
        elif rng.random() < sameTimestamp:
            timestamps.append(timestamps[-1])
        else:
            timestamps.append(timestamps[-1] + (2 if rng.random() < skipTimestamp else 1))
    return timestamps
