"""Fuzzy supports in double precision, with exact decisions at minSup, for the GPU miners of fuzzy patterns.

The GPU miners store the membership degrees of every fuzzy item as a vector of doubles (float64), one entry per
transaction, and compute the fuzzy support of a candidate, the sum of the minima of the degrees of its fuzzy items,
with :data:`SUPPORT_KERNEL`: one block per candidate, whose threads add strided partial sums that a tree reduction
in shared memory combines. The result can differ from the exact sum in its last bits, and minSup itself is rounded
when a proportion is multiplied by the number of transactions (``0.2 * 3`` is ``0.6000000000000001``), so that a
support that equals minSup by definition, such as 0.1 + 0.2 + 0.3 at minSup = 0.2 * 3, could fall on either side.

:func:`decide` therefore compares in two ways. A support farther from minSup than the bound of all rounding errors
(the summation in any order, the conversion of the degrees and of minSup to doubles) is compared in double
precision, since no rounding can move it across minSup. A support within the bound is recomputed on the CPU with
exact rational arithmetic, from the decimal values of the degrees (``Fraction(repr(degree))``, the value that was
written in the database) and the exact minSup (``Fraction(str(minSup))`` times the number of transactions for a
proportion), and compared exactly. The decision is thus that of the definition with exact arithmetic, independent
of the order of the GPU's additions; the reported support is the double nearest to the exact support for the
supports that were recomputed, and the GPU's double sum otherwise.
"""

from fractions import Fraction as _Fraction
import math as _math

import numpy as _np

#: CUDA C source of the fuzzy-support kernel: ``supports[p] = sum_t min(matrix[pairsA[p], t], matrix[pairsB[p], t])``
#: in double precision, one block of (up to) 256 threads per pair.
SUPPORT_KERNEL = r'''

    extern "C" __global__

    void supportKernel(const double *matrix, const unsigned int *pairsA, const unsigned int *pairsB,
                       double *supports, unsigned int numElements, unsigned int numPairs)
    {
        __shared__ double partial[256];
        unsigned int p = blockIdx.x;
        if (p >= numPairs) return;
        const double *a = matrix + (unsigned long long)pairsA[p] * numElements;
        const double *b = matrix + (unsigned long long)pairsB[p] * numElements;
        double s = 0.0;
        for (unsigned int t = threadIdx.x; t < numElements; t += blockDim.x)
        {
            double va = a[t];
            double vb = b[t];
            s += va < vb ? va : vb;
        }
        partial[threadIdx.x] = s;
        __syncthreads();
        for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1)
        {
            if (threadIdx.x < stride)
                partial[threadIdx.x] += partial[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0)
            supports[p] = partial[0];
    }

    '''

_UNIT = 2.0 ** -53


def decimal(value):
    """The exact decimal value of a degree or threshold that was read as a double: ``Fraction(repr(value))``."""
    return _Fraction(repr(float(value)))


def exactThreshold(userValue, convertedValue, numberOfTransactions):
    """The exact minSup: an int is a sum of degrees, and a float (or a str of one) is a proportion of the number of
    transactions, as the miners convert it.

    :param userValue: minSup as the user gave it
    :param convertedValue: minSup as the miner converted it (an int, or a float for a proportion)
    :param numberOfTransactions: the number of transactions of the database
    :return: a Fraction
    """
    if isinstance(convertedValue, int) and not isinstance(convertedValue, bool):
        return _Fraction(convertedValue)
    if isinstance(userValue, str):
        return _Fraction(userValue.strip()) * numberOfTransactions
    return decimal(userValue) * numberOfTransactions


def exactSupport(degrees):
    """The exact fuzzy support of a pattern from its degrees (a NumPy array): the sum of their decimal values."""
    degrees = _np.asarray(degrees, dtype=_np.float64)
    return sum((decimal(x) for x in degrees[degrees > 0].tolist()), _Fraction(0))


def degreesOf(vectors):
    """The degrees of a pattern in every transaction: the elementwise minimum of the degree vectors of its fuzzy
    items (NumPy arrays of float64)."""
    vectors = list(vectors)
    return vectors[0] if len(vectors) == 1 else _np.minimum.reduce(vectors)


def errorBound(supports, numberOfTerms, minSup):
    """An upper bound of the difference between computed and exact supports and minSup: the summation of
    ``numberOfTerms`` non-negative doubles in any order, the conversion of every degree to a double and that of minSup
    (a product of two rounded numbers)."""
    supports = _np.abs(_np.asarray(supports, dtype=_np.float64))
    gamma = (numberOfTerms + 2) * _UNIT
    return 2.0 * (supports * (gamma / (1.0 - gamma)) + 2 * _UNIT * supports + 4 * _UNIT * abs(float(minSup))) + 1e-300


def decide(supports, numberOfTerms, minSup, minSupExact, degrees):
    """Decide which supports reach minSup.

    :param supports: the supports computed on the GPU or the CPU in double precision (a NumPy array or a float)
    :param numberOfTerms: number of degrees added for every support (the number of transactions)
    :param minSup: minSup as the miner converted it (a double or an int)
    :param minSupExact: the exact minSup, from :func:`exactThreshold`
    :param degrees: function of a position in ``supports`` that returns the degrees of that candidate in every
        transaction (a NumPy array), called only for the supports within the rounding bound of minSup
    :return: ``(supports, reached)``: the supports as a float64 array, with the double nearest to the exact support
        for those that were recomputed, and a boolean array that is True for the supports that reach minSup
    """
    supports = _np.array(supports, dtype=_np.float64, ndmin=1)
    reached = supports >= minSup
    near = _np.flatnonzero(_np.abs(supports - minSup) <= errorBound(supports, numberOfTerms, minSup))
    for position in near.tolist():
        exact = exactSupport(degrees(position))
        supports[position] = float(exact)
        reached[position] = exact >= minSupExact
    return supports, reached


def reachesRatio(support, denominator, minRatio, numberOfTerms, degrees):
    """Whether ``support / denominator`` reaches ``minRatio``, compared exactly when it is within its rounding error.

    :param support: the support in double precision
    :param denominator: a positive int
    :param minRatio: the minimum ratio (a float or a str)
    :param numberOfTerms: number of degrees added for the support
    :param degrees: function without arguments that returns the degrees of the pattern (a NumPy array)
    :return: ``(ratio, reached)``
    """
    ratio = support / denominator
    bound = float(_np.atleast_1d(errorBound(support, numberOfTerms, 0.0))[0]) / denominator \
        + 4 * _UNIT * (abs(ratio) + abs(float(minRatio)))
    if abs(ratio - float(minRatio)) > bound:
        return ratio, ratio >= float(minRatio)
    exact = exactSupport(degrees()) / denominator
    limit = _Fraction(minRatio.strip()) if isinstance(minRatio, str) else decimal(minRatio)
    return float(exact), exact >= limit


def dominant(valuesByRegion, regions=('L', 'M', 'H')):
    """The region with the largest fuzzy support (the first of ``regions`` on a tie), compared exactly.

    :param valuesByRegion: dict that maps a region to the list of its positive degrees
    :return: ``(region, sums)``, with the correctly rounded sum of every region
    """
    sums = {r: _math.fsum(valuesByRegion.get(r, [])) for r in regions}
    best = max(sums.values())
    close = [r for r in regions if best - sums[r] <= 4 * _UNIT * best * (len(valuesByRegion.get(r, [])) + 2) + 1e-300]
    if len(close) == 1:
        return close[0], sums
    exact = {r: sum((decimal(x) for x in valuesByRegion.get(r, [])), _Fraction(0)) for r in close}
    top = max(exact.values())
    return next(r for r in close if exact[r] == top), sums
