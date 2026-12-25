#  Copyright (C)  2021 Rage Uday Kiran
#
#      This program is free software: you can redistribute it and/or modify
#      it under the terms of the GNU General Public License as published by
#      the Free Software Foundation, either version 3 of the License, or
#      (at your option) any later version.
#
#      This program is distributed in the hope that it will be useful,
#      but WITHOUT ANY WARRANTY; without even the implied warranty of
#      MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#      GNU General Public License for more details.
#
#      You should have received a copy of the GNU General Public License
#      along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Abstract base class of the GPU miners of fuzzy georeferenced periodic-frequent patterns.

The GPU miners share the abstract class of the basic miners; this module adds cupy (as ``_cp``) and numpy (as
``_np``), so that, as in the other cuda packages of PAMI, importing a GPU miner requires cupy.
"""

from PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.abstract import (_ABC, _abstractmethod, _time, _csv, _pd, _defaultdict, _c, _os, _ospath,
                                      _psutil, _sys, _validators, _urlopen, _fuzzySpatialFrequentPatterns)
import cupy as _cp
import numpy as _np
