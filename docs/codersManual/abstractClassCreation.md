[__<--__ Return to home page](index.html)

## Creation of abstract.py file

Abstract file is crucial to maintain consistant terms across multiple algorithms designed for a finding interesting patterns of a particular time.
We now discuss the step-by-step approach to create the abstract.py file

__Step 1:__ Import the base class of the miners and other necessary libraries
```Python
from PAMI._minerBase import TabularPatternMiner as _TabularPatternMiner
import time as _time
import csv as _csv
import pandas as _pd
from collections import defaultdict as _defaultdict
from itertools import combinations as _c
import os as _os
import os.path as _ospath
import psutil as _psutil
import sys as _sys
import validators as _validators
from urllib.request import urlopen as _urlopen
import functools as _functools

#Import other libraries if necessary
```

__Step 2:__ Define the class and provide the explanation of variables and methods used in this file

```Python
class _theoreticalNameOfThePatterns(_TabularPatternMiner):
    """
    Describe the purpose of this abstract file.
    
    Attributes:
    -----------
        attributeNate : type (str/int/boolean/double/float)
        Text explaining the purpose of the attribute
        
    Methods:
    --------
        methodName()
            purpose of the method.    
    """
```

__Step 3:__ Define __init__ method
```Python
    def __init__(self, inputVariables):
        """
            Describe the function with input parameters.
            
            :param inputVariables: Input file name or path of the input file
            :type inputVariables: str or DataFrame
        """
```

__Step 4:__ Do not declare the common methods again

`TabularPatternMiner` implements `getPatterns()`, `getPatternsAsDataFrame()`, `save()`, `getRuntime()`, `getMemoryUSS()`,
`getMemoryRSS()` and `printResults()`, so that an algorithm implements only `mine()`. Its class attributes, such as
`_frameColumns` (the names of the columns) and `_resultsTitle` (the first words of `printResults()`), describe the output.

