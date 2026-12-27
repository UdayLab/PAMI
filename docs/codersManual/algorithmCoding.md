[Return to the coder's manual](index.md)

## Steps to write an algorithm in PAMI

#### Step 1: Writing the text to appear in help()

Before writing any code using hash mark (#) write the text about explaining the algorithm and how to execute it.

```Python
# AlgorithmX aims to find interesting patterns in a particular database type.
#
# **Importing this algorithm into a python program**
# --------------------------------------------------------
#
# from PAMI.model.patternType import AlgorithmX as alg
# obj = alg.AlgorithmX(inputParameters)
# obj.mine()
# interestingPatterns = obj.getPatterns()
# print("Total number of interesting patterns:", len(interestingPatterns))
# obj.save(outFile)
# memUSS = obj.getMemoryUSS()
# print("Total Memory in USS:", memUSS)
# memRSS = obj.getMemoryRSS()
# print("Total Memory in RSS", memRSS)
# run = obj.getRuntime()
# print("Total ExecutionTime in seconds:", run)
```

#### Step 2: Add the copyright information
```Python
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
```

#### Step 3: Import the abstract class
```Python
from PAMI.PatternModel.PatternType import abstract as _ab
```

#### Step 4: Define the class file for an algorithm by inheriting the abstract file 

```Python
class AlgorithmX(_ab._patternModel):
    """
        :Description:  describe the algorithm
        :Reference: provide the reference of the algorithm with URL of the paper, if possible
        
        :param  inputParameters: parameterType :
                    description of the parameters. Parameters are the variables used in problem definition of the model.
                    
        :Attributes:
        
            attributeName: type
                describe the purpose of the attributes.
                
        **Methods to execute code on terminal**
        ----------------------------------------

            Format:
                      $ python -m PAMI.model.patternType.AlgorithmX <inputFile> <outputFile> <thresholdValues>

            Example:
                      $ python -m PAMI.frequentPattern.basic.Apriori sampleDB.txt patterns.txt 10

            .. note:: an int minSup is a number of transactions, and a float in (0, 1] a proportion of them

                            
        **Importing this algorithm into a python program**
        ----------------------------------------------------

        .. code-block:: python
    
            from PAMI.model.patternType import AlgorithmX as alg
            obj = alg.AlgorithmX(inputParameters)
            obj.mine()
            interestingPatterns = obj.getPatterns()
            print("Total number of interesting patterns:", len(interestingPatterns))
            obj.save(outFile)
            memUSS = obj.getMemoryUSS()
            print("Total Memory in USS:", memUSS)
            memRSS = obj.getMemoryRSS()
            print("Total Memory in RSS", memRSS)
            run = obj.getRuntime()
            print("Total ExecutionTime in seconds:", run)
            
        **Credits:**
        -------------
             The complete program was written by PersonX  under the supervision of Professor Y.        
    """
```
#### Step 5: Define the necessary functions
```Python
   def functionName(self, inputParameters):
    """
    Explain the purpose of this function.

    :param value: user specified minSup value

    :return: converted type
    """
```

#### Step 6: Mandatory functions
```Python
    def mine(self):
        """
            Pattern mining process will start from here
        """
        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        #Write your code below. It stores {pattern: measure or list of measures} in self._finalPatterns
        #...
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
```

The functions `getPatterns()`, `getPatternsAsDataFrame()`, `save()`, `getRuntime()`, `getMemoryUSS()`, `getMemoryRSS()`
and `printResults()` are inherited from `TabularPatternMiner` (`PAMI/_minerBase.py`), through the abstract class. The
class attributes below adapt them to the algorithm; define a function again only if its output differs in structure.
```Python
class AlgorithmX(_ab._patternModel):
    _resultsTitle = 'Total number of Periodic Frequent Patterns'     # the first words of printResults()
    _frameColumns = ('Patterns', 'Support', 'Periodicity')           # the columns of getPatternsAsDataFrame()
    _frameStyle = 'spaced'                                           # the items are separated by spaces in it
    _textStyle = 'stripped'                                          # the form of a pattern in the file of save()
```

#### Step 7: Main function to call an algorithm from a terminal
```Python
if __name__ == "__main__":
    _ap = str()
    #Write your text below
```