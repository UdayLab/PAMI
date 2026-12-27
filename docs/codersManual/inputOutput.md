[Return to the coder's manual](index.md)

## Inputs and ouputs of an algorithm in PAMI

## Inputs
When you are writing algorithms for PAMI, please ensure the following:

1. Dataset
   - text file or
   - data frame
   
       The data frame will contain multiple rows but only single column. In text file or data frame, items are separated by a separator.
        
2. Algorithm specific constraints. For example, minimum support, maximum periodicity, and top-k.

## Outputs
The algorithm developers were requested to ensure the following output methods exist:

1. __save():__ function must exist to save the generated patterns in a file.
2. __getPatternsAsDataFrame():__ function that outputs the generated patterns into a data frame
3. __getMemoryUSS():__ function must output the USS memory consumed by a program.
4. __getMemoryRSS():__ function must output the RSS memory consumed by a program.
5. __getRuntime():__ function must output the runtime consumed by a program.
6. __printResults():__ function must print the results of a program. This function is provided below.
7. __getNumberOfCandidates():__ returns the number of candidates tested in the latest mining run. A candidate is counted each time the algorithm computes its support (or other measure) and compares it with the user-specified threshold, whether it is accepted or rejected: Apriori-style algorithms count the candidates they generate, and pattern-growth algorithms such as FP-growth count the patterns whose support they compute in their conditional or projected databases. It is 0 before mining. Record a candidate with `self._recordCandidate(pattern)`, or add a number with `self._countCandidates(n)`.
8. __getCandidatePatterns():__ returns the distinct candidates of the latest run, including rejected ones, in the order they were first tested. They are kept only when the algorithm is constructed with `keepCandidates=True`, since keeping them costs memory; otherwise the list is empty and a warning says so. Candidates use immutable representations; their format depends on the algorithm.
9. __getEnergyConsumed():__ returns the energy of the latest mining run in joules, and __getEnergyMethod():__ says how it was obtained. It is `'measured'` when the RAPL counters of an Intel or AMD processor can be read (physical Linux machines; since Linux 5.10 root-only unless made readable), and covers the processor packages and DRAM of the whole machine. Otherwise it is `'estimated'` as the processor time of the run, including worker processes, times the power of one core (`PAMI._energy.setPowerPerCore(watts)` or the environment variable `PAMI_WATTS_PER_CORE`; 10 W by default).

The candidates and the energy are provided by the shared mixins, so every algorithm has them without writing code; only the counting calls belong in the algorithm.

```python
obj = alg.FPGrowth(iFile, minSup, keepCandidates=True)
obj.mine()
print("Final patterns:", len(obj.getPatterns()))
print("Candidates tested:", obj.getNumberOfCandidates())
print("Candidates kept:", len(obj.getCandidatePatterns()))
print("Energy (J):", obj.getEnergyConsumed(), obj.getEnergyMethod())
```

```Python
def printResults(self):
    print("Total number of Frequent Patterns:", len(self.getPatterns()))
    print("Total Memory in USS:", self.getMemoryUSS())
    print("Total Memory in RSS", self.getMemoryRSS())
    print("Total ExecutionTime in seconds:", self.getRuntime())
```
