"""generateLatexGraphFile: pgfplots LaTeX files of the results of experiments, one per measure.

The files are written by the function :func:`generateLatexCode`.
"""

__copyright__ = """
Copyright (C)  2021 Rage Uday Kiran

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
import pandas as pd

class generateLatexGraphFile:
    """Placeholder class of the module; the conversion is done by :func:`generateLatexCode`.

    The class defines no methods; use the module-level function :func:`generateLatexCode`.

    See Also
    --------
    generateLatexCode : Writes one LaTeX file per measure.
    """



def generateLatexCode(result: pd.DataFrame) -> None:

    r"""Write a pgfplots LaTeX file for every measure of the results of experiments.

    The data frame must have the columns ``minsup`` (lower case) and ``algorithm``; every other column is a measure,
    e.g. ``patterns``, ``runtime``, ``memoryRSS`` or ``memoryUSS``. For every measure ``<m>`` the function writes the
    file ``<m>Latexfile.tex`` in the current directory, with one ``\addplot`` per algorithm of the measure against
    ``minsup``.

    Parameters
    ----------
    result : pandas.DataFrame
        Results of experiments with the columns ``minsup``, ``algorithm`` and one column per measure.

    Returns
    -------
    None

    See Also
    --------
    PAMI.extras.graph.DF2Tex.DF2Tex : Code of one measure, with the column names chosen by the user.

    Notes
    -----
    At most five algorithms are supported (one colour each: red, blue, green, black, yellow). The option list of the
    ``axis`` environment is not closed with ``]`` after ``xmax``, so the written files must be corrected by hand
    before LaTeX accepts them.

    Examples
    --------
    >>> import pandas as pd
    >>> results = pd.DataFrame({
    ...     "algorithm": ["FPGrowth", "FPGrowth", "ECLAT", "ECLAT"],
    ...     "minsup": [2, 3, 2, 3],
    ...     "patterns": [9, 5, 9, 5],
    ...     "runtime": [0.5, 0.25, 0.75, 0.5]})
    >>> from PAMI.extras.generateLatexGraphFile import generateLatexCode
    >>> generateLatexCode(results)
    Latex files generated successfully
    >>> print(open("patternsLatexfile.tex").read())
    \begin{axis}[
        xlabel={\Huge{minsup}},
        ylabel={\Huge{patterns}},
        xmin=2, xmax=3,
    \addplot+  [red]
        coordinates {
    (2,9)
    (3,5)
        };   \addlegendentry{FPGrowth}
    <BLANKLINE>
    \addplot+  [blue]
        coordinates {
    (2,9)
    (3,5)
        };   \addlegendentry{ECLAT}
    \end{axis}

    From a terminal, the program writes the files of a built-in example:

    .. code-block:: console

       $ python -m PAMI.extras.generateLatexGraphFile
    """
    titles = result.columns.tolist()
    titles.remove("minsup")
    titles.remove("algorithm")
    for i in range(0, len(titles)):
        legendary = pd.unique(result[['algorithm']].values.ravel())
        color = ['red', 'blue', 'green', 'black', 'yellow']
        xaxis = result["minsup"].values.tolist()
        yaxis = result[titles[i]].values.tolist()
        algo = result["algorithm"].values.tolist()
        x_label = "minsup"
        filename = titles[i]
        latexwriter = open(filename + "Latexfile.tex", "w")
        latexwriter.write("")
        latexwriter.write("\\begin{axis}[\n\txlabel={\\Huge{" + x_label + "}},")
        latexwriter.write("\n\tylabel={\\Huge{" + titles[i] + "}},")
        latexwriter.write("\n\txmin=" + str(min(xaxis)) + ", xmax=" + str(max(xaxis)) + ",")

        for num in range(0, len(legendary)):
            latexwriter.write("\n\\addplot+  [" + color[num] + "]\n\tcoordinates {\n")
            for num2 in range(0, len(xaxis)):
                if legendary[num] == algo[num2]:
                    latexwriter.write("(" + str(xaxis[num2]) + "," + str(yaxis[num2]) + ")\n")
            latexwriter.write("\t};   \\addlegendentry{" + legendary[num] + "}\n")
            if num + 1 == len(legendary):
                latexwriter.write("\\end{axis}")
    print("Latex files generated successfully")
    #data1 = pd.DataFrame(data)
    #generateLatexCode(data1)

if __name__ == "__main__":


    #data = {'Name': ['Jai', 'Princi', 'Gaurav', 'Anuj'],
            #'Age': [27, 24, 22, 32],
            #'Address': [0, 1, 2, 3],
            #'Qualification': [8, 9, 10, 11]}
    '''data = {'algorithm': ['FGPFPMiner','FGPFPMiner','FGPFPMiner','FGPFPMiner','FGPFPMiner','FGPFPMiner','FGPFPMiner'
        ,'Naive algorithm','Naive algorithm','Naive algorithm','Naive algorithm','Naive algorithm','Naive algorithm'
        ,'Naive algorithm', ],
            'minsup': [200,400,600,800,1000,1200,1400,200,400,600,800,1000,1200,1400],
            'patterns': [25510,5826,2305,1163,657,407,266,101938,16183,5027,2091,1044,574,335],
            'runtime': [1077.7172002792358,298.6219701766968,186.86728835105896,126.96730422973633
                ,77.39371657371521,64.73982691764832,46.879486083984375,13175.030002832413,1821.2089745998383
                ,964.6961390972137,637.1588702201843,350.71105194091797,275.9953947067261,195.6615695953369],
            'memoryRSS': [164634624,159494144,157622272,156184576,153698304,150597632,149381120,228220928,192770048
                ,185114624,182939648,178253824,176115712,171659264],
            'memoryUSS': [144310272,139104256,137232384,135794688,133300224,130195456,128978944,
                        203337728,172376064,164720640,162545664,157859840,155721728,151265280]
            }'''
    data = {
        'algorithm': ['FGPFPMiner', 'FGPFPMiner', 'FGPFPMiner', 'FGPFPMiner', 'FGPFPMiner', 'FGPFPMiner', 'FGPFPMiner'],
        'minsup': [200, 400, 600, 800, 1000, 1200, 1400],
        'patterns': [25510, 5826, 2305, 1163, 657, 407, 266],
        'runtime': [1077.7172002792358, 298.6219701766968, 186.86728835105896, 126.96730422973633
            , 77.39371657371521, 64.73982691764832, 46.879486083984375],
        'memoryRSS': [164634624, 159494144, 157622272, 156184576, 153698304, 150597632, 149381120],
        'memoryUSS': [144310272, 139104256, 137232384, 135794688, 133300224, 130195456, 128978944]
        }

    data1 = pd.DataFrame(data)
    #print(data1)
    #print(data1['Name'].values.tolist())
    generateLatexCode(data1)
