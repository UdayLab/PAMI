"""imagery2Databases: conversion of object-detection results into PAMI databases.

The conversion is implemented by the class :class:`createDatabase`.
"""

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

import pandas as pd
import sys


# creating transactional database by applying threshold
class createDatabase:
    r"""Conversion of object-detection results into transactional, temporal, utility and uncertain databases.

    An object detector reports, for every image, the objects that it finds with a probability (score). Treating every
    image as a transaction and every detected object class as an item turns a collection of images into a database, in
    which pattern mining finds the objects that occur together. The class removes the detections whose score is below a
    user-specified threshold and writes the remaining object classes in the formats of the PAMI families.

    Parameters
    ----------
    detected_objects : list of list of tuple
        One list per image of detections ``(objectClass, score, ...)``; only the first two fields are used.
    threshold : float
        Minimum score; a detection is kept if its score is at least ``threshold``.

    Notes
    -----
    For image :math:`k`, the transaction :math:`t_k` is the set of object classes with at least one kept detection, in
    the order of their first detection. In the utility databases the utility of an object class is the number of its
    kept detections and the transaction utility is the number of all kept detections of the image, i.e. the sum of the
    utilities. In the uncertain databases the probability of an object class
    is its maximum score and the field between the colons is always ``1``. The temporal databases use the position of
    the image, starting at 0, as the timestamp. Images without kept detections are not written.

    Examples
    --------
    >>> from PAMI.extras.imageProcessing.imagery2Databases import createDatabase
    >>> images = [[("car", 0.9), ("car", 0.7), ("person", 0.95), ("dog", 0.3)], [("dog", 0.8)], [("cat", 0.2)]]
    >>> db = createDatabase(images, threshold=0.5)
    >>> db.saveAsTransactionalDB("transactional.txt", "\t")
    >>> print(open("transactional.txt").read(), end="")
    car	person
    dog
    >>> db.saveAsUtilityTemporalDB("utility.txt", "\t")
    >>> print(open("utility.txt").read(), end="")
    0	car	person:3:2	1
    1	dog:1:1
    >>> db.saveAsUncertainTransactionalDB("uncertain.txt", "\t")
    >>> print(open("uncertain.txt").read(), end="")
    car	person:0.9	0.95
    dog:0.8

    From a terminal, the program reads one image per line of ``iFile``, every detection written as
    ``objectClass:score`` and the detections separated by ``sep``, and writes an uncertain temporal database:

    .. code-block:: console

       $ python -m PAMI.extras.imageProcessing.imagery2Databases iFile threshold sep oFile
    """

    # pass the list of detected objects and specify the minimum probability score an object must maintain.
    def __init__(self, detected_objects: list, threshold: float):
        # initialize data frame to store objects
        self.dataframe = pd.DataFrame(columns=['objects'])
        self.threshold = threshold
        self.itemList = []
        self.probabilityValuesList = []
        self.detected_objects = detected_objects
        self.itemSupport = []
        self.itemSupportSum = []  # pruning the objects having scores less than threshold value
        for objectList in self.detected_objects:
            supportSum = 0
            dataDic = {}
            self.items = []
            self.values = []
            self.supports = []
            for item in objectList:
                if item[1] >= self.threshold:
                    supportSum = supportSum + 1
                    if item[0] not in dataDic.keys():
                        dataDic[item[0]] = [item[1]]
                    else:
                        dataDic[item[0]].append(item[1])
            # storing objects,their probabilities and count
            self.items = [item for item in dataDic.keys()]
            self.values = [max(value) for value in dataDic.values()]
            self.supports = [len(value) for value in dataDic.values()]

            self.itemSupportSum.append(supportSum)
            self.itemList.append(self.items)
            self.probabilityValuesList.append(self.values)
            self.itemSupport.append(self.supports)
            self.dataframe.loc[self.dataframe.shape[0], 'objects'] = dataDic.keys()

    def getDataFrame(self) -> pd.DataFrame:
        """Return the kept object classes of every image.

        Returns
        -------
        pandas.DataFrame
            Column ``objects``, one row per image (including images without kept detections), holding the ``dict_keys`` of the kept object classes.
        """
        return self.dataframe

    # This function will save the list of objects found in each image as a transactional database.

    # creating transactional database
    def saveAsTransactionalDB(self, outputFile: str, sep: str) -> None:
        """Write a transactional database ``item<sep>item...``.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        sep : str
            Separator of the items, and of the values, of a line.

        Returns
        -------
        None
        """
        writeFile = open(outputFile, 'w', encoding='utf-8')
        for i in range(len(self.itemList)):
            if self.itemList[i]:
                writeLine = sep.join(map(str, self.itemList[i]))
                writeFile.write(writeLine + '\n')
        writeFile.close()

    # creating temporal database
    def saveAsTemporalDB(self, outputFile: str, sep: str):
        """Write a temporal database ``ts<sep>item<sep>item...``.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        sep : str
            Separator of the items, and of the values, of a line.

        Returns
        -------
        None
        """
        writeFile = open(outputFile, 'w', encoding='utf-8')

        for i in range(len(self.itemList)):
            if self.itemList[i]:
                writeLine = sep.join(map(str, self.itemList[i]))
                writeFile.write(str(i) + sep + writeLine + '\n')

        writeFile.close()

    # creating utility transactional database

    def saveAsUtilityTransactionalDB(self, outputFile: str, sep: str) -> None:
        """Write a utility database ``items:transaction utility:utilities``.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        sep : str
            Separator of the items, and of the values, of a line.

        Returns
        -------
        None
        """
        writeFile = open(outputFile, 'w', encoding='utf-8')
        for i in range(len(self.itemList)):
            if self.itemList[i]:
                writeLine = sep.join(map(str, self.itemList[i]))
                writeLine2 = sep.join(map(str, self.itemSupport[i]))
                writeFile.write(writeLine + ':' + str(self.itemSupportSum[i]) + ':' + writeLine2 + '\n')
        writeFile.close()

    # creating utility temporal database

    def saveAsUtilityTemporalDB(self, outputFile: str, sep: str) -> None:
        """Write a temporal utility database ``ts<sep>items:transaction utility:utilities``.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        sep : str
            Separator of the items, and of the values, of a line.

        Returns
        -------
        None
        """
        writeFile = open(outputFile, 'w', encoding='utf-8')
        for i in range(len(self.itemList)):
            if self.itemList[i]:
                writeLine = sep.join(map(str, self.itemList[i]))
                writeLine2 = sep.join(map(str, self.itemSupport[i]))
                writeFile.write(
                    str(i) + str(sep) + writeLine + ':' + str(self.itemSupportSum[i]) + ':' + writeLine2 + '\n')
        writeFile.close()

    # creating uncertain transactional database

    def saveAsUncertainTransactionalDB(self, outputFile: str, sep: str) -> None:
        """Write an uncertain transactional database ``items:probabilities``.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        sep : str
            Separator of the items, and of the values, of a line.

        Returns
        -------
        None
        """
        writeFile = open(outputFile, 'w', encoding='utf-8')
        for i in range(len(self.itemList)):
            if self.itemList[i]:
                writeLine = sep.join(map(str, self.itemList[i]))
                writeLine2 = sep.join(map(str, self.probabilityValuesList[i]))
                writeFile.write(writeLine + ":" + writeLine2 + '\n')
        writeFile.close()

    # creating uncertain Temporal database

    def saveAsUncertainTemporalDB(self, outputFile: str, sep: str) -> None:
        """Write an uncertain temporal database ``ts<sep>items:probabilities``.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        sep : str
            Separator of the items, and of the values, of a line.

        Returns
        -------
        None
        """
        writeFile = open(outputFile, 'w', encoding='utf-8')
        for i in range(len(self.itemList)):
            if self.itemList[i]:
                writeLine = sep.join(map(str, self.itemList[i]))
                writeLine2 = sep.join(map(str, self.probabilityValuesList[i]))
                writeFile.write(str(i) + str(sep) + writeLine + ":" + writeLine2 + '\n')
        writeFile.close()

def _readDetections(iFile: str, sep: str) -> list:
    """Read one image per line, every detection written as ``objectClass:score`` and the detections separated by
    ``sep``."""
    images = []
    with open(iFile, 'r', encoding='utf-8-sig') as f:
        for line in f:
            detections = []
            for field in line.strip().split(sep):
                if field.strip():
                    name, score = field.strip().rsplit(':', 1)
                    detections.append((name, float(score)))
            images.append(detections)
    return images


if __name__ == '__main__':
    if len(sys.argv) != 5:
        print("Usage: python -m PAMI.extras.imageProcessing.imagery2Databases iFile threshold sep oFile")
        sys.exit(1)
    obj = createDatabase(_readDetections(sys.argv[1], sys.argv[3]), float(sys.argv[2]))
    obj.saveAsUncertainTemporalDB(sys.argv[4], sys.argv[3])