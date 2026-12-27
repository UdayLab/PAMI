"""uncertaindb_convert: grouping of confident object-detection results into an uncertain transaction.

The conversion is implemented by the class :class:`predictedClass2Transaction`.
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


class predictedClass2Transaction:
    """Collection of confident object-detection results by class.

    An object detector returns, for an image, a list of detections, each with a class name, a confidence (probability)
    and a bounding box. The class keeps the detections whose probability exceeds a user-specified minimum threshold and
    groups their probabilities by class name, which gives one uncertain transaction (items with existential
    probabilities) per image.

    Parameters
    ----------
    predicted_classes : list of tuple
        The detections, each a tuple ``(name, probability, box)``; the box is not used.
    minThreshold : float, default=0.8
        Minimum probability; a detection is kept if its probability is strictly greater.

    Examples
    --------
    >>> from PAMI.extras.uncertaindb_convert import predictedClass2Transaction
    >>> detections = [("cat", 0.9, (0, 0, 10, 10)), ("dog", 0.5, (5, 5, 9, 9)), ("cat", 0.85, (2, 2, 8, 8))]
    >>> converter = predictedClass2Transaction(detections, minThreshold=0.8)
    >>> converter.getBinaryTransaction()
    {'cat': [0.9, 0.85]}
    >>> converter.getBinaryTransaction(detections, 0.4)
    {'cat': [0.9, 0.85], 'dog': [0.5]}
    """
    def __init__(self, predicted_classes: list,minThreshold: float =0.8) :
        self.predicted_classes = predicted_classes
        self.minThreshold = minThreshold
        self.predictions_dict = {}
    def getBinaryTransaction(self, predicted_classes: list = None, minThreshold: float = None) -> dict:

        """Return the probabilities of the detections above the threshold, grouped by class name.

        Parameters
        ----------
        predicted_classes : list of tuple, optional
            The detections ``(name, probability, box)``; by default those given to the constructor.
        minThreshold : float, optional
            Minimum probability; by default the one given to the constructor.

        Returns
        -------
        dict of str to list of float
            Maps every class name to the probabilities of its kept detections; every call computes a new dictionary.
        """
        if predicted_classes is None:
            predicted_classes = self.predicted_classes
        if minThreshold is None:
            minThreshold = self.minThreshold
        self.predictions_dict = {}
        for name, p, box in predicted_classes:
            if p > minThreshold :
                    if name not in self.predictions_dict:
                        self.predictions_dict[name] = [p, ]
                    else:
                        self.predictions_dict[name].append(p)
        return self.predictions_dict
