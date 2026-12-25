Installation
============

PAMI requires Python 3 and is installed from PyPI:

.. code-block:: console

   $ pip install -U pami

Optional dependencies are installed with *extras*:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Command
     - Adds
   * - ``pip install pami[formats]``
     - reading and writing parquet, feather and Excel files
   * - ``pip install pami[gpu]``
     - the CUDA algorithms (``cupy``, ``pycuda``; needs an NVIDIA GPU)
   * - ``pip install pami[spark]``
     - the PySpark algorithms
   * - ``pip install pami[docs]``
     - the packages that build this documentation

To install the development version from GitHub:

.. code-block:: console

   $ pip install git+https://github.com/UdayLab/PAMI.git

Check the installation with

.. code-block:: console

   $ python -c "import importlib.metadata as m; print(m.version('pami'))"
