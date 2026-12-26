Installation
============

PAMI requires Python 3.10 or later and is installed from PyPI:

.. code-block:: console

   $ pip install -U pami

Optional dependencies are installed with *extras*; several can be combined, as in ``pip install 'pami[spark,formats]'``:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Command
     - Adds
   * - ``pip install 'pami[formats]'``
     - reading and writing parquet, feather, Excel and Avro files (``pyarrow``, ``openpyxl``, ``fastavro``)
   * - ``pip install 'pami[gpu]'``
     - the CUDA algorithms (``cupy``, ``pycuda``; needs an NVIDIA GPU and the CUDA toolkit; if the generic ``cupy`` does not build, install the wheel for your CUDA version, e.g. ``cupy-cuda12x``)
   * - ``pip install 'pami[rapids]'``
     - RAPIDS cuDF for gdscuGPPMiner (``cudf-cu12``, CUDA 12)
   * - ``pip install 'pami[spark]'``
     - the PySpark algorithms and ADFPGrowth (``pyspark``; needs Java)
   * - ``pip install 'pami[fast]'``
     - the compiled, multi-threaded geo-referenced algorithms GFP*DFSPlus and PGeoBitGrowth (``numba``)
   * - ``pip install 'pami[maps]'``
     - map plots and geodesic neighbourhoods in ``PAMI.extras`` (``folium``, ``geopy``)
   * - ``pip install 'pami[notebook]'``
     - display helpers in ``PAMI.extras.graph`` (``ipython``)
   * - ``pip install 'pami[docs]'``
     - the packages that build this documentation
   * - ``pip install 'pami[test]'``
     - the packages the test suite needs (``pytest``, ``pyspark``, ``openpyxl``, ``bitarray``; the Spark tests need Java)
   * - ``pip install 'pami[dev]'``
     - building and publishing the package (``twine``, ``setuptools``, ``build``)
   * - ``pip install 'pami[all]'``
     - every extra above except ``gpu`` and ``rapids``, which cannot be installed without CUDA

To install the development version from GitHub:

.. code-block:: console

   $ pip install git+https://github.com/UdayLab/PAMI.git

Check the installation with

.. code-block:: console

   $ python -c "import importlib.metadata as m; print(m.version('pami'))"
