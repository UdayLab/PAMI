Installation
============

PAMI requires Python 3.10 or later (``python_requires='>=3.10'`` in ``setup.py``), since its code uses
``int.bit_count`` and annotations of the form ``X | None``, and it is installed from PyPI:

.. code-block:: console

   $ pip install -U pami

The development version is installed from GitHub:

.. code-block:: console

   $ pip install git+https://github.com/UdayLab/PAMI.git

If you have never installed a Python program, follow the `setup tutorial
<https://github.com/UdayLab/PAMI/blob/main/tutorial/setup.md>`_ for Windows, macOS and Linux.

.. figure:: ../../tutorial/images/setup.gif
   :width: 100%
   :alt: Animation: the commands of the installation in a terminal

   The installation in a folder of its own (a virtual environment).

Required packages
-----------------

``pip`` installs the following packages with PAMI, none of which needs a GPU, a Java runtime or a documentation tool.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Package
     - Purpose in PAMI
   * - ``psutil``
     - memory and processor-time statistics, the limit ``memoryLimitMB`` and the energy estimate
   * - ``pandas``
     - input data frames and ``getPatternsAsDataFrame``
   * - ``numpy``
     - numerical arrays
   * - ``validators``
     - inputs given as URLs
   * - ``deprecated``
     - deprecated aliases such as ``startMine``
   * - ``joblib``
     - efimParallel and the other CPU-parallel miners
   * - ``bitarray``
     - GTCP (graph transactional coverage patterns)
   * - ``networkx``
     - ``PAMI.extras.graph`` and the graph utilities of ``PAMI.extras.stats`` and ``PAMI.extras.visualize``
   * - ``matplotlib``, ``plotly``
     - static and interactive plots in ``PAMI.extras``
   * - ``tqdm``
     - progress bars in ``PAMI.extras``
   * - ``discord.py``
     - ``PAMI.extras.messaging.discord``

Since none of these packages reads parquet, feather or Excel files, a database or a result in parquet or feather
format requires ``pyarrow``, and one in Excel format (xlsx) requires ``openpyxl``, both of which the extra
``formats`` installs; without the package, PAMI raises an :class:`ImportError` that names the package to install.

Optional packages (extras)
--------------------------

Optional dependencies are installed with *extras*, several of which can be combined, as in
``pip install 'pami[spark,formats]'``:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Command
     - Adds
   * - ``pip install 'pami[formats]'``
     - reading and writing parquet, feather and Excel files (``pyarrow``, ``openpyxl``), and Avro files in the Spark
       miners of :doc:`../api/frequentPattern` (``fastavro``)
   * - ``pip install 'pami[gpu]'``
     - the CUDA algorithms (``*/cuda/``, GPUEFIM, cuREFIM; ``cupy``, ``pycuda``); needs an NVIDIA GPU and the CUDA
       toolkit, and if the generic ``cupy`` does not build, the wheel for the CUDA version, e.g. ``cupy-cuda12x``
   * - ``pip install 'pami[rapids]'``
     - RAPIDS cuDF for gdscuGPPMiner (``cudf-cu12``, CUDA 12)
   * - ``pip install 'pami[spark]'``
     - the PySpark algorithms (``*/pyspark/``) and ADFPGrowth (``pyspark``); needs a Java runtime, version 17 or later
       for PySpark 4
   * - ``pip install 'pami[fast]'``
     - the compiled, multi-threaded georeferenced algorithms GFP*DFSPlus and PGeoBitGrowth (``numba``)
   * - ``pip install 'pami[maps]'``
     - map plots and geodesic neighbourhoods in ``PAMI.extras`` (``folium``, ``geopy``)
   * - ``pip install 'pami[notebook]'``
     - display helpers in ``PAMI.extras.graph`` (``ipython``)
   * - ``pip install 'pami[docs]'``
     - the packages that build this documentation (``sphinx``, ``pydata-sphinx-theme``, ``sphinx-design``,
       ``sphinx-copybutton``)
   * - ``pip install 'pami[test]'``
     - the packages that the test suite needs (``pytest``, ``pyspark``, ``openpyxl``, ``bitarray``); the Spark tests
       also need a Java runtime
   * - ``pip install 'pami[dev]'``
     - building and publishing the package (``twine``, ``setuptools``, ``build``) and the checks of ``tools/ci``,
       which read the environment files (``pyyaml``)
   * - ``pip install 'pami[agent]'``
     - Claude as the language model of :doc:`../user_guide/agent` (``AnthropicProvider``; ``anthropic``); the local
       open-weight model needs no Python package, since llama-server is downloaded as a binary on first use
   * - ``pip install 'pami[all]'``
     - every extra above except ``gpu`` and ``rapids``, which cannot be installed without CUDA

Tested configurations
---------------------

The test suite of the repository has been run on Python 3.10.12 and on Python 3.15.3 with pandas 3.1.2, NumPy 2.5.5
and PySpark 4.3.0 on OpenJDK 21. The classifiers of ``setup.py`` list the Python versions 3.10 to 3.15.

The conda environment ``environment.yml`` of the repository is the development environment and the environment of
the full jobs of the continuous integration. It contains the required packages, the packages of the CPU extras
(among them ``pyarrow`` and ``anthropic``), the test and documentation tools, and ``pyspark>=3.5`` with
``openjdk=21``, since PySpark 4 needs Java 17 or later; the GPU packages are listed separately in
``ci/conda/gpu.yml``, and ``ci/conda/minimal.yml`` holds only the packages that ``pip install pami`` installs. The
environment is created, and PAMI installed into it, by

.. code-block:: console

   $ conda env create -f environment.yml
   $ conda activate pami
   $ pip install -e . --no-deps

Checking the installation
-------------------------

The installed version is printed by

.. code-block:: console

   $ python -c "import importlib.metadata as m; print(m.version('pami'))"

which gives ``2026.12.26.1`` for the version that this documentation describes. This command reports the version of
the installed distribution, as recorded by ``pip``, whereas ``python -c "import PAMI; print(PAMI.__version__)"``
reports the version of the code that is actually imported; the two differ when, for example, a checkout of the
repository precedes the installed package on ``sys.path``.
