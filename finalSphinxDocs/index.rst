:html_theme.sidebar_secondary.remove:

.. raw:: html

   <div class="pami-hero">

PAMI Agent-AI: Pattern Mining and Knowledge Discovery
=====================================================

.. rst-class:: lead

   PAMI is a Python library that discovers interesting patterns in large databases. It provides more than 150
   algorithms behind one interface, from frequent and periodic patterns to high-utility, fuzzy, uncertain,
   georeferenced, sequential and graph patterns.

.. raw:: html

   </div>

.. image:: ../images/newBanner_v4.png
   :width: 100%
   :alt: PAMI Agent-AI: Pattern Mining and Knowledge Discovery. A robot genie in a magician's dress with the letters KDD asks: What's your wish? A scientist at a laptop answers: Find valuable patterns. The wand of the genie points at a database named Big Data, in which the pattern beer, diapers lights up. 158 algorithms, 47 pattern families, 34+ synthetic data generators, free and open source. Agentic, ReAct, intent handling, works with LLMs. Five steps: intent understanding, data preparation, algorithm orchestration, pattern mining and validation, explanation and knowledge discovery.

.. raw:: html

   <p class="pami-follow">
     <a href="https://www.youtube.com/playlist?list=PLMUdv3JEymlw"><i class="fa-brands fa-youtube" style="color:#f00" aria-hidden="true"></i> Watch on YouTube</a> &nbsp;
     <a href="https://www.instagram.com/patternmining/"><i class="fa-brands fa-instagram" style="color:#e4405f" aria-hidden="true"></i> Follow on Instagram</a>
   </p>

.. code-block:: console

   $ pip install pami

.. code-block:: python

   from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

   miner = FPGrowth("transactions.csv", minSup=0.01, sep=",")   # a file, a URL or a pandas.DataFrame
   miner.mine()
   patterns = miner.getPatternsAsDataFrame()          # one row per pattern, with its support

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Getting started
      :link: getting_started/index
      :link-type: doc
      :class-card: pami-blue

      Install PAMI and mine your first patterns in five minutes, or follow the tutorial for your group.

   .. grid-item-card:: Learn in pictures
      :link: learn/index
      :link-type: doc
      :class-card: pami-violet

      New to pattern mining? Animations explain the ideas, the algorithms, synthetic data and statistics.

   .. grid-item-card:: User guide
      :link: user_guide/index
      :link-type: doc
      :class-card: pami-green

      The pattern models, the formats of the databases, and how to choose an algorithm.

   .. grid-item-card:: Patterns in pictures
      :link: user_guide/patterns
      :link-type: doc
      :class-card: pami-orange

      One picture for every pattern type: the data, the algorithm and the result.

   .. grid-item-card:: API reference
      :link: api/index
      :link-type: doc
      :class-card: pami-teal

      Every algorithm, with an interactive picture, its parameters, definitions, references and a runnable example.

   .. grid-item-card:: Contributing
      :link: contributing/index
      :link-type: doc
      :class-card: pami-pink

      Add an algorithm, and document it with the PAMI docstring template.

.. figure:: images/pamiTaxonomy.png
   :width: 100%
   :alt: The pattern families of PAMI, grouped by the kind of database they mine

   The pattern families of PAMI, grouped by the kind of database they mine.

Citing PAMI
-----------

If PAMI helps your research, please cite:

   R. Uday Kiran, V. Pamalla, M. Toyoda and M. Kitsuregawa, "PAMI: an open-source Python library for pattern
   mining," *Journal of Machine Learning Research*, vol. 25, no. 209, pp. 1-6, 2024.
   https://jmlr.org/papers/v25/22-1026.html

.. toctree::
   :hidden:
   :maxdepth: 2

   getting_started/index
   learn/index
   user_guide/index
   api/index
   contributing/index
