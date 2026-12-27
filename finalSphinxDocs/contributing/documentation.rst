Building and checking the documentation
=======================================

Build
-----

.. code-block:: console

   $ pip install -e ".[docs]"
   $ python tools/docs/make_images.py        # the figures in finalSphinxDocs/images
   $ python tools/docs/generate_api.py       # the pages in finalSphinxDocs/api
   $ sphinx-build -b html finalSphinxDocs finalSphinxDocs/_build/html

The API reference is generated: ``PAMI/_families.py`` registers every family with its title, the kind of database
and its definition, and ``generate_api.py`` lists the algorithms of each family by parsing the source tree. A new
family is added to ``_families.py``; a new algorithm in an existing family appears without further changes.

The website https://udaylab.github.io/PAMI/ is built by GitHub Pages from the folder ``docs/`` of the main branch. Its
worked examples are generated too, since every page shows the patterns that PAMI returns. Edit the texts in
``tools/docs/generate_samples.py``, not the pages, and run

.. code-block:: console

   $ python tools/docs/generate_samples.py   # the worked examples in docs/ and the files in docs/samples
   $ python tools/docs/readme_images.py      # the images of the README, from tools/docs/readme

``tests/test_docs_website.py`` fails when a page is out of date, when its patterns differ from the independent
definition, or when a link within the repository leads nowhere.

Check
-----

.. code-block:: console

   $ python tools/docstrings/lint.py                  # sections of the template, per family
   $ python tools/docstrings/run_doctests.py          # the examples of every docstring
   $ sphinx-build -b doctest finalSphinxDocs /tmp/doctest   # the examples of the user guide
   $ python tools/docstrings/check_code_unchanged.py  # a documentation change leaves the code unchanged

``lint.py`` reports, for each public algorithm, the sections of the template that are missing. ``run_doctests.py`` runs
the examples of the docstrings with ``NORMALIZE_WHITESPACE`` and ``ELLIPSIS``. ``check_code_unchanged.py`` compares the
syntax trees of the changed files with the base branch after removing the docstrings, so that a pull request that only
documents can be reviewed as such.
