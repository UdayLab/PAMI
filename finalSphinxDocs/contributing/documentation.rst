Building and checking the documentation
=======================================

Build
-----

.. code-block:: console

   $ pip install -e ".[docs]"
   $ python tools/docs/make_images.py        # the taxonomy, the lattice and the logo in finalSphinxDocs/images
   $ python tools/docs/docs_images.py        # the other images there: animations, and one picture per pattern type
   $ python tools/docs/learn_images.py       # the animations of the chapter "Learn in pictures"
   $ python tools/docs/generate_api.py       # the pages in finalSphinxDocs/api
   $ sphinx-build -b html finalSphinxDocs finalSphinxDocs/_build/html

The API reference is generated: ``PAMI/_families.py`` registers every family with its title, the kind of database
and its definition, and ``generate_api.py`` lists the algorithms of each family by parsing the source tree. A new
family is added to ``_families.py``; a new algorithm in an existing family appears without further changes.

The website https://udaylab.github.io/PAMI/ explains PAMI and PAMI Agent-AI to newcomers. Its pages are in ``docs/``, its
menu is in ``mkdocs.yml``, and `Zensical <https://zensical.org/>`_ turns them into HTML. The workflow
``.github/workflows/website.yml`` publishes it after every change on the main branch.

.. code-block:: console

   $ pip install -r docs/requirements.txt             # Python 3.11 or later
   $ python tools/docs/build_site.py --serve          # build the website, check its links and show it
   $ python tools/docs/generate_samples.py            # the worked examples in docs/examples
   $ python tools/docs/site_pages.py                  # the programs and outputs on the other pages, and the gallery
   $ python tools/docs/agent_images.py                # the images in docs/agent/images
   $ python tools/docs/readme_images.py               # the images of the README, from tools/docs/readme

Edit the texts of the worked examples in ``tools/docs/generate_samples.py`` and the programs in ``docs/agent/scripts``,
not in the pages. ``tests/test_docs_website.py`` fails when a page is out of date, when its patterns differ from the
independent definition, or when a link within the repository leads nowhere.

The pictures of the algorithms
------------------------------

The page of an algorithm shows its example as an interactive picture: the data, the call, the patterns, and below them the
input, the valid values of the thresholds and the output. ``finalSphinxDocs/_ext/pami_drawing.py`` draws it from the
docstring when the documentation is built, so that a new algorithm needs no image; its docstring needs the sections
*Parameters*, *Validity constraints* and *Examples* of the template. For a new family, run
``python tools/docs/docs_images.py <family>``, which writes the picture of the pattern type.

The tutorial
------------

The folder ``tutorial/`` holds one page for each group of users. The outputs on the pages are real:

.. code-block:: console

   $ python tools/docs/tutorial.py           # run the examples; write their outputs, the gallery and the notebooks
   $ python tools/docs/tutorial_images.py    # the pictures, the animations and the cheat sheet

``tests/test_tutorial.py`` fails when an example, an output, a command or a link of the tutorial is wrong. The scripts that
draw images need the packages ``playwright`` and ``pillow``, Google Chrome and the font Lato.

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
